"""Conversion and shadow writes using the pinned native Triton cache kernels.

All methods run on the synchronous engine thread. Device operations are ordered
on the serving stream. Publication requires a device fence at the step boundary.
"""

from dataclasses import replace

FORMATS = {"bf16": "bfloat16", "fp8": "fp8_per_token_head", "int8": "int8_per_token_head"}


def storage_dtype(target):
    import torch
    # Native INT8 is signed; FP8 stores its bit representation in uint8.
    return {"bf16": torch.bfloat16, "fp8": torch.uint8, "int8": torch.int8}[target]


def make_impl(old, target):
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    if type(old) is not TritonAttentionImpl:
        raise ValueError("Only the exact native Triton implementation is reviewed")
    if old.sliding_window != (-1, -1) or old.sinks is not None:
        raise ValueError("Only ordinary full attention is reviewed")
    if old.chunk_lookback != -1 or old.use_alibi_sqrt:
        raise ValueError("Chunked/lookback or ALiBi-sqrt attention is unsupported")
    from vllm.v1.attention.backend import AttentionType
    if old.attn_type != AttentionType.DECODER or old.kv_sharing_target_layer_name is not None:
        raise ValueError("Only unshared decoder attention is reviewed")
    slopes = old.alibi_slopes
    if slopes is not None:
        import torch
        if (type(slopes) is not torch.Tensor or slopes.dtype != torch.float32
                or slopes.layout != torch.strided or slopes.ndim != 1
                or slopes.numel() != old.num_heads or not slopes.is_contiguous()
                or slopes.requires_grad or not torch.isfinite(slopes).all().item()
                or (slopes < 0).any().item()):
            raise ValueError("ALiBi requires a finite nonnegative contiguous FP32 slope per query head")
    new = TritonAttentionImpl(
        old.num_heads, old.head_size, old.scale, old.num_kv_heads,
        None, None, FORMATS[target], old.logits_soft_cap,
        attn_type=old.attn_type,
    )
    # Immutable native model state is shared, not KV backing to retire. Avoid
    # reconstructing/scaling slopes or moving them to a default device here.
    new.alibi_slopes = slopes
    return new


def target_config(config, old, target):
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from .runtime_profile import plan_kv_cache
    from vllm.v1.kv_cache_interface import FullAttentionSpec, get_kv_quant_mode
    if len(old.kv_cache_groups) != 1:
        raise ValueError("Exactly one full-attention KV group is supported")
    group = old.kv_cache_groups[0]
    if type(group.kv_cache_spec) is not FullAttentionSpec:
        raise ValueError("Only uniform FullAttentionSpec is reviewed")
    spec = replace(group.kv_cache_spec,
                   dtype=storage_dtype(target),
                   kv_quant_mode=get_kv_quant_mode(FORMATS[target]),
                   state_content_bytes=None)
    spec = TritonAttentionBackend.customize_spec(spec)
    new = plan_kv_cache(
        config, [replace(group, layer_names=list(group.layer_names), kv_cache_spec=spec)],
        spec.page_size_bytes * len(group.layer_names) * old.num_blocks,
    )
    if new.num_blocks != old.num_blocks or spec.block_size != group.kv_cache_spec.block_size:
        raise ValueError("Native planning changed logical block geometry")
    return replace(old, kv_cache_tensors=new.kv_cache_tensors, kv_cache_groups=new.kv_cache_groups)


def initialize_scales(impl, cache):
    if impl._is_per_token_head_quant:
        # Native initialization fills scales with 1. Initialize before conversion,
        # otherwise the first forward would erase the converted scale values.
        impl._ensure_scale_caches(cache)


def read_slots(cache, impl, slots):
    """Read represented values as BF16; negative slots are masked by the writer."""
    import torch
    block_size = cache.shape[2]
    safe = slots.clamp(min=0)
    blocks, offsets = safe // block_size, safe % block_size
    if impl._is_per_token_head_quant:
        keys, values = impl._pth_key_value_caches(cache)
        if impl.kv_cache_dtype == "fp8_per_token_head":
            # Index bytes: PyTorch does not implement every gather for float8.
            k = keys.view(torch.uint8)[blocks, offsets, :, :impl.head_size].view(impl.fp8_dtype)
            v = values.view(torch.uint8)[blocks, offsets, :, :impl.head_size].view(impl.fp8_dtype)
        elif impl.kv_cache_dtype == "int8_per_token_head":
            if keys.dtype != torch.int8 or values.dtype != torch.int8:
                raise ValueError("Native INT8 cache must use signed storage")
            k = keys[blocks, offsets, :, :impl.head_size]
            v = values[blocks, offsets, :, :impl.head_size]
        else:
            raise ValueError("Unreviewed per-token/head representation")
        k = k.float() * impl._k_scale_cache[blocks, offsets, :, None]
        v = v.float() * impl._v_scale_cache[blocks, offsets, :, None]
        return k.to(torch.bfloat16), v.to(torch.bfloat16)
    keys, values = cache.transpose(1, 2).split(impl.head_size, dim=-1)
    return keys[blocks, offsets].contiguous(), values[blocks, offsets].contiguous()


def copy_slots(layer, old_cache, old_impl, new_cache, new_impl, slots):
    key, value = read_slots(old_cache, old_impl, slots)
    new_impl.do_kv_cache_update(layer, key, value, new_cache, slots)


class LayerMigration:
    """One layer's shadow state, with every concurrent native write mirrored."""

    def __init__(self, layer, target_cache, target_impl, chunk_slots=256):
        self.layer = layer
        self.old_cache = layer.kv_cache
        self.old_impl = layer.impl
        self.new_cache = target_cache
        self.new_impl = target_impl
        self.chunk_slots = chunk_slots
        self.cursor = 0
        self.total = self.old_cache.shape[0] * self.old_cache.shape[2]
        self.mirrored_tokens = 0
        self.published = False
        self.original_write = self.old_impl.do_kv_cache_update
        if "do_kv_cache_update" in vars(self.old_impl):
            raise ValueError("Refusing an existing cache-write override")
        initialize_scales(self.new_impl, self.new_cache)

        def mirrored(layer, key, value, cache, slots):
            self.original_write(layer, key, value, cache, slots)
            # Re-read actual old storage. For a quantized source this preserves
            # its existing quantization history, including writes during copying.
            copy_slots(layer, cache, self.old_impl, self.new_cache, self.new_impl, slots)
            self.mirrored_tokens += slots.numel()

        self.old_impl.do_kv_cache_update = mirrored

    def advance(self):
        import torch
        end = min(self.total, self.cursor + self.chunk_slots)
        slots = torch.arange(self.cursor, end, device=self.old_cache.device, dtype=torch.int64)
        copy_slots(self.layer, self.old_cache, self.old_impl, self.new_cache, self.new_impl, slots)
        self.cursor = end
        return end == self.total

    def detach(self):
        # Remove the bound closure rather than leave a second owner of old KV.
        if "do_kv_cache_update" in vars(self.old_impl):
            del self.old_impl.do_kv_cache_update

    def publish(self):
        import torch
        if self.cursor != self.total:
            raise RuntimeError("Cannot publish an incomplete cache")
        if self.layer.impl is not self.old_impl or self.layer.kv_cache is not self.old_cache:
            raise RuntimeError("Live cache binding changed during migration")
        torch.cuda.synchronize(self.old_cache.device)
        self.detach()
        self.published = True  # Any exception from this point requires fencing.
        self.layer.kv_cache_dtype = self.new_impl.kv_cache_dtype
        self.layer.kv_cache_torch_dtype = self.new_cache.dtype
        self.layer.query_quant = None  # all admitted modes use BF16 queries
        self.layer.impl = self.new_impl
        self.layer.bind_kv_cache(self.new_cache)
        torch.cuda.synchronize(self.new_cache.device)
