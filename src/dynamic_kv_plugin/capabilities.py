"""Inspect native runtime geometry, independently of a checkpoint's model name.

Admission establishes layout prerequisites, not qualification of every checkpoint
which satisfies them. Trained-model evidence is recorded separately in the release.
"""

from .native import make_impl


def inspect_cache(config, context, runner_caches, shared_layers):
    import torch
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

    if len(config.kv_cache_groups) != 1:
        raise ValueError("One uniform full-attention cache group required")
    group = config.kv_cache_groups[0]
    spec = group.kv_cache_spec
    if type(spec) is not FullAttentionSpec:
        raise ValueError("One uniform full-attention cache group required")
    if (spec.dtype != torch.bfloat16 or spec.kv_quant_mode != KVQuantMode.NONE
            or spec.head_size_v != spec.head_size or spec.page_size_padded is not None
            or spec.state_content_bytes is not None):
        raise ValueError("Initial cache must contain ordinary unpadded BF16 K/V with equal head dimensions")
    if (config.num_blocks <= 0 or spec.num_kv_heads <= 0
            or not TritonAttentionBackend.supports_block_size(spec.block_size)
            or not TritonAttentionBackend.supports_head_size(spec.head_size)
            or spec.head_size % 16):
        raise ValueError("Unsupported native block/head geometry (head dimension must be a multiple of 16)")
    names = list(group.layer_names)
    attention_names = {name for name, layer in context.items()
                       if isinstance(layer, AttentionLayerBase)}
    if not names or len(set(names)) != len(names) or set(names) != attention_names or shared_layers:
        raise ValueError("Cache group must cover every unshared attention layer exactly once")
    if len(runner_caches) != len(names):
        raise ValueError("Runner cache count differs from attention layer count")
    indices, pointers, query_heads = {}, set(), set()
    shape = (config.num_blocks, spec.num_kv_heads, spec.block_size, 2 * spec.head_size)
    for name in names:
        layer = context[name]
        if type(layer) is not Attention or layer.query_quant is not None:
            raise ValueError("Exact native Attention layers with BF16 queries required")
        impl, cache = layer.impl, layer.kv_cache
        make_impl(impl, "fp8")  # Reject unsupported semantic options, not just tensor shapes.
        if (impl.num_kv_heads != spec.num_kv_heads or impl.head_size != spec.head_size
                or impl.num_heads <= 0 or impl.num_heads % impl.num_kv_heads
                or layer.head_size_v != spec.head_size or layer.sliding_window is not None
                or layer.kv_cache_dtype not in ("auto", "bfloat16")
                or impl.kv_cache_dtype not in ("auto", "bfloat16")):
            raise ValueError("Attention implementation and cache geometry disagree")
        if cache.dtype != torch.bfloat16 or tuple(cache.shape) != shape or cache.stride(-1) != 1:
            raise ValueError("Kernel block splitting/packing or inconsistent cache views are not admitted")
        pointer = cache.data_ptr()
        if pointer in pointers:
            raise ValueError("Attention layers alias the same cache view")
        pointers.add(pointer)
        query_heads.add(impl.num_heads)
        matches = [i for i, bound in enumerate(runner_caches)
                   if bound.data_ptr() == pointer and bound.shape == cache.shape
                   and bound.dtype == cache.dtype and bound.stride() == cache.stride()]
        if len(matches) != 1:
            raise ValueError("Ambiguous runner cache binding")
        indices[name] = matches[0]
    if len(query_heads) != 1:
        raise ValueError("Uniform query-head geometry required")
    return {"layers": len(names), "query_heads": query_heads.pop(),
            "kv_heads": spec.num_kv_heads, "head_size": spec.head_size,
            "block_size": spec.block_size, "layout": config.kv_cache_layout}, indices
