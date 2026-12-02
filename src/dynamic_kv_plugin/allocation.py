"""Independent layer ownership using the native allocator and native views."""

from dataclasses import replace
from contextlib import nullcontext


def layer_plan(plan, name):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheTensor
    if len(plan.kv_cache_groups) != 1:
        raise ValueError("One uniform full-attention group required")
    group = plan.kv_cache_groups[0]
    if type(group.kv_cache_spec) is not FullAttentionSpec or name not in group.layer_names:
        raise ValueError("Unknown layer or unsupported cache spec")
    page = group.kv_cache_spec.page_size_bytes
    size = page * plan.num_blocks
    return replace(plan, kv_cache_groups=[replace(group, layer_names=[name])],
                   kv_cache_tensors=[KVCacheTensor(size=size, layers=[name],
                                      layer_stride=size, block_stride=page)])


def allocate_layer(plan, name, device, layout):
    from vllm.v1.worker.utils import allocate_kv_cache
    return allocate_kv_cache(layer_plan(plan, name), device, layout)[name]


def peak_backing(source_bytes, target_bytes, layers):
    """Uniform layers: maximum live bytes before retiring each source layer."""
    if layers <= 0 or source_bytes % layers or target_bytes % layers:
        raise ValueError("Uniform independently owned layer sizes required")
    return max(source_bytes + target_bytes // layers,
               target_bytes + source_bytes // layers)


def install_allocator_hook():
    from functools import wraps
    import os
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.worker.utils import bind_kv_cache
    from .backend import validate_config

    original = GPUModelRunner.initialize_kv_cache_tensors

    @wraps(original)
    def initialize(self, plan, kernel_block_sizes, kv_cache_allocation_context=None):
        validate_config(self.vllm_config)
        policy = os.environ.get("DYNAMIC_KV_ALLOCATION", "layerwise")
        if policy not in ("layerwise", "shared"):
            raise ValueError("DYNAMIC_KV_ALLOCATION must be layerwise or shared")
        self._dynamic_kv_allocation_policy = policy
        if policy == "shared":
            return original(self, plan, kernel_block_sizes, kv_cache_allocation_context)
        if (len(plan.kv_cache_groups) != 1 or plan.needs_kv_cache_zeroing
                or self.shared_kv_cache_layers
                or (kv_cache_allocation_context is not None
                    and type(kv_cache_allocation_context) is not nullcontext)):
            raise ValueError("Independent allocation requires ordinary unshared full attention")
        group = plan.kv_cache_groups[0]
        if kernel_block_sizes != [group.kv_cache_spec.block_size]:
            raise ValueError("Kernel block splitting unsupported")
        layout = self.cache_config.get_resolved_kv_cache_layout()
        caches = {name: allocate_layer(plan, name, self.device, layout)
                  for name in group.layer_names}
        bind_kv_cache(caches, self.compilation_config.static_forward_context,
                      self.kv_caches, kv_cache_groups=plan.kv_cache_groups)
        return caches

    GPUModelRunner.initialize_kv_cache_tensors = initialize
