"""Operation admission through native CUDA/backend capability checks.

Native capabilities are prerequisites, never hardware qualification. Evidence
for the existing SM89 laptop does not qualify every card with that capability.
"""
from .native import FORMATS
from .control import ControlError



def operation_capabilities(capability, *, head_size, block_size,
                           bf16_supported, fp8_supported, fp8_dtype, backend=None):
    """CPU-testable policy using the real pinned backend's capability methods."""
    import torch
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import _PER_TOKEN_HEAD_QUANT_PARAMS
    if backend is None:
        backend = TritonAttentionBackend
    if (type(capability) is not tuple or len(capability) != 2
            or any(type(v) is not int or v < 0 for v in capability) or capability[0] <= 0):
        raise ValueError('Invalid CUDA capability tuple')
    if backend is not TritonAttentionBackend:
        raise ValueError('Only the exact pinned TRITON_ATTN backend is admitted')
    operations = {}
    for fmt, native_dtype in FORMATS.items():
        reasons = backend.validate_configuration(
            head_size=head_size, dtype=torch.bfloat16, kv_cache_dtype=native_dtype,
            block_size=block_size, use_mla=False, has_sink=False, use_sparse=False,
            use_mm_prefix=False, use_per_head_quant_scales=False,
            device_capability=DeviceCapability(*capability), attn_type=AttentionType.DECODER)
        if not bf16_supported:
            reasons.append('Native BF16 arithmetic is required; emulation is not admitted')
        if fmt == 'fp8':
            if not fp8_supported or fp8_dtype != torch.float8_e4m3fn:
                reasons.append('Native E4M3FN FP8 is required')
            if _PER_TOKEN_HEAD_QUANT_PARAMS.get(fp8_dtype) != (448.0, -448.0):
                reasons.append('Native per-token/head FP8 writer range is unsupported')
        if fmt == 'int8' and _PER_TOKEN_HEAD_QUANT_PARAMS.get(torch.int8) != (127.0, -128.0):
            reasons.append('Native signed INT8 writer is unsupported')
        operations[fmt] = {'admitted': not reasons, 'native_dtype': native_dtype, 'reasons': reasons}
    return {'compute_capability': list(capability), 'backend': backend.get_name(),
            'admission_tier': 'native_capability_candidate',
            'hardware_qualified': False,
            'qualification_scope': 'Admission only. Consult artifact/model/device-specific execution evidence.',
            'prior_evidence': ('SM89 RTX 3000 Ada laptop only; not the whole architecture'
                               if capability == (8, 9) else 'NOT_RUN'),
            'operations': operations,
            'admitted_formats': [fmt for fmt, row in operations.items() if row['admitted']]}


def inspect_hardware(device, geometry):
    import torch
    from vllm.platforms import current_platform
    if device.type != 'cuda' or not current_platform.is_cuda():
        raise ValueError('CUDA platform and CUDA runner device required')
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        capability = torch.cuda.get_device_capability(index)
        native_capability = current_platform.get_device_capability(index)
        if native_capability is None or tuple(native_capability) != capability:
            raise ValueError('PyTorch and native platform device capabilities disagree')
        report = operation_capabilities(
            capability, head_size=geometry['head_size'], block_size=geometry['block_size'],
            bf16_supported=torch.cuda.is_bf16_supported(including_emulation=False),
            # Same native CUDA capability predicate as supports_fp8(), for the
            # selected runner device rather than an implicit device-zero query.
            fp8_supported=current_platform.has_device_capability(89, device_id=index),
            fp8_dtype=current_platform.fp8_dtype())
        report.update(device_name=torch.cuda.get_device_name(index), device_index=index)
    require_operation(report, 'bf16')
    return report


def require_operation(hardware, target):
    row = hardware['operations'].get(target)
    if row is None or not row['admitted']:
        reasons = row['reasons'] if row else ['Format is outside BF16/FP8/INT8 scope']
        raise ControlError('unsupported_hardware', f'{target}: ' + '; '.join(reasons))
