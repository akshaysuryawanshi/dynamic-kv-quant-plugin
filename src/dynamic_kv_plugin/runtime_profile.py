"""Small two-version adapter for the native KV planner relocation."""

from importlib.metadata import version


def plan_kv_cache(config, groups, available_memory):
    installed = version("vllm")
    if installed == "0.33.0":
        from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    elif installed == "0.32.0":
        from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups
    else:
        raise RuntimeError(f"Unsupported vLLM version {installed}")
    return get_kv_cache_config_from_groups(config, groups, available_memory)
