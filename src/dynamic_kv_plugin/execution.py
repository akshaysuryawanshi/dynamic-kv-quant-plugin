"""Only graphs which exclude all mutable KV operations can survive publication."""


def validate_execution(config):
    from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
    if is_breakable_cudagraph_enabled():
        raise ValueError("Breakable CUDA graph execution is outside the reviewed envelope")
    c = config.compilation_config
    mode = getattr(c.mode, "value", c.mode)
    hf_config = getattr(config.model_config, "hf_config", None)
    falcon = (getattr(hf_config, "model_type", None) == "falcon"
              or "FalconForCausalLM" in (getattr(hf_config, "architectures", None) or []))
    if falcon and not (config.model_config.enforce_eager and mode == 0
                       and c.cudagraph_mode.name == "NONE"):
        raise ValueError("Compiled Falcon is unqualified due to unresolved native-reference mismatch")
    if config.model_config.enforce_eager and mode == 0 and c.cudagraph_mode.name == "NONE":
        return "eager"
    if (config.model_config.enforce_eager or mode != 3
            or c.cudagraph_mode.name != "PIECEWISE" or c.backend != "inductor"
            or c.use_inductor_graph_partition):
        raise ValueError("Use eager or VLLM_COMPILE Inductor PIECEWISE without graph partition")
    required = {"vllm::unified_attention_with_output", "vllm::unified_kv_cache_update"}
    if not required.issubset(c.splitting_ops or []):
        raise ValueError("Attention and KV writes must be outside compiled CUDA graphs")
    for name in ("fuse_attn_quant", "fuse_rope_kvcache", "fuse_qk_norm_rope_kvcache"):
        if getattr(c.pass_config, name):
            raise ValueError("Mutable KV fusion unsupported: " + name)
    return "piecewise"
