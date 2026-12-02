# Dynamic KV Quantization Plugin

Change a running vLLM engine's KV-cache precision between BF16, FP8 and INT8
while requests continue. Model weights and logical token capacity stay fixed.

## Compatibility

| vLLM | PyTorch | Triton | Transformers | Installation extra |
| --- | --- | --- | --- | --- |
| 0.32.0 | 2.13.0 | 3.7.1 | 5.19.0 | `runtime032` |
| 0.33.0 | 2.14.0 | 3.8.0 | 5.20.2 | `runtime033` |

Requires Linux, Python 3.11, one NVIDIA CUDA GPU, BF16 model weights and native
Triton attention. FP8 and signed INT8 use per-token/head scales. Startup verifies
exact dependencies and fingerprints of the supported vLLM internals.

## Install

```bash
git clone https://github.com/akshaysuryawanshi/dynamic-kv-quant-plugin.git
cd dynamic-kv-quant-plugin
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[runtime032]'
```

Use `'.[runtime033]'` in a separate environment for vLLM 0.33.0.

## Start vLLM

Use a trusted local checkpoint with normal tokenizer initialization:

```bash
export VLLM_PLUGINS='dynamic_kv,dynamic_kv_api'
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_BATCH_INVARIANT=1

vllm serve /srv/models/qwen3-0.6b \
  --served-model-name qwen3-kv \
  --host 127.0.0.1 --port 8000 \
  --distributed-executor-backend uni \
  --no-async-scheduling --attention-backend TRITON_ATTN \
  --enable-prefix-caching --prefix-caching-hash-algo sha256 \
  --no-enable-cumem-allocator --dtype bfloat16 \
  --max-model-len 1024 --max-num-seqs 4 \
  --kv-cache-memory-bytes 268435456 \
  --enforce-eager --compilation-config '{"mode":0}'
```

## Change precision

```bash
curl -sS http://127.0.0.1:8000/v1/dynamic-kv/status

curl -sS http://127.0.0.1:8000/v1/dynamic-kv/alter \
  -H 'Content-Type: application/json' \
  -d '{"target":"fp8","timeout_ms":120000}'

# After completion, return to BF16.
curl -sS http://127.0.0.1:8000/v1/dynamic-kv/alter \
  -H 'Content-Type: application/json' \
  -d '{"target":"bf16","timeout_ms":120000}'
```

Only one conversion runs at a time. Poll status until `active` is `null` and
check `operation.state` and `restart_required` before another change. A
`restart_required: true` failure requires restarting the engine. Deadlines are
checked between engine steps and cannot interrupt a CUDA call.

## How it works

Each layer is copied into private backing in bounded slices while new KV writes
are mirrored. Only a complete layer is published between engine steps; old
backing is synchronized and retired. Prefix-cache identities distinguish
precision generations. The plugin uses in-process hooks without editing
installed vLLM files.

The default layerwise allocator overlaps one source and target layer, with at
least 512 MiB reserved for serving and conversion. The optional
`DYNAMIC_KV_ALLOCATION=shared` stages a complete target cache and needs both full
backings at once. Conversion can add latency; freed memory does not automatically
increase token capacity.

## Limits and tests

Quantization is lossy. Returning to BF16 cannot recover the original cached
values. Active requests can contain mixed-precision KV history and need not match
a request prefilled entirely in the target format.

This is an experimental single-worker V1 plugin. Async/distributed execution,
shared KV layers, sliding attention, MLA, offload, LoRA, speculative decoding,
multimodal input and remote model code are unsupported. Use eager execution as
shown above; the admitted constrained compiled path has no standalone GPU
qualification.

Failures after layer publication begins, or uncertain device/cleanup failures,
stop serving and require restart. The control routes have no plugin
authentication or authorization: keep them on a trusted operator interface.
Operation state is volatile, with no durable journal or automatic retry.

```bash
python -m unittest discover -s tests -v
```

Both vLLM 0.32.0 and 0.33.0 passed 22 CPU tests and eager BF16→FP8→BF16
checks with live traffic and prefix caching on Qwen3-0.6B/Ada. Separate local
workload-disruption screens passed on both versions with prefix caching off.
The 0.32 H100/Qwen3-32B screen completed both conversions and all requests but
missed its recovery window; 0.33 H100 is untested.

These single-trial screens are descriptive. Standalone INT8 GPU and shared
allocation remain unqualified. Historical Qwen INT8 quality screens failed
despite matching native INT8 execution. No broad model, hardware or output-quality
guarantee is made.

## License

[MIT](LICENSE).
