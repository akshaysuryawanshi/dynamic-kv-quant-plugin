"""Opt-in vLLM plugin using native engine utilities and loop guards."""

import os
from functools import wraps

from .control import ControlError, Controller, DEFAULT_TIMEOUT_MS


def controller(engine):
    if not hasattr(engine, "_dynamic_kv"):
        from .backend import EngineBackend
        engine._dynamic_kv = Controller(EngineBackend(engine))
    return engine._dynamic_kv


def status(self):
    owned = controller(self)
    return {**owned.status(), "observation": owned.backend.observe()}


def alter(self, target, timeout_ms=DEFAULT_TIMEOUT_MS):
    try:
        operation = controller(self).alter(target, timeout_ms)
        if controller(self).active is not None:
            from vllm.v1.engine import EngineCoreRequestType
            self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))
        return {"operation": operation}
    except ControlError as error:
        return {"control_error": error.as_dict()}


def guard(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        def check_fence():
            failure = getattr(self, "_dynamic_kv_fatal", None)
            if failure:
                raise RuntimeError("KV publication uncertain: " + failure)

        check_fence()
        result = function(self, *args, **kwargs)
        if function.__name__ == "_process_engine_step":
            owned = getattr(self, "_dynamic_kv", None)
            if owned is not None:
                owned.advance(result)
        check_fence()
        return result

    return wrapped


def has_work(function):
    @wraps(function)
    def wrapped(self):
        owned = getattr(self, "_dynamic_kv", None)
        return bool(owned is not None and owned.active is not None) or function(self)

    return wrapped


def verify_model_load(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        result = function(self, *args, **kwargs)
        from .compat import verify_runtime_fresh
        verify_runtime_fresh()
        return result

    return wrapped


def capture_activation_peak(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        import torch
        before = torch.cuda.memory_allocated()
        result = function(self, *args, **kwargs)
        torch.cuda.synchronize()
        peak = max(0, torch.cuda.max_memory_allocated() - before)
        self._dynamic_kv_activation_peak = max(
            peak, getattr(self, "_dynamic_kv_activation_peak", 0)
        )
        return result

    return wrapped


def register():
    plugins = {name.strip() for name in os.environ.get("VLLM_PLUGINS", "").split(",") if name.strip()}
    if "dynamic_kv" not in plugins:
        return
    if plugins - {"dynamic_kv", "dynamic_kv_api"}:
        raise RuntimeError("Composition with other general plugins is not reviewed")
    install()


def install():
    from .compat import verify_runtime
    verify_runtime()
    for name in ("VLLM_SERVER_DEV_MODE", "VLLM_ALLOW_INSECURE_SERIALIZATION", "VLLM_USE_V2_MODEL_RUNNER"):
        if os.environ.get(name, "0") != "0":
            raise RuntimeError(name + " must be disabled")
    from vllm.v1.engine.core import EngineCore, EngineCoreProc
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    if getattr(EngineCore, "_dynamic_kv_installed", False):
        return
    utilities = (("dynamic_kv_status", status), ("dynamic_kv_alter", alter))
    for name, _ in utilities:
        if hasattr(EngineCore, name):
            raise RuntimeError(f"Refusing to replace existing {name}")
    from .prefix import admission
    EngineCore.add_request = admission(EngineCore.add_request)
    for name, function in utilities:
        setattr(EngineCore, name, function)
    for name in ("_handle_client_request", "_process_engine_step"):
        setattr(EngineCoreProc, name, guard(getattr(EngineCoreProc, name)))
    EngineCoreProc.has_work = has_work(EngineCoreProc.has_work)
    GPUModelRunner.load_model = verify_model_load(GPUModelRunner.load_model)
    GPUModelRunner.profile_run = capture_activation_peak(GPUModelRunner.profile_run)
    from .allocation import install_allocator_hook
    install_allocator_hook()
    EngineCore._dynamic_kv_installed = True
