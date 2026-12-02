"""Minimal HTTP control surface for a trusted vLLM deployment."""

import asyncio
import os
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from .control import DEFAULT_TIMEOUT_MS, MAX_TIMEOUT_MS, PROTOCOL_VERSION

_STARTUP_TIMEOUT_SECONDS = 30.0
_UTILITY_LIMIT = 4
_CONTROL_ERROR_STATUS = {
    "invalid_request": 422,
    "headroom": 422,
    "unsupported_hardware": 422,
    "operation_conflict": 409,
    "unavailable": 503,
}
_OPERATION_STATUS = {
    "preparing": 202,
    "migrating": 202,
    "rejected": 409,
    "timed_out": 409,
    "failed_unsafe": 503,
}


class _DynamicKVRoute(APIRoute):
    """Keep plugin errors independent of vLLM's OpenAI handlers."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def dispatch(request):
            try:
                return await handler(request)
            except HTTPException as error:
                return JSONResponse(
                    {"detail": error.detail}, status_code=error.status_code,
                    headers=error.headers,
                )
            except RequestValidationError as error:
                findings = [
                    {key: value for key, value in item.items() if key in {"type", "loc", "msg"}}
                    for item in error.errors()
                ]
                return JSONResponse({"detail": findings}, status_code=422)

        return dispatch


class _UtilityTasks:
    """Own utility calls after HTTP cancellation or response loss."""

    def __init__(self):
        self.tasks = set()
        self.unavailable = False

    def _done(self, task):
        try:
            if task.cancelled() or task.exception() is not None:
                self.unavailable = True
        except BaseException:
            self.unavailable = True
        finally:
            self.tasks.discard(task)

    async def call(self, engine, method, *args):
        if self.unavailable:
            raise HTTPException(503, "Dynamic-KV utility transport failed; restart the API process")
        if len(self.tasks) >= _UTILITY_LIMIT:
            raise HTTPException(429, "Too many outstanding dynamic-KV utility calls")

        async def invoke():
            result = await engine.engine_core.call_utility_async(method, *args)
            _validate_result(result, method)
            return result

        task = asyncio.create_task(invoke())
        self.tasks.add(task)
        task.add_done_callback(self._done)
        return await asyncio.shield(task)


def _registry(state):
    owned = getattr(state, "dynamic_kv_utility_tasks", None)
    if owned is None:
        owned = state.dynamic_kv_utility_tasks = _UtilityTasks()
    return owned


def _client(request):
    engine = getattr(request.app.state, "dynamic_kv_client", None)
    if engine is None:
        raise HTTPException(503, "Dynamic-KV engine is not initialized")
    return engine


def _validate_result(result, method):
    if not isinstance(result, dict):
        raise ValueError("Engine utility result must be a dictionary")
    if "control_error" in result:
        error = result["control_error"]
        if (
            not isinstance(error, dict) or set(error) != {"code", "message"}
            or error.get("code") not in _CONTROL_ERROR_STATUS
            or not isinstance(error.get("message"), str) or len(error["message"]) > 4096
        ):
            raise ValueError("Malformed engine control error")
    elif method == "dynamic_kv_alter":
        operation = result.get("operation")
        states = {"preparing", "migrating", "completed", "unchanged", "rejected", "timed_out", "failed_unsafe"}
        if not isinstance(operation, dict) or operation.get("state") not in states:
            raise ValueError("Malformed engine alter result")


def _validate_initial_status(initial):
    _validate_result(initial, "dynamic_kv_status")
    if (
        initial.get("protocol") != PROTOCOL_VERSION
        or initial.get("fatal") is not None
        or initial.get("restart_required") is not False
        or not isinstance(initial.get("controller_id"), str)
    ):
        raise RuntimeError("Dynamic-KV controller did not initialize safely")


async def _call(registry, engine, method, *args):
    if registry.unavailable:
        raise HTTPException(503, "Dynamic-KV utility transport failed; restart the API process")
    try:
        await engine.check_health()
    except Exception as error:
        registry.unavailable = True
        raise HTTPException(503, "Engine is unavailable") from error
    try:
        result = await registry.call(engine, method, *args)
    except (HTTPException, asyncio.CancelledError):
        raise
    except Exception as error:
        registry.unavailable = True
        raise HTTPException(
            503, "Engine utility response was lost; restart the API process before retrying"
        ) from error
    if "control_error" in result:
        error = result["control_error"]
        raise HTTPException(_CONTROL_ERROR_STATUS[error["code"]], error)
    return result


class AlterBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    target: Literal["bf16", "fp8", "int8"]
    timeout_ms: int = Field(default=DEFAULT_TIMEOUT_MS, ge=1, le=MAX_TIMEOUT_MS)


class DynamicKVEndpoints:
    name = "dynamic_kv_api"
    required_tasks = ("generate",)

    def attach_router(self, app):
        router = APIRouter(prefix="/v1/dynamic-kv", route_class=_DynamicKVRoute)
        registry = _registry(app.state)

        @router.get("/status")
        async def status(request: Request):
            return await _call(registry, _client(request), "dynamic_kv_status")

        @router.post("/alter")
        async def alter(body: AlterBody, request: Request):
            result = await _call(
                registry, _client(request), "dynamic_kv_alter", body.target, body.timeout_ms
            )
            return JSONResponse(
                result, status_code=_OPERATION_STATUS.get(result["operation"]["state"], 200)
            )

        app.include_router(router)

    async def init_state(self, engine_client, state, args):
        from .compat import verify_runtime

        verify_runtime()
        enabled = {name.strip() for name in os.environ.get("VLLM_PLUGINS", "").split(",")}
        if not {"dynamic_kv", "dynamic_kv_api"} <= enabled:
            raise RuntimeError("Enable both dynamic_kv and dynamic_kv_api plugins")
        if not hasattr(getattr(engine_client, "engine_core", None), "call_utility_async"):
            raise RuntimeError("Requires the asynchronous multiprocess EngineClient")
        if getattr(args, "api_server_count", 1) not in (None, 1):
            raise RuntimeError("One API server process is supported")

        state.dynamic_kv_client = None
        initial = await asyncio.wait_for(
            engine_client.engine_core.call_utility_async("dynamic_kv_status"),
            timeout=_STARTUP_TIMEOUT_SECONDS,
        )
        _validate_initial_status(initial)
        state.dynamic_kv_client = engine_client
