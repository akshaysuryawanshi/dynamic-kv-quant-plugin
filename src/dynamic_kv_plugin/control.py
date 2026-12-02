"""Engine-thread-owned KV conversion state, independent of torch and HTTP."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from time import monotonic_ns
from uuid import uuid4

PROTOCOL_VERSION = 1
DEFAULT_TIMEOUT_MS = 120_000
MAX_TIMEOUT_MS = 3_600_000


class ControlError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)

    def as_dict(self):
        return {"code": self.code, "message": str(self)}


class OperationDeadline(TimeoutError):
    pass


def release_exception_frames(error):
    """Do not retain candidate GPU tensors through exception tracebacks."""
    pending, visited = [error], set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        pending.extend(e for e in (current.__cause__, current.__context__) if e is not None)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        current.__traceback__ = None
        current.__cause__ = current.__context__ = None


@dataclass
class Operation:
    operation_id: str
    target: str
    state: str
    timeout_ms: int
    started_ns: int
    deadline_ns: int
    generation: int
    slice_count: int = 0
    serving_steps: int = 0
    published_layers: int = 0
    total_layers: int = 0
    finished_ns: int | None = None
    error: str | None = None
    error_code: str | None = None


def operation_summary(operation):
    if operation is None:
        return None
    return deepcopy({key: value for key, value in asdict(operation).items() if value is not None})


class Controller:
    """Serialize one conversion and retain only its latest volatile status."""

    def __init__(self, backend, clock=monotonic_ns):
        self.backend = backend
        self.clock = clock
        self.controller_id = str(uuid4())
        self.generation = 0
        self.active = None
        self.latest = None
        self.fatal = None

    @property
    def current_format(self):
        return self.backend.current_format

    def status(self):
        return {
            "protocol": PROTOCOL_VERSION,
            "controller_id": self.controller_id,
            "generation": self.generation,
            "format": self.current_format,
            "restart_required": self.fatal is not None,
            "fatal": self.fatal,
            "active": operation_summary(self.active),
            "operation": operation_summary(self.latest),
        }

    def alter(self, target, timeout_ms=DEFAULT_TIMEOUT_MS):
        if self.fatal:
            raise ControlError("unavailable", "Engine requires restart")
        if self.active is not None:
            raise ControlError("operation_conflict", "Another conversion is in progress")
        if type(target) is not str or target not in {"bf16", "fp8", "int8"}:
            raise ControlError("invalid_request", "target must be bf16, fp8 or int8")
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= MAX_TIMEOUT_MS:
            raise ControlError(
                "invalid_request", f"timeout_ms must be an integer in 1..{MAX_TIMEOUT_MS}"
            )
        try:
            self.backend.validate(target)
        except ControlError:
            if self.backend.unsafe:
                self.fatal = "Validation failed with uncertain device state"
                self.backend.fence(self.fatal)
                raise ControlError("unavailable", "Engine requires restart") from None
            raise
        except Exception as error:
            if self.backend.unsafe:
                self.fatal = f"Validation failed with uncertain device state: {type(error).__name__}"[:2048]
                self.backend.fence(self.fatal)
                release_exception_frames(error)
                raise ControlError("unavailable", "Engine requires restart") from None
            message = f"{type(error).__name__}: {error}"[:2048]
            release_exception_frames(error)
            raise ControlError("invalid_request", message) from None
        now = self.clock()
        if target == self.current_format:
            operation = Operation(
                operation_id=str(uuid4()), target=target, state="unchanged",
                timeout_ms=timeout_ms, started_ns=now, deadline_ns=now,
                generation=self.generation, finished_ns=now,
            )
            self.latest = operation
            return operation_summary(operation)
        # New admissions must not reuse completed-prefix blocks from the prior
        # representation; active requests keep their existing generation.
        self.generation += 1
        operation = Operation(
            operation_id=str(uuid4()), target=target, state="preparing",
            timeout_ms=timeout_ms, started_ns=now,
            deadline_ns=now + timeout_ms * 1_000_000,
            generation=self.generation,
        )
        self.active = self.latest = operation
        return operation_summary(operation)

    def advance(self, model_executed=False):
        operation = self.active
        if operation is None:
            return
        operation.serving_steps += bool(model_executed)
        try:
            if self.clock() >= operation.deadline_ns:
                raise OperationDeadline("Conversion deadline exceeded at an engine boundary")
            if operation.state == "preparing":
                self.backend.begin(operation.target)
                operation.state = "migrating"
            else:
                done, progress = self.backend.advance()
                operation.slice_count += 1
                operation.published_layers = progress["published_layers"]
                operation.total_layers = progress["total_layers"]
                if done:
                    self.backend.finish()
                    self._finish("completed")
        except Exception as error:
            operation.error = f"{type(error).__name__}: {error}"[:2048]
            timed_out = isinstance(error, OperationDeadline)
            if self.backend.unsafe:
                self._fence(operation, error)
            else:
                try:
                    self.backend.abort()
                except Exception as cleanup:
                    self._fence(operation, cleanup, prefix="Cleanup failed")
                else:
                    operation.error_code = "deadline_exceeded" if timed_out else "conversion_rejected"
                    self._finish("timed_out" if timed_out else "rejected")
            release_exception_frames(error)

    def _fence(self, operation, error, prefix="Conversion failed after publication"):
        self.fatal = f"{prefix}: {type(error).__name__}: {error}"[:2048]
        operation.error = self.fatal
        operation.error_code = "restart_required"
        self.backend.fence(self.fatal)
        self._finish("failed_unsafe")

    def _finish(self, state):
        operation = self.active
        operation.state = state
        operation.finished_ns = self.clock()
        self.active = None
