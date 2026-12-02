"""Structured configuration findings with stable presentation."""

from dataclasses import dataclass
from enum import StrEnum


class ConfigIssueCode(StrEnum):
    EXECUTOR = "executor"
    PARALLEL_SIZE = "parallel_size"
    SCHEDULING = "scheduling"
    EXECUTION = "execution"
    MODEL = "model"
    CHECKPOINT = "checkpoint"
    INPUT = "input"
    CACHE = "cache"
    ALLOCATOR = "allocator"
    CUSTOM_RUNTIME = "custom_runtime"
    DEVICE = "device"
    UNSUPPORTED_FEATURE = "unsupported_feature"


@dataclass(frozen=True)
class ConfigIssue:
    code: ConfigIssueCode
    field: str = ""
    detail: str = ""

    @property
    def message(self):
        return _MESSAGES[self.code].format(field=self.field, detail=self.detail)


_MESSAGES = {
    ConfigIssueCode.EXECUTOR: "--distributed-executor-backend uni required",
    ConfigIssueCode.PARALLEL_SIZE: "{field} must equal 1",
    ConfigIssueCode.SCHEDULING: "V1 synchronous scheduling required",
    ConfigIssueCode.EXECUTION: "{detail}",
    ConfigIssueCode.MODEL: "unquantized BF16 decoder-only generation required",
    ConfigIssueCode.CHECKPOINT: "local checkpoint without remote code required",
    ConfigIssueCode.INPUT: "text token inputs only",
    ConfigIssueCode.CACHE: "initial ordinary BF16 KV required",
    ConfigIssueCode.ALLOCATOR: "sleep/CuMem allocator unsupported",
    ConfigIssueCode.CUSTOM_RUNTIME: "native scheduler and worker required",
    ConfigIssueCode.DEVICE: "CUDA required",
    ConfigIssueCode.UNSUPPORTED_FEATURE: "{field} unsupported",
}
