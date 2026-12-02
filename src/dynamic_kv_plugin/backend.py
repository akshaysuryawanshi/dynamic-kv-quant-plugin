"""Pinned synchronous engine adapter; no scheduler pause or block-pool rebuild."""

import os
from dataclasses import dataclass
from pathlib import Path

from .control import ControlError
from .config_issues import ConfigIssue, ConfigIssueCode
from .native import FORMATS, LayerMigration, make_impl, target_config, storage_dtype
from .allocation import allocate_layer, peak_backing
from .execution import validate_execution
from .hardware import inspect_hardware, require_operation


def validate_config(config):
    p, m, s, c = (config.parallel_config, config.model_config,
                  config.scheduler_config, config.cache_config)
    findings = []
    def require(ok, code, *, field="", detail=""):
        if not ok:
            findings.append(ConfigIssue(code, field=field, detail=detail))
    require(p.distributed_executor_backend == "uni", ConfigIssueCode.EXECUTOR)
    for name in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
                 "decode_context_parallel_size", "prefill_context_parallel_size"):
        require(getattr(p, name, 1) == 1, ConfigIssueCode.PARALLEL_SIZE, field=name)
    require(not config.use_v2_model_runner and not s.async_scheduling, ConfigIssueCode.SCHEDULING)
    try:
        validate_execution(config)
    except ValueError as error:
        findings.append(ConfigIssue(ConfigIssueCode.EXECUTION, detail=str(error)))
    require(str(m.dtype) == "torch.bfloat16" and m.quantization is None, ConfigIssueCode.MODEL)
    require(m.runner_type == "generate" and not m.is_encoder_decoder,
            ConfigIssueCode.MODEL)
    require(Path(m.model).is_dir() and not m.trust_remote_code, ConfigIssueCode.CHECKPOINT)
    require(not m.is_multimodal_model and not getattr(m, "enable_prompt_embeds", False), ConfigIssueCode.INPUT)
    from .prefix import validate_prefix_config
    validate_prefix_config(config)
    require(c.cache_dtype in ("auto", "bfloat16"), ConfigIssueCode.CACHE)
    require(not m.enable_sleep_mode and not getattr(m, "enable_cumem_allocator", False), ConfigIssueCode.ALLOCATOR)
    require(not p.enable_fault_tolerance and not p.use_ubatching,
            ConfigIssueCode.UNSUPPORTED_FEATURE, field="fault tolerance/ubatching")
    require(s.scheduler_cls is None and not p.worker_extension_cls, ConfigIssueCode.CUSTOM_RUNTIME)
    require(config.device_config.device_type == "cuda", ConfigIssueCode.DEVICE)
    require(config.attention_config.hisparse_config is None,
            ConfigIssueCode.UNSUPPORTED_FEATURE, field="HiSparse")
    require(not getattr(config.observability_config, "otlp_traces_endpoint", None),
            ConfigIssueCode.UNSUPPORTED_FEATURE, field="OTLP tracing")
    for name in ("speculative_config", "lora_config", "kv_transfer_config", "ec_transfer_config", "weight_transfer_config"):
        require(getattr(config, name, None) is None, ConfigIssueCode.UNSUPPORTED_FEATURE, field=name)
    offload = getattr(config, "offload_config", None)
    require(not offload or (not offload.uva.cpu_offload_gb and not offload.prefetch.offload_group_size),
            ConfigIssueCode.UNSUPPORTED_FEATURE, field="weight offload")
    require(not getattr(getattr(config, "aux_output_config", None), "enabled", False),
            ConfigIssueCode.UNSUPPORTED_FEATURE, field="auxiliary connectors")
    if findings:
        error = ValueError("Unsupported live KV configuration: " + "; ".join(item.message for item in findings))
        error.findings = tuple(findings)
        raise error


@dataclass
class MigrationResources:
    target: str | None = None
    plan: object | None = None
    caches: dict | None = None
    migration: object | None = None
    retire_pending: bool = False
    device_uncertain: bool = False


class EngineBackend:
    def __init__(self, engine):
        from .compat import verify_runtime_fresh
        verify_runtime_fresh()
        import torch
        from vllm.v1.engine.core import EngineCoreProc
        from vllm.v1.executor.uniproc_executor import UniProcExecutor
        from .capabilities import inspect_cache
        if type(engine) is not EngineCoreProc or type(engine.model_executor) is not UniProcExecutor:
            raise ValueError("Exact EngineCoreProc/UniProcExecutor required")
        validate_config(engine.vllm_config)
        if engine.batch_queue is not None:
            raise ValueError("In-flight batch queue is not supported")
        self.engine = engine
        self.runner = engine.model_executor.driver_worker.worker.model_runner
        config = self.runner.kv_cache_config
        context = self.runner.compilation_config.static_forward_context
        self.geometry, self.runner_indices = inspect_cache(
            config, context, self.runner.kv_caches, self.runner.shared_kv_cache_layers)
        self.hardware = inspect_hardware(self.runner.device, self.geometry)
        from .prefix import validate_prefix_runtime
        validate_prefix_runtime(engine)
        self.names = list(config.kv_cache_groups[0].layer_names)
        self.layers = {name: context[name] for name in self.names}
        self.allocation_policy = self.runner._dynamic_kv_allocation_policy
        self.execution_mode = validate_execution(engine.vllm_config)
        if self.allocation_policy == "layerwise":
            stores = [layer.kv_cache.untyped_storage() for layer in self.layers.values()]
            if (len({s.data_ptr() for s in stores}) != len(stores)
                    or any(s.nbytes() != config.num_blocks * config.kv_cache_groups[0].kv_cache_spec.page_size_bytes
                           for s in stores)):
                raise ValueError("Every layer must own exactly one independent native allocation")
        self.current_format = "bf16"
        self.published_layers = 0
        self.resources = MigrationResources()
        self.reserve_bytes = max(512 * 1024**2, getattr(self.runner, "_dynamic_kv_activation_peak", 0) + 256 * 1024**2)
        self.last_admission = None

    @property
    def unsafe(self):
        return bool(self.published_layers or self.resources.device_uncertain)

    def validate(self, target):
        require_operation(self.hardware, self.current_format)
        require_operation(self.hardware, target)
        if self.engine.is_scheduler_paused() or self.engine.model_executor.is_sleeping:
            raise ControlError("operation_conflict", "Engine is paused or sleeping")
        if self.resources.migration is not None or self.resources.caches is not None:
            raise ControlError("operation_conflict", "Migration backing is already owned")
        if target != self.current_format:
            self._admit(target_config(self.engine.vllm_config, self.runner.kv_cache_config, target))

    def _admit(self, plan):
        import torch
        need = plan.kv_cache_tensors[0].size
        if getattr(self, "allocation_policy", "shared") == "layerwise":
            source = self.runner.kv_cache_config.kv_cache_tensors[0].size
            need = peak_backing(source, need, len(self.names)) - source
        free, total = torch.cuda.mem_get_info()
        before_reclaim = free
        # A completed down-conversion leaves the larger old backing in PyTorch's
        # unused pool. Driver free alone would reject a feasible reverse switch.
        # Release only unused allocator blocks, then measure actual free bytes;
        # never count arbitrary reserved/fragmented bytes as available headroom.
        reclaimed = need + self.reserve_bytes > free
        if reclaimed:
            try:
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info()
            except Exception as exc:
                self.resources.device_uncertain = True
                self.fence("Allocator reclamation failed: " + type(exc).__name__)
                raise
        self.last_admission = {"target_bytes": need, "reserve_bytes": self.reserve_bytes,
                               "driver_free_bytes": free, "driver_total_bytes": total,
                               "driver_free_before_reclaim": before_reclaim,
                               "allocator_cache_reclaimed": reclaimed}
        if need + self.reserve_bytes > free:
            raise ControlError("headroom", "Insufficient temporary cache plus serving headroom")

    def begin(self, target):
        require_operation(self.hardware, self.current_format)
        require_operation(self.hardware, target)
        import torch
        from vllm.v1.worker.utils import allocate_kv_cache
        self.published_layers = 0
        resources = self.resources
        resources.target = target
        resources.plan = target_config(self.engine.vllm_config, self.runner.kv_cache_config, target)
        self._admit(resources.plan)
        resources.device_uncertain = True
        try:
            if self.allocation_policy == "shared":
                resources.caches = allocate_kv_cache(resources.plan, self.runner.device,
                    self.runner.cache_config.get_resolved_kv_cache_layout())
            else:
                name = self.names[0]
                resources.caches = {name: allocate_layer(resources.plan, name, self.runner.device,
                    self.runner.cache_config.get_resolved_kv_cache_layout())}
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            resources.device_uncertain = False  # Private allocation only; no live writes.
            raise
        resources.device_uncertain = False

    def advance(self):
        import torch
        resources = self.resources
        name = self.names[self.published_layers]
        resources.device_uncertain = True
        self._retire()
        if resources.migration is None:
            if name not in resources.caches:
                resources.caches[name] = allocate_layer(resources.plan, name, self.runner.device,
                    self.runner.cache_config.get_resolved_kv_cache_layout())
            resources.migration = LayerMigration(
                self.layers[name], resources.caches[name],
                make_impl(self.layers[name].impl, resources.target),
            )
        complete = resources.migration.advance()
        torch.cuda.synchronize()
        resources.device_uncertain = False
        copied = resources.migration.cursor
        mirrored = resources.migration.mirrored_tokens
        if complete:
            # Mark irreversible before changing any live reference.
            resources.device_uncertain = True
            if self.engine.batch_queue is not None:
                raise RuntimeError("In-flight batch queue appeared before publication")
            bound = self.runner.kv_caches[self.runner_indices[name]]
            if bound.data_ptr() != resources.migration.old_cache.data_ptr():
                raise RuntimeError("Runner binding changed during migration")
            resources.migration.publish()
            self.runner.kv_caches[self.runner_indices[name]] = resources.caches[name]
            self.published_layers += 1
            resources.migration = None
            if self.allocation_policy == "layerwise":
                del resources.caches[name]
                # Local references in this call must disappear before reclaim.
                resources.retire_pending = True
            resources.device_uncertain = False
        return self.published_layers == len(self.names), {
            "published_layers": self.published_layers, "total_layers": len(self.names),
            "layer": name, "copied_slots": copied, "mirrored_tokens": mirrored}

    def finish(self):
        import torch
        resources = self.resources
        resources.device_uncertain = True
        self._retire()
        # Retain block pool, request maps and metadata scratch. Only the spec's
        # representation changes; all indexing geometry was checked above.
        spec = resources.plan.kv_cache_groups[0].kv_cache_spec
        scheduler = self.engine.scheduler
        manager = scheduler.kv_cache_manager
        coordinator = manager.coordinator
        self.runner.kv_cache_config = resources.plan
        scheduler.kv_cache_config = manager.kv_cache_config = coordinator.kv_cache_config = resources.plan
        coordinator.kv_cache_spec = spec
        for typed_manager in coordinator.single_type_managers:
            typed_manager.kv_cache_spec = spec
        for groups in self.runner.attn_groups:
            for group in groups:
                group.kv_cache_spec = spec
                for builder in group.metadata_builders:
                    builder.kv_cache_spec = spec
        for config in (self.engine.vllm_config.cache_config, self.runner.cache_config):
            config.cache_dtype = FORMATS[resources.target]
        self.runner.kv_cache_dtype = storage_dtype(resources.target)
        self.current_format = resources.target
        resources.target = resources.plan = resources.caches = None
        torch.cuda.synchronize()
        self.published_layers = 0
        resources.device_uncertain = False

    def _retire(self):
        import torch
        if self.resources.retire_pending:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.resources.retire_pending = False

    def abort(self):
        import torch
        if self.unsafe:
            raise RuntimeError("Cannot roll back a published or uncertain cache")
        resources = self.resources
        if resources.migration is not None:
            resources.migration.detach()
        torch.cuda.synchronize()
        resources.target = resources.plan = resources.caches = resources.migration = None

    def fence(self, error):
        self.engine._dynamic_kv_fatal = error
        from vllm.v1.engine import EngineCoreRequestType
        self.engine.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

    def observe(self):
        import torch
        caches = [layer.kv_cache for layer in self.layers.values()]
        storage = {cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes() for cache in caches}
        owned = dict(storage)
        for cache in (self.resources.caches or {}).values():
            owned[cache.untyped_storage().data_ptr()] = cache.untyped_storage().nbytes()
        return {"engine_pid": os.getpid(), "num_blocks": self.runner.kv_cache_config.num_blocks,
                "geometry": self.geometry, "hardware": self.hardware,
                "prefix_caching": bool(self.engine.vllm_config.cache_config.enable_prefix_caching),
                "prefix_cache_policy": "precision-generation" if self.engine.vllm_config.cache_config.enable_prefix_caching else None,
                "allocation_policy": self.allocation_policy, "execution_mode": self.execution_mode,
                "owned_kv_backing_bytes": sum(owned.values()),
                "block_pool_identity": id(self.engine.scheduler.kv_cache_manager.block_pool),
                "layer_formats": [layer.impl.kv_cache_dtype for layer in self.layers.values()],
                "kv_backing_bytes": sum(storage.values()), "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                "cuda_reserved_bytes": torch.cuda.memory_reserved(), "admission": self.last_admission,
                "requests": len(self.engine.scheduler.requests)}
