"""Native APC identities scoped to engine precision history.

Only fresh requests are rehashed, at serialized EngineCore admission. Native
requests retain their namespace through output hashing, waiting and preemption.
No cache storage, block ownership or eviction behavior is replaced.
"""
from functools import wraps
import json
from uuid import uuid4


def validate_prefix_config(config):
    c = config.cache_config
    if not c.enable_prefix_caching:
        return
    if c.prefix_caching_hash_algo not in ("sha256", "sha256_cbor"):
        raise ValueError("Live prefix caching requires native SHA256 hashing")
    if c.prefix_match_unit not in (None, c.block_size):
        raise ValueError("Live prefix caching requires full physical block matches")
    if getattr(config.kv_events_config, "enable_kv_cache_events", False):
        raise ValueError("KV cache event publishing is outside the live prefix profile")


def validate_prefix_runtime(engine):
    from vllm.v1.core.kv_cache_coordinator import UnitaryKVCacheCoordinator
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    manager = engine.scheduler.kv_cache_manager
    enabled = bool(engine.vllm_config.cache_config.enable_prefix_caching)
    if bool(manager.enable_caching) != enabled:
        raise ValueError("Prefix configuration and native manager disagree")
    if not enabled:
        return
    coordinator = manager.coordinator
    pool = manager.block_pool
    typed = coordinator.single_type_managers
    block = manager.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
    if (type(coordinator) is not UnitaryKVCacheCoordinator or len(typed) != 1
            or type(typed[0]) is not FullAttentionManager
            or not typed[0].enable_caching or not pool.enable_caching
            or pool is not coordinator.block_pool or pool is not typed[0].block_pool
            or pool.hash_block_size != block or coordinator.block_size != block
            or typed[0].block_size != block or typed[0].cache_hit_alignment_tokens != block
            or coordinator.enable_partial_hash_hits
            or manager.enable_kv_cache_events or engine.request_block_hasher is None):
        raise ValueError("Only native full-block, single-group prefix caching is reviewed")


def prepare_request(request, block_hasher, instance_id, revision, migrating, nonce_factory=uuid4):
    from vllm.v1.request import Request
    if (type(request) is not Request or block_hasher is None
            or request._block_hasher is not block_hasher
            or request.num_computed_tokens != 0 or request.num_output_tokens != 0
            or hasattr(request, "_dynamic_kv_prefix_prepared")):
        raise ValueError("Prefix identity must be assigned once before native admission")
    if request.cache_salt is not None and type(request.cache_salt) is not str:
        raise ValueError("Native cache salt must be text or absent")
    request.cache_salt = json.dumps([
        "dynamic-kvq-prefix-v1", instance_id, revision,
        str(nonce_factory()) if migrating else None, request.cache_salt],
        ensure_ascii=True, separators=(",", ":"))
    # Input preprocessing hashes before this serialized boundary. Replace that
    # stale chain completely; future native incremental hashes inherit our salt.
    request.block_hashes.clear()
    request.update_block_hashes()
    request._dynamic_kv_prefix_prepared = True


def admission(fn):
    @wraps(fn)
    def wrapped(self, request, *args, **kwargs):
        if self.vllm_config.cache_config.enable_prefix_caching:
            from .plugin import controller
            c = controller(self)
            if c.fatal or getattr(self, "_dynamic_kv_fatal", None):
                raise RuntimeError("Live KV state uncertain; restart required")
            # Native StreamingUpdate ignores the incoming salt/hash chain and
            # extends the existing logical request. Never rekey owned blocks.
            if request.request_id not in self.scheduler.requests:
                prepare_request(
                    request, self.request_block_hasher,
                    c.controller_id, c.generation, c.active is not None,
                )
        return fn(self, request, *args, **kwargs)
    return wrapped
