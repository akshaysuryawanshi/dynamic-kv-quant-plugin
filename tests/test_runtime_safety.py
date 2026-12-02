import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from dynamic_kv_plugin.backend import EngineBackend, MigrationResources
from dynamic_kv_plugin.endpoints import _UtilityTasks
from dynamic_kv_plugin.plugin import guard, has_work


class Migration:
    def __init__(self):
        self.detached = False

    def detach(self):
        self.detached = True


class RuntimeSafetyTests(unittest.TestCase):
    def test_actual_abort_releases_candidate_references(self):
        backend = EngineBackend.__new__(EngineBackend)
        migration = Migration()
        backend.resources = MigrationResources(
            target="fp8", plan=object(), caches={"layer": object()},
            migration=migration,
        )
        backend.published_layers = 0
        with patch("torch.cuda.synchronize"):
            backend.abort()
        self.assertTrue(migration.detached)
        self.assertIsNone(backend.resources.target)
        self.assertIsNone(backend.resources.plan)
        self.assertIsNone(backend.resources.caches)
        self.assertIsNone(backend.resources.migration)

    def test_actual_retirement_synchronizes_then_releases_allocator_cache(self):
        backend = EngineBackend.__new__(EngineBackend)
        backend.resources = MigrationResources(retire_pending=True)
        with patch("torch.cuda.synchronize") as synchronize, patch(
            "torch.cuda.empty_cache"
        ) as empty_cache:
            backend._retire()
        synchronize.assert_called_once_with()
        empty_cache.assert_called_once_with()
        self.assertFalse(backend.resources.retire_pending)

    def test_idle_loop_treats_active_conversion_as_native_work(self):
        engine = SimpleNamespace(_dynamic_kv=SimpleNamespace(active=object()))
        wrapped = has_work(lambda self: False)
        self.assertTrue(wrapped(engine))
        engine._dynamic_kv.active = None
        self.assertFalse(wrapped(engine))

    def test_engine_guard_rejects_fatal_state_before_native_step(self):
        called = []

        def _process_engine_step(self):
            called.append(True)
            return False

        wrapped = guard(_process_engine_step)
        engine = SimpleNamespace(_dynamic_kv_fatal="published layer uncertain")
        with self.assertRaisesRegex(RuntimeError, "publication uncertain"):
            wrapped(engine)
        self.assertEqual(called, [])


class UtilityOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_cancellation_does_not_cancel_dispatched_utility(self):
        release = asyncio.Event()

        class Core:
            async def call_utility_async(self, method, *args):
                await release.wait()
                return {"protocol": 1}

        registry = _UtilityTasks()
        engine = SimpleNamespace(engine_core=Core())
        waiter = asyncio.create_task(registry.call(engine, "dynamic_kv_status"))
        await asyncio.sleep(0)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        self.assertEqual(len(registry.tasks), 1)
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(len(registry.tasks), 0)
        self.assertFalse(registry.unavailable)

    async def test_lost_utility_reply_fences_api_transport(self):
        class Core:
            async def call_utility_async(self, method, *args):
                raise RuntimeError("reply lost")

        registry = _UtilityTasks()
        engine = SimpleNamespace(engine_core=Core())
        with self.assertRaisesRegex(RuntimeError, "reply lost"):
            await registry.call(engine, "dynamic_kv_status")
        await asyncio.sleep(0)
        self.assertTrue(registry.unavailable)


if __name__ == "__main__":
    unittest.main()
