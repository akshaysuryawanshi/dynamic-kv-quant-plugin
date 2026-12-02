import unittest

from dynamic_kv_plugin.control import ControlError, Controller


class Backend:
    def __init__(self):
        self.current_format = "bf16"
        self.unsafe = False
        self.published_layers = 0
        self.fail_begin = None
        self.fail_advance = None
        self.abort_count = 0
        self.fenced = None
        self.advance_plan = [(True, 1, 1)]
        self.publication_count = 0

    def validate(self, target):
        if getattr(self, "fail_validate", None):
            raise self.fail_validate
        if target == "int8" and getattr(self, "reject_int8", False):
            raise ControlError("unsupported_hardware", "INT8 unavailable")

    def begin(self, target):
        if self.fail_begin:
            raise self.fail_begin
        self.target = target

    def advance(self):
        item = self.advance_plan.pop(0)
        if isinstance(item, Exception):
            raise item
        done, published, total = item
        self.published_layers = published
        if published:
            self.unsafe = True
            self.publication_count += 1
        return done, {"published_layers": published, "total_layers": total}

    def finish(self):
        self.current_format = self.target
        self.published_layers = 0
        self.unsafe = False

    def abort(self):
        self.abort_count += 1

    def fence(self, message):
        self.fenced = message


class Clock:
    def __init__(self, *values):
        self.values = list(values)
        self.last = self.values[-1]

    def __call__(self):
        if self.values:
            self.last = self.values.pop(0)
        return self.last


class ControllerTests(unittest.TestCase):
    def test_complete_conversion_retains_only_latest_operation(self):
        backend = Backend()
        owned = Controller(backend, clock=Clock(100, 200, 300))
        started = owned.alter("fp8", timeout_ms=1_000)
        self.assertEqual(started["state"], "preparing")
        self.assertEqual(owned.generation, 1)
        owned.advance(model_executed=True)
        owned.advance(model_executed=False)
        status = owned.status()
        self.assertIsNone(status["active"])
        self.assertEqual(status["format"], "fp8")
        self.assertEqual(status["operation"]["state"], "completed")
        self.assertEqual(status["operation"]["serving_steps"], 1)
        self.assertEqual(status["operation"]["published_layers"], 1)

    def test_concurrent_operation_is_rejected(self):
        owned = Controller(Backend(), clock=Clock(0))
        owned.alter("fp8")
        with self.assertRaisesRegex(ControlError, "Another conversion"):
            owned.alter("int8")

    def test_prepublication_failure_cleans_up_without_fencing(self):
        backend = Backend()
        backend.fail_begin = RuntimeError("private allocation failed")
        owned = Controller(backend, clock=Clock(0, 1, 2))
        owned.alter("fp8")
        owned.advance()
        self.assertEqual(backend.abort_count, 1)
        self.assertIsNone(owned.fatal)
        self.assertEqual(owned.status()["operation"]["state"], "rejected")

    def test_postpublication_failure_fences_engine(self):
        backend = Backend()
        backend.advance_plan = [
            (False, 1, 2),
            RuntimeError("publication uncertain"),
        ]
        owned = Controller(backend, clock=Clock(0, 1, 2, 3))
        owned.alter("fp8")
        owned.advance()
        owned.advance()
        self.assertEqual(backend.publication_count, 1)
        self.assertEqual(owned.status()["active"]["published_layers"], 1)
        owned.advance()
        self.assertIsNotNone(backend.fenced)
        self.assertTrue(owned.status()["restart_required"])
        self.assertEqual(owned.status()["operation"]["state"], "failed_unsafe")

    def test_deadline_is_checked_at_engine_boundary(self):
        backend = Backend()
        owned = Controller(backend, clock=Clock(0, 1_000_001, 1_000_002))
        owned.alter("fp8", timeout_ms=1)
        owned.advance()
        result = owned.status()["operation"]
        self.assertEqual(result["state"], "timed_out")
        self.assertEqual(result["error_code"], "deadline_exceeded")
        self.assertEqual(backend.abort_count, 1)

    def test_noop_does_not_advance_prefix_generation(self):
        owned = Controller(Backend(), clock=Clock(5))
        result = owned.alter("bf16")
        self.assertEqual(result["state"], "unchanged")
        self.assertEqual(owned.generation, 0)

    def test_validation_failure_is_structured_before_mutation(self):
        backend = Backend()
        backend.fail_validate = ValueError("changed planner")
        owned = Controller(backend, clock=Clock(0))
        with self.assertRaises(ControlError) as caught:
            owned.alter("fp8")
        self.assertEqual(caught.exception.code, "invalid_request")
        self.assertIsNone(owned.active)

    def test_uncertain_validation_failure_fences(self):
        backend = Backend()
        backend.fail_validate = RuntimeError("allocator uncertain")
        backend.unsafe = True
        owned = Controller(backend, clock=Clock(0))
        with self.assertRaises(ControlError) as caught:
            owned.alter("fp8")
        self.assertEqual(caught.exception.code, "unavailable")
        self.assertTrue(owned.status()["restart_required"])
        self.assertIsNotNone(backend.fenced)


if __name__ == "__main__":
    unittest.main()
