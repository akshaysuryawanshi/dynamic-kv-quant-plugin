import json
import sys
import types
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from dynamic_kv_plugin.compat import runtime_profile
from dynamic_kv_plugin.endpoints import AlterBody, _validate_result
from dynamic_kv_plugin.prefix import prepare_request
from dynamic_kv_plugin import plugin


class PrefixRequest:
    def __init__(self):
        self._block_hasher = object()
        self.num_computed_tokens = 0
        self.num_output_tokens = 0
        self.cache_salt = "caller"
        self.block_hashes = ["stale"]
        self.updated = 0

    def update_block_hashes(self):
        self.updated += 1


class PrefixAndPackageTests(unittest.TestCase):
    def test_prefix_namespace_binds_generation_and_migration_nonce(self):
        module = types.ModuleType("vllm.v1.request")
        module.Request = PrefixRequest
        request = PrefixRequest()
        hasher = request._block_hasher
        with patch.dict(sys.modules, {"vllm.v1.request": module}):
            prepare_request(
                request, hasher, "controller", 7, True,
                nonce_factory=lambda: "nonce",
            )
        self.assertEqual(
            json.loads(request.cache_salt),
            ["dynamic-kvq-prefix-v1", "controller", 7, "nonce", "caller"],
        )
        self.assertEqual(request.block_hashes, [])
        self.assertEqual(request.updated, 1)
        with patch.dict(sys.modules, {"vllm.v1.request": module}):
            with self.assertRaisesRegex(ValueError, "assigned once"):
                prepare_request(request, hasher, "controller", 8, False)

    def test_strict_public_schema_keeps_int8(self):
        self.assertEqual(AlterBody(target="int8").target, "int8")
        with self.assertRaises(ValidationError):
            AlterBody(target="fp8", timeout_ms="10")
        with self.assertRaises(ValidationError):
            AlterBody(target="fp8", extra=True)

    def test_profiles_select_exact_versions(self):
        self.assertEqual(runtime_profile("0.32.0")["versions"]["vllm"], "0.32.0")
        self.assertEqual(runtime_profile("0.33.0")["versions"]["vllm"], "0.33.0")
        with self.assertRaisesRegex(RuntimeError, "Unsupported"):
            runtime_profile("0.34.0")

    def test_malformed_native_results_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Malformed"):
            _validate_result({"operation": {"state": "invented"}}, "dynamic_kv_alter")
        with self.assertRaisesRegex(ValueError, "Malformed"):
            _validate_result(
                {"control_error": {"code": "unknown", "message": "x"}},
                "dynamic_kv_alter",
            )

    def test_development_routes_are_refused_before_hook_installation(self):
        with patch("dynamic_kv_plugin.compat.verify_runtime"), patch.dict(
            "os.environ", {"VLLM_SERVER_DEV_MODE": "1"}, clear=True
        ):
            with self.assertRaisesRegex(RuntimeError, "VLLM_SERVER_DEV_MODE"):
                plugin.install()


if __name__ == "__main__":
    unittest.main()
