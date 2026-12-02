import unittest
from unittest.mock import patch

import torch

from dynamic_kv_plugin.allocation import peak_backing
from dynamic_kv_plugin.native import LayerMigration, read_slots


class QuantImpl:
    def __init__(self, kind, keys, values, k_scales=None, v_scales=None):
        self._is_per_token_head_quant = kind != "bf16"
        self.kv_cache_dtype = kind
        self.head_size = keys.shape[-1]
        self.keys = keys
        self.values = values
        self._k_scale_cache = k_scales
        self._v_scale_cache = v_scales
        self.fp8_dtype = torch.float8_e4m3fn

    def _pth_key_value_caches(self, cache):
        return self.keys, self.values


class Writer:
    _is_per_token_head_quant = False
    head_size = 2
    kv_cache_dtype = "bfloat16"

    def do_kv_cache_update(self, layer, key, value, cache, slots):
        block_size = cache.shape[2]
        for index, slot in enumerate(slots.tolist()):
            block, offset = divmod(slot, block_size)
            cache[block, :, offset, : key.shape[-1]] = key[index]
            cache[block, :, offset, key.shape[-1] :] = value[index]


class Layer:
    def __init__(self, cache, impl):
        self.kv_cache = cache
        self.impl = impl
        self.kv_cache_dtype = "bfloat16"
        self.kv_cache_torch_dtype = cache.dtype
        self.query_quant = None

    def bind_kv_cache(self, cache):
        self.kv_cache = cache


class NativeConversionTests(unittest.TestCase):
    def test_bf16_fp8_and_int8_readback_math(self):
        slots = torch.tensor([0, 1], dtype=torch.int64)
        unused = torch.empty((1, 1, 2, 4), dtype=torch.uint8)

        fp8_keys = torch.tensor([[[[1.0, -2.0]], [[4.0, 0.5]]]], dtype=torch.float8_e4m3fn)
        fp8_values = torch.tensor([[[[3.0, 2.0]], [[-1.0, 8.0]]]], dtype=torch.float8_e4m3fn)
        scales = torch.tensor([[[0.5], [0.25]]], dtype=torch.float32)
        fp8 = QuantImpl(
            "fp8_per_token_head", fp8_keys.view(torch.uint8),
            fp8_values.view(torch.uint8), scales, scales,
        )
        key, value = read_slots(unused, fp8, slots)
        torch.testing.assert_close(key.float(), torch.tensor([[[0.5, -1.0]], [[1.0, 0.125]]]))
        torch.testing.assert_close(value.float(), torch.tensor([[[1.5, 1.0]], [[-0.25, 2.0]]]))

        int8_keys = torch.tensor([[[[10, -4]], [[-8, 6]]]], dtype=torch.int8)
        int8_values = torch.tensor([[[[2, 12]], [[4, -2]]]], dtype=torch.int8)
        int8 = QuantImpl(
            "int8_per_token_head", int8_keys, int8_values, scales, scales,
        )
        key, value = read_slots(unused, int8, slots)
        torch.testing.assert_close(key.float(), torch.tensor([[[5.0, -2.0]], [[-2.0, 1.5]]]))
        torch.testing.assert_close(value.float(), torch.tensor([[[1.0, 6.0]], [[1.0, -0.5]]]))

        bf16_cache = torch.tensor(
            [[[[1, 2, 5, 6], [3, 4, 7, 8]]]], dtype=torch.bfloat16
        )
        bf16 = QuantImpl("bf16", torch.empty(1, 1, 1, 2), torch.empty(1, 1, 1, 2))
        key, value = read_slots(bf16_cache, bf16, slots)
        torch.testing.assert_close(key.float(), torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.float32))
        torch.testing.assert_close(value.float(), torch.tensor([[[5, 6]], [[7, 8]]], dtype=torch.float32))

    def test_mirrored_write_is_copied_and_incomplete_publish_rejected(self):
        old = torch.zeros((1, 1, 4, 4), dtype=torch.bfloat16)
        target = torch.zeros_like(old)
        layer = Layer(old, Writer())
        migration = LayerMigration(layer, target, Writer(), chunk_slots=2)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            migration.publish()

        slots = torch.tensor([3], dtype=torch.int64)
        key = torch.tensor([[[9.0, 10.0]]], dtype=torch.bfloat16)
        value = torch.tensor([[[11.0, 12.0]]], dtype=torch.bfloat16)
        layer.impl.do_kv_cache_update(layer, key, value, old, slots)
        self.assertEqual(migration.mirrored_tokens, 1)
        torch.testing.assert_close(target[:, :, 3, :], old[:, :, 3, :])

        self.assertFalse(migration.advance())
        self.assertTrue(migration.advance())
        with patch("torch.cuda.synchronize"):
            migration.publish()
        self.assertTrue(migration.published)
        self.assertIs(layer.kv_cache, target)
        self.assertNotIn("do_kv_cache_update", vars(migration.old_impl))
        torch.testing.assert_close(target, old)

    def test_layerwise_peak_accounts_for_one_overlapping_layer(self):
        self.assertEqual(peak_backing(800, 400, 4), 900)
        self.assertEqual(peak_backing(400, 800, 4), 900)
        with self.assertRaises(ValueError):
            peak_backing(401, 800, 4)


if __name__ == "__main__":
    unittest.main()
