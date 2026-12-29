import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4E4M3Block16KVCacheMethod,
)
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHybridLinearKVPoolGetVHeadDim(CustomTestCase):
    def test_delegates_to_full_kv_pool_without_reading_value_buffer(self):
        full_kv_pool = SimpleNamespace(
            start_layer=0,
            get_v_head_dim=Mock(return_value=256),
            get_value_buffer=Mock(
                side_effect=AssertionError(
                    "get_v_head_dim must not read/dequantize full_kv_pool value buffer"
                )
            ),
        )
        pool = object.__new__(HybridLinearKVPool)
        pool.full_kv_pool = full_kv_pool

        self.assertEqual(pool.get_v_head_dim(), 256)
        full_kv_pool.get_v_head_dim.assert_called_once_with()
        full_kv_pool.get_value_buffer.assert_not_called()

    def test_falls_back_to_value_buffer_shape_when_subpool_lacks_getter(self):
        full_kv_pool = SimpleNamespace(
            start_layer=2,
            get_value_buffer=Mock(
                return_value=torch.empty((8, 2, 128), dtype=torch.bfloat16)
            ),
        )
        pool = object.__new__(HybridLinearKVPool)
        pool.full_kv_pool = full_kv_pool

        self.assertEqual(pool.get_v_head_dim(), 128)
        full_kv_pool.get_value_buffer.assert_called_once_with(2)

    def test_fp4_full_kv_pool_returns_logical_dim_without_dequantizing(self):
        quant_method = FP4E4M3Block16KVCacheMethod()
        full_kv_pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=256,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
            quant_method=quant_method,
        )
        pool = object.__new__(HybridLinearKVPool)
        pool.full_kv_pool = full_kv_pool

        # Raw FP4 buffer stores two 4-bit nibbles per byte (head_dim // 2).
        self.assertEqual(full_kv_pool.v_buffer[0].shape[-1], 128)
        with patch.object(
            quant_method,
            "dequantize_kv_tensor",
            side_effect=AssertionError("get_v_head_dim must not dequantize FP4 KV"),
        ) as mock_dequant:
            self.assertEqual(pool.get_v_head_dim(), 256)
        mock_dequant.assert_not_called()


if __name__ == "__main__":
    unittest.main()
