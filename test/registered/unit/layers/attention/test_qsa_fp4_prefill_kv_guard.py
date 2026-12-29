import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_mod
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.cp import interleave
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4E4M3Block16KVCacheMethod,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mem_cache_utils import routed
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_backend(pool, fp4_kv=None, slot_table=None):
    metadata = SimpleNamespace(
        token_slot_table=slot_table,
        kv_shard_slot_table=None,
        is_cuda_graph=False,
    )
    return SimpleNamespace(
        token_to_kv_pool=pool,
        kv_layers=pool.layer_router,
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.zeros((2, 16), dtype=torch.int32)
        ),
        req_to_token=None,
        _kv_shard_pool=None,
        _cp_kv_pending=None,
        _fp4_kv=Mock(return_value=fp4_kv),
        _try_fused_kv_attention=lambda *args, **kwargs: None,
        _is_speculative_paged_mode=lambda mode: False,
        _resolve_metadata=lambda fb: metadata,
        _pad_extend_output=QwenSparseAttnBackend._pad_extend_output,
        _fa3_qsa_supported=lambda *args, **kwargs: False,
    )


def _make_batch(prefix_len=4, extend_len=2):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[extend_len],
        seq_lens_cpu=[prefix_len + extend_len],
        extend_seq_lens=torch.tensor([extend_len], dtype=torch.int32),
        req_pool_indices=torch.tensor([0], dtype=torch.int32),
        out_cache_loc=torch.arange(prefix_len, prefix_len + extend_len),
        attn_cp_metadata=None,
    )


def _make_cuda_like_tensor(tensor):
    """Wrap a CPU tensor as a mock CUDA tensor for CPU-only dispatch tests."""
    proxy = Mock(wraps=tensor)
    proxy.is_cuda = True
    proxy.shape = tensor.shape
    proxy.dtype = tensor.dtype
    proxy.device = tensor.device
    proxy.__getitem__ = lambda self_obj, idx: _make_cuda_like_tensor(tensor[idx])
    proxy.reshape = lambda *args: _make_cuda_like_tensor(tensor.reshape(*args))
    proxy.contiguous = lambda: tensor.contiguous()
    return proxy


class TestQSAFP4PrefillKVGuard(CustomTestCase):
    def _make_routed_pool(self, *, dtype=torch.bfloat16, fp4=False):
        k_buf = torch.zeros((16, 2, 16 if fp4 else 32), dtype=dtype)
        v_buf = torch.zeros_like(k_buf)
        pool = SimpleNamespace(
            get_kv_buffer=Mock(
                side_effect=(
                    AssertionError("FP4 prefill must not call .kv() / get_kv_buffer")
                    if fp4
                    else lambda layer_id: (k_buf, v_buf)
                )
            ),
            get_key_buffer=Mock(
                side_effect=(
                    AssertionError("FP4 prefill must not call .key() / get_key_buffer")
                    if fp4
                    else lambda layer_id: k_buf
                )
            ),
            get_value_buffer=Mock(
                side_effect=(
                    AssertionError(
                        "FP4 prefill must not call .value() / get_value_buffer"
                    )
                    if fp4
                    else lambda layer_id: v_buf
                )
            ),
            set_kv_buffer=Mock(),
        )
        if fp4:
            pool.quant_method = FP4E4M3Block16KVCacheMethod()
            pool.get_raw_kv_buffer = Mock(
                return_value=(
                    k_buf,
                    v_buf,
                    torch.zeros((16, 2, 2), dtype=torch.uint8),
                    torch.zeros((16, 2, 2), dtype=torch.uint8),
                )
            )
        return routed(pool), k_buf, v_buf

    def test_fp4_chunked_prefill_never_calls_kv_getters(self):
        pool, k_raw, v_raw = self._make_routed_pool(dtype=torch.uint8, fp4=True)
        k_scales = torch.zeros((16, 2, 2), dtype=torch.uint8)
        v_scales = torch.zeros((16, 2, 2), dtype=torch.uint8)
        backend = _make_backend(pool, fp4_kv=(k_raw, v_raw, (k_scales, v_scales)))
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=32, scaling=0.25)
        batch = _make_batch(prefix_len=4, extend_len=2)
        q_raw = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        q_proxy = _make_cuda_like_tensor(q_raw)
        k_new = torch.randn(2, 2, 32, dtype=torch.bfloat16)
        v_new = torch.randn(2, 2, 32, dtype=torch.bfloat16)
        topk = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=torch.int32)
        expected = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        packed = (
            torch.zeros(6, 2, 32, dtype=torch.bfloat16),
            torch.zeros(6, 2, 32, dtype=torch.bfloat16),
        )

        with (
            patch.object(qsa_mod, "_is_npu", False),
            qsa_mod.envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(False),
            qsa_mod.envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.override(False),
            patch.object(
                qsa_mod, "pack_qsa_prefill_kv", return_value=packed
            ) as mock_pack,
            patch.object(
                qsa_mod, "sparse_gqa_fwd_interface_triton_ck", return_value=expected
            ) as mock_attn,
        ):
            out = QwenSparseAttnBackend._forward_extend(
                backend,
                q_proxy,
                k_new,
                v_new,
                layer,
                batch,
                save_kv_cache=True,
                topk_indices=topk,
            )

        pool.get_kv_buffer.assert_not_called()
        pool.get_key_buffer.assert_not_called()
        pool.get_value_buffer.assert_not_called()
        pool.set_kv_buffer.assert_called_once()
        mock_pack.assert_called_once()
        pack_kwargs = mock_pack.call_args.kwargs
        self.assertIs(pack_kwargs["k"], k_raw)
        self.assertIs(pack_kwargs["v"], v_raw)
        self.assertIs(pack_kwargs["k_scales"], k_scales)
        self.assertIs(pack_kwargs["v_scales"], v_scales)
        mock_attn.assert_called_once()
        torch.testing.assert_close(out, expected.reshape(2, -1))

    def test_fp4_prefill_rejects_save_kv_cache_false(self):
        pool, k_raw, v_raw = self._make_routed_pool(dtype=torch.uint8, fp4=True)
        scales = (
            torch.zeros((16, 2, 2), dtype=torch.uint8),
            torch.zeros((16, 2, 2), dtype=torch.uint8),
        )
        backend = _make_backend(pool, fp4_kv=(k_raw, v_raw, scales))
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=32, scaling=0.25)
        batch = _make_batch(prefix_len=4, extend_len=2)
        q_proxy = _make_cuda_like_tensor(torch.randn(2, 4, 32, dtype=torch.bfloat16))
        topk = torch.tensor([[0, 1], [0, 2]], dtype=torch.int32)

        with (
            patch.object(qsa_mod, "_is_npu", False),
            self.assertRaises(NotImplementedError),
        ):
            QwenSparseAttnBackend._forward_extend(
                backend,
                q_proxy,
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                layer,
                batch,
                save_kv_cache=False,
                topk_indices=topk,
            )

        pool.get_kv_buffer.assert_not_called()
        pool.get_key_buffer.assert_not_called()
        pool.get_value_buffer.assert_not_called()

    def test_fp8_chunked_prefill_keeps_paged_path_when_saving(self):
        pool, k_buf, v_buf = self._make_routed_pool(
            dtype=torch.float8_e4m3fn, fp4=False
        )
        slot_table = torch.arange(6, dtype=torch.int32).unsqueeze(0)
        backend = _make_backend(pool, fp4_kv=None, slot_table=slot_table)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=32, scaling=0.25)
        batch = _make_batch(prefix_len=4, extend_len=2)
        q_proxy = _make_cuda_like_tensor(torch.randn(2, 4, 32, dtype=torch.bfloat16))
        topk = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=torch.int32)
        expected = torch.randn(2, 4, 32, dtype=torch.bfloat16)

        with (
            patch.object(qsa_mod, "_is_npu", False),
            qsa_mod.envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(False),
            qsa_mod.envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.override(False),
            patch.object(
                qsa_mod, "sparse_gqa_paged_prefill_triton", return_value=expected
            ) as mock_paged,
            patch.object(qsa_mod, "pack_qsa_prefill_kv") as mock_pack,
        ):
            out = QwenSparseAttnBackend._forward_extend(
                backend,
                q_proxy,
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                layer,
                batch,
                save_kv_cache=True,
                topk_indices=topk,
            )

        pool.get_kv_buffer.assert_called_once_with(0)
        mock_paged.assert_called_once()
        self.assertIs(mock_paged.call_args.args[1], k_buf)
        self.assertIs(mock_paged.call_args.args[2], v_buf)
        mock_pack.assert_not_called()
        torch.testing.assert_close(out, expected.reshape(2, -1))

    def test_fp8_chunked_prefill_skips_kv_read_when_not_saving(self):
        pool, k_buf, v_buf = self._make_routed_pool(
            dtype=torch.float8_e4m3fn, fp4=False
        )
        slot_table = torch.arange(6, dtype=torch.int32).unsqueeze(0)
        backend = _make_backend(pool, fp4_kv=None, slot_table=slot_table)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=32, scaling=0.25)
        batch = _make_batch(prefix_len=4, extend_len=2)
        q_proxy = _make_cuda_like_tensor(torch.randn(2, 4, 32, dtype=torch.bfloat16))
        topk = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=torch.int32)
        expected = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        packed = (
            torch.zeros(6, 2, 32, dtype=torch.bfloat16),
            torch.zeros(6, 2, 32, dtype=torch.bfloat16),
        )

        with (
            patch.object(qsa_mod, "_is_npu", False),
            qsa_mod.envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(False),
            qsa_mod.envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.override(False),
            patch.object(qsa_mod, "sparse_gqa_paged_prefill_triton") as mock_paged,
            patch.object(
                qsa_mod, "pack_qsa_prefill_kv", return_value=packed
            ) as mock_pack,
            patch.object(
                qsa_mod, "sparse_gqa_fwd_interface_triton_ck", return_value=expected
            ) as mock_attn,
        ):
            out = QwenSparseAttnBackend._forward_extend(
                backend,
                q_proxy,
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                layer,
                batch,
                save_kv_cache=False,
                topk_indices=topk,
            )

        pool.get_kv_buffer.assert_not_called()
        pool.get_key_buffer.assert_called_once_with(0)
        pool.get_value_buffer.assert_called_once_with(0)
        mock_paged.assert_not_called()
        mock_pack.assert_called_once()
        self.assertIs(mock_pack.call_args.kwargs["k"], k_buf)
        self.assertIs(mock_pack.call_args.kwargs["v"], v_buf)
        mock_attn.assert_called_once()
        torch.testing.assert_close(out, expected.reshape(2, -1))

    def test_bf16_chunked_prefill_keeps_packed_path(self):
        pool, k_buf, v_buf = self._make_routed_pool(dtype=torch.bfloat16, fp4=False)
        backend = _make_backend(pool, fp4_kv=None)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=32, scaling=0.25)
        batch = _make_batch(prefix_len=4, extend_len=2)
        q_proxy = _make_cuda_like_tensor(torch.randn(2, 4, 32, dtype=torch.bfloat16))
        topk = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=torch.int32)
        expected = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        packed = (
            torch.zeros(6, 2, 32, dtype=torch.bfloat16),
            torch.zeros(6, 2, 32, dtype=torch.bfloat16),
        )

        with (
            patch.object(qsa_mod, "_is_npu", False),
            qsa_mod.envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(False),
            qsa_mod.envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.override(False),
            patch.object(qsa_mod, "sparse_gqa_paged_prefill_triton") as mock_paged,
            patch.object(
                qsa_mod, "pack_qsa_prefill_kv", return_value=packed
            ) as mock_pack,
            patch.object(
                qsa_mod, "sparse_gqa_fwd_interface_triton_ck", return_value=expected
            ),
        ):
            out = QwenSparseAttnBackend._forward_extend(
                backend,
                q_proxy,
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                layer,
                batch,
                save_kv_cache=True,
                topk_indices=topk,
            )

        pool.get_kv_buffer.assert_called_once_with(0)
        mock_paged.assert_not_called()
        mock_pack.assert_called_once()
        self.assertIs(mock_pack.call_args.kwargs["k"], k_buf)
        self.assertIs(mock_pack.call_args.kwargs["v"], v_buf)
        self.assertIsNone(mock_pack.call_args.kwargs["k_scales"])
        self.assertIsNone(mock_pack.call_args.kwargs["v_scales"])
        torch.testing.assert_close(out, expected.reshape(2, -1))

    def test_forward_extend_cp_rejects_fp4_without_dequantizing(self):
        pool, _, _ = self._make_routed_pool(dtype=torch.uint8, fp4=True)
        backend = _make_backend(pool)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=32, scaling=0.25)
        batch = _make_batch(prefix_len=4, extend_len=2)
        strategy = interleave.InterleaveCPStrategy(cp_size=2)

        with (
            patch.object(qsa_mod, "get_cp_strategy", return_value=strategy),
            patch.object(qsa_mod, "_gather_cp_kv") as mock_gather,
            self.assertRaises(NotImplementedError),
        ):
            QwenSparseAttnBackend._forward_extend_cp(
                backend,
                torch.randn(2, 4, 32, dtype=torch.bfloat16),
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                layer,
                batch,
                torch.tensor([[0, 1], [0, 2]], dtype=torch.int32),
                True,
            )

        pool.get_kv_buffer.assert_not_called()
        pool.get_key_buffer.assert_not_called()
        pool.get_value_buffer.assert_not_called()
        mock_gather.assert_not_called()

    def test_prefetch_cp_kv_rejects_fp4_before_gather(self):
        pool, _, _ = self._make_routed_pool(dtype=torch.uint8, fp4=True)
        backend = _make_backend(pool)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=32, scaling=0.25)
        batch = _make_batch(prefix_len=4, extend_len=2)

        with (
            patch.object(qsa_mod, "get_stream") as mock_stream,
            patch.object(qsa_mod, "_gather_cp_kv") as mock_gather,
            self.assertRaises(NotImplementedError),
        ):
            QwenSparseAttnBackend.prefetch_cp_kv(
                backend,
                layer,
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                torch.randn(2, 2, 32, dtype=torch.bfloat16),
                batch,
            )

        pool.get_kv_buffer.assert_not_called()
        pool.get_key_buffer.assert_not_called()
        pool.get_value_buffer.assert_not_called()
        mock_stream.assert_not_called()
        mock_gather.assert_not_called()
        self.assertIsNone(backend._cp_kv_pending)


if __name__ == "__main__":
    unittest.main()
