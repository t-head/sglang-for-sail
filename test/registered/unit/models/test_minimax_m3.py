"""Unit tests for MiniMax-M3 decoder FFN argument routing."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import torch

from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp import padding as cp_padding
from sglang.srt.layers.cp import zigzag
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.minimax_m3 import MiniMaxM3DecoderLayer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration


class TestMiniMaxM3DecoderLayer(CustomTestCase):
    def _run_decoder_layer(self, *, sparse, rows):
        hidden = torch.ones(rows, 4)
        batch = SimpleNamespace(num_token_non_padded=rows, multiplier=3)
        identity = lambda x, forward_batch, **kwargs: x
        boundary = SimpleNamespace(prepare=identity, finish=identity)

        def sparse_mlp(*, hidden_states, forward_batch):
            return hidden_states * forward_batch.multiplier

        def dense_mlp(x, forward_batch=None):
            if not rows:
                raise AssertionError("empty dense batches must skip the MLP")
            return x * forward_batch.multiplier

        ffn_exit = SimpleNamespace(finish=lambda x: x + 2)
        layer = SimpleNamespace(
            is_layer_sparse=sparse,
            _norm_quant=None,
            attn_boundary=boundary,
            ffn_boundary=SimpleNamespace(
                prepare=identity, exit=lambda forward_batch: nullcontext(ffn_exit)
            ),
            self_attn=lambda positions, hidden_states, forward_batch: hidden_states,
            mlp=sparse_mlp if sparse else dense_mlp,
        )
        output = MiniMaxM3DecoderLayer.forward(
            layer,
            positions=torch.arange(rows),
            hidden_states=hidden,
            forward_batch=batch,
        )
        torch.testing.assert_close(output, hidden * batch.multiplier + 2)

    def test_sparse_mlp_receives_forward_batch(self):
        self._run_decoder_layer(sparse=True, rows=1)

    def test_dense_mlp_receives_forward_batch(self):
        self._run_decoder_layer(sparse=False, rows=1)

    def test_empty_batches_preserve_boundary_completion(self):
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                self._run_decoder_layer(sparse=sparse, rows=0)


class TestMiniMaxM3VlEagle3Capture(CustomTestCase):
    @staticmethod
    def _model(num_layers=60):
        layers = [SimpleNamespace() for _ in range(num_layers)]
        return SimpleNamespace(
            pp_group=SimpleNamespace(is_last_rank=True),
            capture_aux_hidden_states=False,
            config=SimpleNamespace(
                text_config=SimpleNamespace(num_hidden_layers=num_layers)
            ),
            model=SimpleNamespace(layers=layers, layers_to_capture=[]),
        )

    def test_default_capture_layers_apply_output_offset(self):
        model = self._model()

        MiniMaxM3SparseForConditionalGeneration.set_eagle3_layers_to_capture(model)

        self.assertEqual(model.model.layers_to_capture, [3, 31, 58])
        self.assertEqual(
            [
                i
                for i, layer in enumerate(model.model.layers)
                if getattr(layer, "_is_layer_to_capture", False)
            ],
            [3, 31, 58],
        )

    def test_explicit_capture_layers_apply_output_offset(self):
        model = self._model()

        MiniMaxM3SparseForConditionalGeneration.set_eagle3_layers_to_capture(
            model, [1, 29, 56]
        )

        self.assertEqual(model.model.layers_to_capture, [2, 30, 57])


class TestMiniMaxM3VlCPInputs(CustomTestCase):
    def test_prepares_full_multimodal_rows_and_keeps_mrope(self):
        model = SimpleNamespace(model=object(), is_mrope_enabled=True)
        ids = torch.arange(9)
        batch = SimpleNamespace(input_ids=ids, mrope_positions=ids.expand(3, -1))
        embeds = torch.arange(18).reshape(9, 2)
        proxy = object()
        module = "sglang.srt.models.minimax_m3_vl"
        prepare = MiniMaxM3SparseForConditionalGeneration.prepare_cp_inputs
        with patch(f"{module}.prepare_mm_inputs", return_value=embeds) as prepare_mm:
            result, positions, kwargs = prepare(model, batch, pp_proxy_tensors=proxy)
        prepare_mm.assert_called_once_with(
            ids, batch, model.model, kwargs, multimodal_model=model
        )
        self.assertIs(result, embeds)
        self.assertIs(positions, batch.mrope_positions)
        self.assertIs(kwargs["pp_proxy_tensors"], proxy)


class TestMiniMaxM3SparseCP(CustomTestCase):
    def test_local_query_geometry_and_single_global_kv_store(self):
        from sglang.srt.layers.attention import minimax_sparse_backend as sparse
        from sglang.srt.layers.attention.minimax_sparse_ops import minimax_sparse

        # 两条请求分别覆盖无前缀和跨页前缀；分片长度不等。
        lengths, prefixes = [261, 137], [0, 255]
        total = sum(lengths)
        positions = torch.cat([torch.arange(p, p + n) for p, n in zip(prefixes, lengths)])
        rows = torch.arange(total, dtype=torch.float32).view(-1, 1, 1)
        for size in (2, 4):
            for cp_rank in range(size):
                with self.subTest(size=size, rank=cp_rank):
                    strategy = zigzag.ZigzagCPStrategy(size)
                    parallel = SimpleNamespace(attn_cp_size=size, attn_cp_group=Mock())
                    with (
                        patch.object(cp_base, "_STRATEGY", strategy),
                        patch.object(cp_base.ContextParallelStrategy, "cp_rank", new_callable=PropertyMock) as rank,
                        patch.object(cp_padding, "get_parallel", return_value=parallel),
                        patch.object(zigzag, "get_parallel", return_value=parallel),
                    ):
                        batches = []
                        for r in range(size):
                            rank.return_value = r
                            meta = strategy.build_metadata(
                                total, [p + n for p, n in zip(prefixes, lengths)], lengths
                            )
                            cp_padding.pad_logical_token_to_physical(meta)
                            batches.append(SimpleNamespace(
                                input_ids=rows[:, 0, 0].long(),
                                attn_cp_metadata=meta,
                                out_cache_loc=torch.arange(total) + 128,
                                forward_mode=ForwardMode.EXTEND,
                                req_pool_indices=torch.tensor([7, 2]),
                                extend_seq_lens=torch.tensor(lengths),
                                extend_seq_lens_cpu=lengths,
                                seq_lens_cpu=torch.tensor([p + n for p, n in zip(prefixes, lengths)]),
                                minimax_m3_precached_sparse_layers=None,
                            ))
                        rank.return_value = cp_rank
                        batch = batches[cp_rank]
                        local = strategy.shard_hidden_states(rows, batch)
                        logical = batch.attn_cp_metadata.per_rank_logical_token[cp_rank]

                        def all_gather(output, payload):
                            self.assertEqual(payload.shape[1], 4)
                            packed = torch.cat([rows.flatten(1) + i for i in range(4)], dim=1)
                            rank_rows = []
                            for r, b in enumerate(batches):
                                n = b.attn_cp_metadata.per_rank_logical_token[r]
                                shard = strategy.shard_hidden_states(packed, b)[:n]
                                rank_rows.append(
                                    torch.nn.functional.pad(
                                        shard, (0, 0, 0, len(payload) - n)
                                    )
                                )
                            torch.testing.assert_close(payload, rank_rows[cp_rank])
                            output.copy_(torch.cat(rank_rows))

                        parallel.attn_cp_group.all_gather_into_tensor.side_effect = all_gather
                        backend = object.__new__(sparse.MiniMaxSparseAttnBackend)
                        backend._linear_verify = backend.is_npu = backend.is_hip = False
                        backend.kv_is_nvfp4 = backend.fp8_attn_gemm = False
                        backend.index_cache_enabled = backend.use_msa = False
                        backend._prefill_seqblock_meta = backend._loc_mapping = None
                        backend.disable_value_layer_ids = set()
                        backend.kv_pool = Mock()
                        backend.kv_pool.layer_router.read.return_value.kv.return_value = (None, None)
                        backend.kv_pool.get_index_kv_buffer.return_value = (None, None)
                        backend.req_to_token = object()
                        backend.page_size = backend.block_size_k = 128
                        backend.block_size_q = 16
                        backend._max_seqlen_q, backend._max_seqlen_k = 261, 392
                        backend.topk_blocks = backend.init_blocks = backend.local_blocks = 1
                        backend.score_type = "max"
                        layer = SimpleNamespace(layer_id=3, **{
                            f"{x}_scale_float": 1.0
                            for x in ("q", "k", "v", "idx_q", "idx_k", "idx_v")
                        })
                        with patch.object(minimax_sparse, "minimax_sparse_prefill") as kernel:
                            kernel.side_effect = lambda q, *args, **kw: (q, q)
                            _, out = backend.forward_extend(
                                local, local, local + 1, layer, batch,
                                idx_q=local, idx_k=local + 2, idx_v=local + 3,
                                out_quant="fp8",
                            )
                        backend.kv_pool.set_fused_kv_index_buffer.assert_called_once()
                        written = backend.kv_pool.set_fused_kv_index_buffer.call_args.args
                        self.assertIs(written[1], batch.out_cache_loc)
                        for i, value in enumerate(written[2:6]):
                            torch.testing.assert_close(value, rows + i)
                        args = kernel.call_args.args
                        self.assertEqual(args[9].tolist(), [7, 2, 7, 2])
                        self.assertEqual(args[0].shape[0], logical)
                        causal_pos = torch.cat([
                            torch.arange(start, end)
                            for start, end in zip(args[12].tolist(), args[11].tolist())
                        ])
                        torch.testing.assert_close(causal_pos, positions[local[:logical, 0, 0].long()])
                        self.assertEqual(kernel.call_args.kwargs["out_quant"], "" if logical < len(local) else "fp8")
                        torch.testing.assert_close(out[logical:], torch.zeros_like(out[logical:]))


if __name__ == "__main__":
    unittest.main()
