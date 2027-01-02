import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import MQALayer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_ENV_GATE = "sglang.srt.layers.attention.dsv4.unified_kv_gate"
_PREFILL = SimpleNamespace(
    forward_mode=SimpleNamespace(
        is_decode_or_idle=lambda: False,
        is_target_verify=lambda: False,
    )
)


def _layer(**attrs):
    layer = MQALayer.__new__(MQALayer)
    layer.__dict__.update(
        indexer=None,
        compressor=None,
        compress_ratio=4,
        _normalize_q_lora=lambda value: (value, value),
        **attrs,
    )
    return layer


@contextlib.contextmanager
def _cp_prefill(*, unified, gathered, kv_pool, **module_attrs):
    """Patch a CP prefill; yields the gather mock."""
    with contextlib.ExitStack() as stack:
        for name, value in module_attrs.items():
            stack.enter_context(mock.patch.object(deepseek_v4, name, value))
        stack.enter_context(
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=True)
        )
        stack.enter_context(
            mock.patch.object(deepseek_v4, "get_token_to_kv_pool", return_value=kv_pool)
        )
        stack.enter_context(
            mock.patch(f"{_ENV_GATE}.is_unified_kv_triton", return_value=unified)
        )
        stack.enter_context(
            mock.patch(f"{_ENV_GATE}.is_unified_kv_fp8", return_value=False)
        )
        stack.enter_context(
            mock.patch.object(torch.cuda, "current_stream", return_value=object())
        )
        yield stack.enter_context(
            mock.patch.object(
                deepseek_v4, "cp_materialize_global_token_order", return_value=gathered
            )
        )


class TestDeepseekV4CPKVStore(unittest.TestCase):
    def test_unified_fp8_pair_gathers_one_raw_byte_row(self):
        # Rows 0 and 2 are local; row 1 comes from the peer rank.
        global_nope = torch.arange(24, dtype=torch.uint8).view(3, 8)
        global_rope = torch.arange(6, dtype=torch.bfloat16).view(3, 2)
        local_nope, local_rope = global_nope[[0, 2]], global_rope[[0, 2]]
        gathered = torch.cat((global_nope, global_rope.view(torch.uint8)), dim=-1)
        forward_batch, stream = object(), object()

        with mock.patch.object(
            deepseek_v4, "cp_materialize_global_token_order", return_value=gathered
        ) as materialize:
            nope, rope = deepseek_v4._materialize_cp_unified_fp8_kv(
                local_nope.view(torch.float8_e4m3fn), local_rope, forward_batch, stream
            )

        packed, gathered_batch, gathered_stream = materialize.call_args.args
        self.assertTrue(
            torch.equal(
                packed, torch.cat((local_nope, local_rope.view(torch.uint8)), dim=-1)
            )
        )
        self.assertIs(gathered_batch, forward_batch)
        self.assertIs(gathered_stream, stream)
        self.assertEqual(nope.dtype, torch.float8_e4m3fn)
        self.assertTrue(nope.is_contiguous() and rope.is_contiguous())
        self.assertTrue(torch.equal(nope.view(torch.uint8), global_nope))
        self.assertTrue(torch.equal(rope, global_rope))

    def test_unified_cp_gathers_current_chunk_for_two_source_attention(self):
        q = torch.ones(2, 1, 2)
        local_kv = torch.arange(8, dtype=torch.float32).view(2, 4)
        global_kv = torch.arange(12, dtype=torch.float32).view(3, 4)
        layer = _layer(
            fuse_wqa_wkv=False,
            wq_a=mock.Mock(return_value=(torch.ones(2, 2), None)),
            _compute_kv_bf16=mock.Mock(return_value=local_kv),
        )

        with _cp_prefill(
            unified=True,
            gathered=global_kv,
            kv_pool=object(),
            _is_hip=True,
            _is_npu=False,
            # CPU CI never imports the ROCm helpers.
            _hip=SimpleNamespace(compute_q_b=lambda *_: (q, None, False)),
        ) as materialize:
            returned_q, returned_kv = layer._forward_prepare(
                torch.zeros(2, 4), torch.arange(2), _PREFILL, object()
            )

        self.assertIs(returned_q, q)
        self.assertIs(returned_kv, global_kv)
        self.assertIs(materialize.call_args.args[0], local_kv)
        self.assertIs(materialize.call_args.args[1], _PREFILL)

    def test_fused_cp_store_reuses_transformed_kv(self):
        qkv_a = torch.arange(24, dtype=torch.float32).view(4, 6)
        expected_kv = qkv_a[:, 2:].clone() + 100
        layer = _layer(
            fuse_wqa_wkv=True,
            q_lora_rank=2,
            use_fused_qk_norm_rope=True,
            layer_id=3,
            eps=1e-6,
            qk_rope_head_dim=2,
            cos_cache=torch.ones(1),
            sin_cache=torch.zeros(1),
            wqkv_a=mock.Mock(return_value=(qkv_a, None)),
            kv_norm=SimpleNamespace(weight=torch.ones(4)),
            wq_b=lambda value: (value, None),
            _compute_kv_bf16=mock.Mock(
                side_effect=AssertionError("fused KV must not be transformed twice")
            ),
        )
        kv_pool = SimpleNamespace(
            get_swa_raw_buffer=mock.Mock(return_value=object()),
            swa_page_size=256,
        )
        attn_backend = SimpleNamespace(
            get_swa_out_cache_loc=mock.Mock(return_value=torch.arange(4)),
            store_cache=mock.Mock(),
        )

        def fused_store(*, kv, q, **_):
            kv.add_(100)
            return q

        gathered_kv = object()
        with (
            _cp_prefill(
                unified=False,
                gathered=gathered_kv,
                kv_pool=kv_pool,
                _is_gfx95_supported=False,
            ) as materialize,
            mock.patch(
                "sglang.kernels.ops.attention.fused_qk_norm_rope_store.fused_qk_norm_rope_swa_store",
                side_effect=fused_store,
            ),
        ):
            _, returned_kv = layer._forward_prepare(
                torch.zeros(4, 6), torch.arange(4), _PREFILL, attn_backend
            )

        # The gather and store see the kv the fused kernel already transformed.
        torch.testing.assert_close(materialize.call_args.args[0], expected_kv)
        attn_backend.store_cache.assert_called_once_with(
            layer_id=3, swa_k=gathered_kv, forward_batch=_PREFILL
        )
        self.assertIs(returned_kv, gathered_kv)


class TestDeepseekV41CPLocalCompress(CustomTestCase):
    def setUp(self):
        from sglang.srt.runtime_context import reset_context

        reset_context()
        self.addCleanup(reset_context)

    def test_cp_local_compress_initializer_gates(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention import deepseek_v4_backend as dsv4
        from sglang.srt.runtime_context import get_context, override_platform

        def eval_gate(*, is_sail=True, is_draft=False, env_on=True, sm=89, det=False):
            with (
                get_context().override_server_args(
                    tp_size=1, enable_deterministic_inference=det
                ),
                override_platform(is_sail=is_sail, device_sm=sm),
                envs.SGLANG_OPT_DSV41_SAIL_CP_LOCAL_COMPRESS.override(env_on),
            ):
                return dsv4._should_enable_cp_local_compress(is_draft_runner=is_draft)

        self.assertTrue(eval_gate())
        self.assertFalse(eval_gate(is_sail=False))
        self.assertFalse(eval_gate(is_draft=True))
        self.assertFalse(eval_gate(env_on=False))
        self.assertFalse(eval_gate(sm=80))
        self.assertFalse(eval_gate(det=True))

    def test_cp_local_compress_uneven_multirequest_values_order_and_c2_parity(self):
        from sglang.srt.layers.attention import deepseek_v4_backend as dsv4
        from sglang.srt.layers.cp.interleave import (
            InterleaveCPStrategy,
            InterleaveContextParallelMetadata,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_parallel

        # Non-divisible two-request batch (7 + 10 = 17 global tokens) across 4 CP ranks
        # ([5, 4, 4, 4] logical rows/rank), padded to 6 physical slots/rank.
        extend_lens = [7, 10]
        total = sum(extend_lens)
        cp_size = 4
        physical = 6
        logical_per_rank = [total // cp_size + int(r < total % cp_size) for r in range(cp_size)]
        torch.manual_seed(2027)
        x_global = (
            torch.arange(total * 16, dtype=torch.float32).view(total, 16) * 0.01 + 0.5
        ).to(torch.bfloat16)
        w_c1 = torch.randn(8, 16, dtype=torch.bfloat16)
        w_c2 = torch.randn(12, 16, dtype=torch.float32)

        shards_by_rank = []
        for r in range(cp_size):
            part = x_global[r::cp_size]
            pad = torch.full(
                (physical - part.shape[0], 16), -999.0, dtype=torch.bfloat16
            )
            shards_by_rank.append(torch.cat((part, pad), dim=0))

        cp_meta = InterleaveContextParallelMetadata(
            total_seq_lens=total,
            per_rank_actual_token=[physical] * cp_size,
            per_rank_logical_token=logical_per_rank,
        )

        for ratio in (1, 2):
            proj_fn = (
                (lambda t: torch.nn.functional.linear(t, w_c1))
                if ratio == 1
                else (lambda t: torch.nn.functional.linear(t.float(), w_c2))
            )
            expected_projected = proj_fn(x_global)

            # Precompute each rank's padded local projection output to feed the real
            # InterleaveCPStrategy._gather_interleaved_tensor collective layout.
            rank_local_proj = []
            for r in range(cp_size):
                n_log = logical_per_rank[r]
                valid_local = shards_by_rank[r][:n_log]
                p_out = proj_fn(valid_local)
                p_pad = torch.zeros(
                    (physical - n_log, p_out.shape[1]), dtype=p_out.dtype
                )
                rank_local_proj.append(torch.cat((p_out, p_pad), dim=0))

            for rank in range(cp_size):
                seen_local_inputs = []
                captured = {}

                def record_proj(t):
                    seen_local_inputs.append(t.clone())
                    return proj_fn(t)

                def fake_fused(
                    _layer, _x, req, pos, *, extend_offsets=None, projected=None
                ):
                    captured["req"] = req.clone()
                    captured["pos"] = pos.clone()
                    captured["extend_offsets"] = extend_offsets
                    captured["projected"] = projected.clone()

                def fake_all_gather(dst, inp):
                    # Assemble all ranks' padded buffers exactly as all_gather_into_tensor does
                    pieces = list(rank_local_proj)
                    pieces[rank] = (
                        torch.cat(
                            (
                                inp,
                                torch.zeros(
                                    (physical - inp.shape[0], inp.shape[1]),
                                    dtype=inp.dtype,
                                ),
                            ),
                            dim=0,
                        )
                        if inp.shape[0] < physical
                        else inp
                    )
                    dst.copy_(torch.cat(pieces, dim=0)[: dst.shape[0]])

                strategy = SimpleNamespace(cp_rank=rank, cp_size=cp_size)
                strategy.gather_kv_cache = (
                    lambda tensor, fb, _s: InterleaveCPStrategy._gather_interleaved_tensor(
                        strategy,
                        tensor,
                        fb,
                    )
                )

                backend = SimpleNamespace(
                    cp_local_compress=True,
                    forward_metadata=SimpleNamespace(late_layer_tail=None),
                    _low_ratio_compress_fused=fake_fused,
                    _low_ratio_compress_torch=mock.Mock(
                        side_effect=AssertionError("fallback must not run")
                    ),
                )
                layer = SimpleNamespace(
                    compress_ratio=ratio,
                    compressor=SimpleNamespace(
                        use_fused_compress=True,
                        use_fused_gate=(ratio == 2),
                        wkv=record_proj if ratio == 1 else None,
                        project_fused=record_proj if ratio == 2 else None,
                    ),
                    indexer=None,
                )
                global_positions = torch.cat(
                    (
                        torch.arange(10, 17, dtype=torch.int64),
                        torch.arange(20, 30, dtype=torch.int64),
                    )
                )
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    extend_seq_lens_cpu=extend_lens,
                    extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
                    extend_start_loc=torch.tensor([0, 7], dtype=torch.int32),
                    req_pool_indices=torch.tensor([3, 8], dtype=torch.int32),
                    positions=global_positions,
                    tbo_parent_token_range=None,
                    attn_cp_metadata=cp_meta,
                )
                with (
                    get_parallel().override(
                        cp_strategy="interleave",
                        attn_cp_size=cp_size,
                        attn_cp_rank=rank,
                        attn_cp_group=None,
                    ),
                    mock.patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=False
                    ),
                    mock.patch.object(torch.cuda, "current_stream", return_value=None),
                    mock.patch(
                        "sglang.srt.layers.cp.interleave.attn_cp_all_gather_into_tensor",
                        side_effect=fake_all_gather,
                    ),
                    mock.patch(
                        "sglang.srt.layers.cp.interleave.use_symmetric_memory",
                        side_effect=lambda *_a, **_k: contextlib.nullcontext(),
                    ),
                    mock.patch(
                        "sglang.srt.layers.cp.interleave.is_allocation_symmetric",
                        return_value=False,
                    ),
                    mock.patch(
                        "sglang.srt.layers.cp.utils.get_cp_strategy",
                        return_value=strategy,
                    ),
                    mock.patch(
                        "sglang.srt.layers.cp.utils.is_cp_active",
                        return_value=True,
                    ),
                ):
                    dsv4.DeepseekV4AttnBackend._forward_low_ratio_sources_cp(
                        backend,
                        layer=layer,
                        x=shards_by_rank[rank],
                        q_lora=None,
                        positions=torch.arange(logical_per_rank[rank]),
                        forward_batch=batch,
                        run_compressor=True,
                        run_indexer=False,
                    )

                self.assertEqual(len(seen_local_inputs), 1)
                self.assertTrue(
                    torch.equal(seen_local_inputs[0], x_global[rank::cp_size])
                )
                expected_interleaved = torch.empty_like(expected_projected)
                for r_idx in range(cp_size):
                    expected_interleaved[r_idx::cp_size] = rank_local_proj[r_idx][
                        : logical_per_rank[r_idx]
                    ]
                torch.testing.assert_close(
                    captured["projected"], expected_interleaved, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    captured["projected"], expected_projected, rtol=1e-5, atol=1e-5
                )
                expected_req = torch.tensor([3] * 7 + [8] * 10, dtype=torch.int64)
                self.assertTrue(torch.equal(captured["req"], expected_req))
                self.assertTrue(torch.equal(captured["pos"], global_positions))
                if ratio == 1:
                    self.assertIsNone(captured["extend_offsets"])
                else:
                    start_loc, seq_lens = captured["extend_offsets"]
                    self.assertTrue(
                        torch.equal(
                            start_loc, torch.tensor([0, 7], dtype=torch.int32)
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            seq_lens, torch.tensor([7, 10], dtype=torch.int32)
                        )
                    )


    def test_cp_local_compress_rejection_guards_fall_back_to_torch(self):
        from sglang.srt.layers.attention import deepseek_v4_backend as dsv4
        from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_parallel

        rows, cp_size = 16, 4
        local_rows = rows // cp_size
        x_local = torch.randn(local_rows, 32, dtype=torch.bfloat16)
        x_gathered = torch.randn(rows, 32, dtype=torch.bfloat16)

        cases = (
            ("disabled_flag", dict(cp_local_compress=False)),
            ("no_fused_compress", dict(use_fused_compress=False)),
            ("c2_no_fused_gate", dict(ratio=2, use_fused_gate=False)),
            ("stream_capturing", dict(capturing=True)),
            ("breakable_graph", dict(breakable_graph=True)),
            ("piecewise_graph", dict(piecewise_graph=True)),
            (
                "late_tail",
                dict(
                    late_tail=SimpleNamespace(
                        local_lens_cpu=[local_rows],
                        req_global=torch.full((rows,), 2, dtype=torch.int64),
                        pos_global=torch.arange(rows, dtype=torch.int64),
                    )
                ),
            ),
            ("tbo_range", dict(tbo_range=(0, 8))),
            ("non_interleave", dict(cp_strategy="zigzag")),
            ("custom_gather_index", dict(gather_index=torch.arange(rows))),
            ("custom_local_index", dict(local_index=torch.arange(local_rows))),
            ("graph_num_tokens", dict(graph_num_tokens=rows)),
        )

        for name, kw in cases:
            with self.subTest(case=name):
                ratio = kw.get("ratio", 1)
                torch_calls = []
                backend = SimpleNamespace(
                    cp_local_compress=kw.get("cp_local_compress", True),
                    forward_metadata=SimpleNamespace(
                        late_layer_tail=kw.get("late_tail", None)
                    ),
                    _low_ratio_compress_fused=mock.Mock(
                        side_effect=AssertionError("fused path must not run")
                    ),
                    _low_ratio_compress_torch=lambda _l, xg, rg, pg: torch_calls.append(
                        (xg, rg, pg)
                    ),
                )
                layer = SimpleNamespace(
                    compress_ratio=ratio,
                    compressor=SimpleNamespace(
                        use_fused_compress=kw.get("use_fused_compress", True),
                        use_fused_gate=kw.get("use_fused_gate", True),
                        wkv=mock.Mock(
                            side_effect=AssertionError("local wkv must not run")
                        ),
                        project_fused=mock.Mock(
                            side_effect=AssertionError(
                                "local project_fused must not run"
                            )
                        ),
                    ),
                    indexer=None,
                )
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    extend_seq_lens_cpu=[rows],
                    extend_seq_lens=torch.tensor([rows], dtype=torch.int32),
                    extend_start_loc=torch.tensor([0], dtype=torch.int32),
                    req_pool_indices=torch.tensor([2], dtype=torch.int32),
                    positions=torch.arange(rows, dtype=torch.int64),
                    tbo_parent_token_range=kw.get("tbo_range", None),
                    attn_cp_metadata=InterleaveContextParallelMetadata(
                        total_seq_lens=rows,
                        per_rank_actual_token=[local_rows] * cp_size,
                        gather_index=kw.get("gather_index", None),
                        local_index=kw.get("local_index", None),
                        graph_num_tokens=kw.get("graph_num_tokens", None),
                    ),
                )
                with (
                    get_parallel().override(
                        cp_strategy=kw.get("cp_strategy", "interleave"),
                        attn_cp_size=cp_size,
                        attn_cp_rank=0,
                    ),
                    mock.patch.object(
                        torch.cuda,
                        "is_current_stream_capturing",
                        return_value=kw.get("capturing", False),
                    ),
                    mock.patch.object(
                        dsv4,
                        "is_in_breakable_cuda_graph",
                        return_value=kw.get("breakable_graph", False),
                    ),
                    mock.patch.object(
                        dsv4,
                        "is_in_tc_piecewise_cuda_graph",
                        return_value=kw.get("piecewise_graph", False),
                    ),
                    mock.patch.object(torch.cuda, "current_stream", return_value=None),
                    mock.patch.object(
                        dsv4,
                        "cp_materialize_global_token_order",
                        return_value=x_gathered,
                    ) as gather_mock,
                ):
                    dsv4.DeepseekV4AttnBackend._forward_low_ratio_sources_cp(
                        backend,
                        layer=layer,
                        x=x_local,
                        q_lora=None,
                        positions=torch.arange(local_rows),
                        forward_batch=batch,
                        run_compressor=True,
                        run_indexer=False,
                    )
                self.assertTrue(torch.equal(gather_mock.call_args.args[0], x_local))
                self.assertEqual(len(torch_calls), 1)
                self.assertTrue(torch.equal(torch_calls[0][0], x_gathered))

    def test_low_ratio_compress_fused_slices_live_locs_and_zeros_c2_latent(self):
        from sglang.srt.layers.attention import deepseek_v4_backend as dsv4

        num_tokens = 6
        padded_len = 12
        raw_loc = torch.arange(100, 100 + padded_len, dtype=torch.int64)
        c1_loc = torch.arange(200, 200 + padded_len, dtype=torch.int64)
        c2_loc = torch.tensor(
            [-1, 301, -1, 302, -1, 303, 0, 0, 0, 0, 0, 0], dtype=torch.int64
        )
        pos = torch.arange(num_tokens, dtype=torch.int64)
        req = torch.zeros(num_tokens, dtype=torch.int64)

        for ratio, extend_offsets in (
            (1, None),
            (2, (torch.tensor([0], dtype=torch.int32), torch.tensor([6], dtype=torch.int32))),
            (2, None),
        ):
            with self.subTest(ratio=ratio, is_extend=(extend_offsets is not None)):
                seen = {}
                pool = SimpleNamespace(
                    uniform_fp8=False,
                    get_extra_key_buffer=lambda _lid: torch.zeros(16, 8),
                    get_extra_key_page_size=lambda _lid: 64,
                    get_extra_key_layout=lambda _lid: "v4",
                    get_attention_compress_states=lambda _lid: SimpleNamespace(
                        kv_score_buffer=SimpleNamespace(kv_score=torch.zeros(4, 16)),
                        ring_size=2,
                    ),
                    low_ratio_index_k_is_split=lambda _lid: False,
                    get_index_k_with_scale_buffer=lambda _lid: torch.zeros(16, 8),
                )
                backend = SimpleNamespace(
                    forward_metadata=SimpleNamespace(
                        core_metadata=SimpleNamespace(
                            raw_out_loc=raw_loc,
                            c1_out_loc=c1_loc,
                            c2_out_loc=c2_loc,
                        )
                    ),
                    token_to_kv_pool=pool,
                )

                def fake_c1(*args, **_kw):
                    seen["comp_raw_loc"] = args[3]
                    return torch.ones((num_tokens, 8), dtype=torch.bfloat16)

                def fake_c2_decode(*args, out=None, **_kw):
                    seen["comp_raw_loc"] = args[5]
                    seen["c2_out_init"] = out.clone() if out is not None else None
                    # Write only odd positions; even rows must already be zeroed!
                    out[1::2] = 2.0
                    return out

                def fake_c2_prefill(*args, out=None, **_kw):
                    seen["comp_raw_loc"] = args[5]
                    seen["c2_out_init"] = out.clone() if out is not None else None
                    out[1::2] = 3.0
                    return out

                def fake_wk(latent):
                    seen["wk_input_has_nan"] = bool(torch.isnan(latent).any())
                    seen["wk_even_rows"] = latent[0::2].clone()
                    return latent

                def fake_index_store(*args, **_kw):
                    seen["index_out_loc"] = args[5]

                layer = SimpleNamespace(
                    layer_id=2,
                    compress_ratio=ratio,
                    freqs_cis=torch.ones((16, 4), dtype=torch.complex64),
                    compressor=SimpleNamespace(
                        norm=SimpleNamespace(
                            weight=SimpleNamespace(data=torch.ones(8)), eps=1e-6
                        ),
                    ),
                    indexer=SimpleNamespace(
                        owns_k=True,
                        forward_wk=fake_wk,
                        k_norm=SimpleNamespace(
                            weight=SimpleNamespace(data=torch.ones(8)), eps=1e-6
                        ),
                    ),
                )
                proj = (
                    torch.ones((num_tokens, 8), dtype=torch.bfloat16)
                    if ratio == 1
                    else torch.ones((num_tokens, 16), dtype=torch.float32)
                )
                with (
                    mock.patch(
                        "sglang.kernels.ops.attention.dsv4.low_ratio_compress.c1_decode_norm_rope_store",
                        fake_c1,
                    ),
                    mock.patch(
                        "sglang.kernels.ops.attention.dsv4.low_ratio_compress.c2_decode_norm_rope_store",
                        fake_c2_decode,
                    ),
                    mock.patch(
                        "sglang.kernels.ops.attention.dsv4.low_ratio_compress.c2_prefill_norm_rope_store",
                        fake_c2_prefill,
                    ),
                    mock.patch(
                        "sglang.kernels.ops.attention.dsv4.fp4_indexer_rope.index_k_norm_rope_pack_store",
                        fake_index_store,
                    ),
                ):
                    dsv4.DeepseekV4AttnBackend._low_ratio_compress_fused(
                        backend,
                        layer,
                        None,
                        req,
                        pos,
                        extend_offsets=extend_offsets,
                        projected=proj,
                    )

                self.assertTrue(
                    torch.equal(seen["comp_raw_loc"], raw_loc[:num_tokens])
                )
                expected_idx_loc = (
                    c1_loc[:num_tokens] if ratio == 1 else c2_loc[:num_tokens]
                )
                self.assertTrue(
                    torch.equal(seen["index_out_loc"], expected_idx_loc)
                )
                if ratio == 2:
                    self.assertIsNotNone(seen["c2_out_init"])
                    self.assertEqual(
                        float(seen["c2_out_init"].abs().max().item()), 0.0
                    )
                    self.assertFalse(seen["wk_input_has_nan"])
                    self.assertEqual(
                        float(seen["wk_even_rows"].abs().max().item()), 0.0
                    )


if __name__ == "__main__":
    unittest.main()
