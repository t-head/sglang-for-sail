"""Unit tests for the PPU DSpark attention fixes.

Covers the staged changes in:

- python/sglang/srt/models/deepseek_v4.py
  MqaAttentionBase now gates the wo_a fp8 scale fixup on the resolved
  ``fp8`` flag instead of the global ``_FP8_WO_A_GEMM`` env, so callers
  that force ``wo_a_fp8=False`` (e.g. DSparkAttention) can construct
  cleanly even when SGLANG_OPT_FP8_WO_A_GEMM=1.

- python/sglang/srt/models/deepseek_v4_dspark.py
  DSparkAttention.forward no longer pads q to _PAD_NUM_HEADS=64 on PPU:
  the DeepseekV4AttnBackend slices the full attn_sink per TP rank down
  to n_local_heads, so q must keep its local head count or the backend
  assert ``attn_sink.shape[0] == q.shape[1]`` fails during CUDA graph
  capture.

All tests run on CPU only.
"""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.model_executor.forward_context as forward_context
import sglang.srt.models.deepseek_v4 as dsv4
import sglang.srt.models.deepseek_v4_dspark as dspark
from sglang.srt.models.deepseek_v4 import MqaAttentionBase
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
from sglang.srt.runtime_context import get_context, get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _StubLinear:
    """Minimal stand-in for the parallel linear layers (CPU-safe)."""

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs

    def __call__(self, x):
        return x, None


class _ChannelwiseQuantStub:
    """Channelwise quant_config with the target name-selection contract."""

    def get_name(self):
        return "w8a8_int8"


def _fake_config():
    return SimpleNamespace(
        hidden_size=64,
        qk_rope_head_dim=8,
        head_dim=16,
        num_attention_heads=16,
        num_key_value_heads=1,
        q_head_norm=False,
        o_groups=4,
        q_lora_rank=16,
        o_lora_rank=8,
        rms_norm_eps=1e-6,
        compress_ratios=[0],
        max_position_embeddings=64,
        rope_theta=10000.0,
        rope_scaling=None,
    )


class TestMqaAttentionWoAFp8Gating(CustomTestCase):
    """The wo_a fp8 scale fixup must follow the resolved ``fp8`` flag."""

    def setUp(self):
        self._saved_server_args = get_context()._server_args
        get_context().set_server_args(ServerArgs(model_path="dummy"))
        patcher = ExitStack()
        self.addCleanup(patcher.close)
        patcher.enter_context(
            get_parallel().override(attn_tp_rank=0, attn_tp_size=1, tp_size=1)
        )
        patcher.enter_context(patch.object(dsv4, "_is_sail", True))
        for name in ("ReplicatedLinear", "ColumnParallelLinear", "RowParallelLinear"):
            patcher.enter_context(patch.object(dsv4, name, _StubLinear))

    def tearDown(self):
        if self._saved_server_args is None:
            reset_context()
        else:
            get_context().set_server_args(self._saved_server_args)

    def _make_base(self, quant_config, **kwargs):
        return MqaAttentionBase(
            _fake_config(),
            0,
            quant_config,
            "layers.0.self_attn",
            compress_ratio=0,
            fuse_wqa_wkv=False,
            wo_b_reduce_results=False,
            rope_original_seq_len=0,
            **kwargs,
        )

    def test_forced_wo_a_fp8_false_skips_fp8_fixup(self):
        # DSparkAttention forces wo_a_fp8=False; with the global
        # SGLANG_OPT_FP8_WO_A_GEMM=1 this used to enter the fp8 fixup and
        # crash on the missing weight_scale of the bf16 wo_a linear.
        with patch.object(dsv4, "_FP8_WO_A_GEMM", True):
            base = self._make_base(None, wo_a_fp8=False, wo_a_keeps_quant_config=False)
        self.assertFalse(hasattr(base.wo_a, "weight_scale"))
        self.assertFalse(hasattr(base.wo_a, "weight_scale_inv"))

    def test_fp8_wo_a_channelwise_requires_weight_scale(self):
        with patch.object(dsv4, "_FP8_WO_A_GEMM", True):
            with self.assertRaisesRegex(AssertionError, "weight_scale"):
                self._make_base(_ChannelwiseQuantStub())

    def test_fp8_wo_a_channelwise_with_weight_scale_builds(self):
        class _StubLinearWithScale(_StubLinear):
            weight_scale = None

        with (
            patch.object(dsv4, "_FP8_WO_A_GEMM", True),
            patch.object(dsv4, "ColumnParallelLinear", _StubLinearWithScale),
        ):
            self._make_base(_ChannelwiseQuantStub())


class _CapturingAttnBackend:
    """Records the q/attn_sink handed to the attention backend."""

    # Must equal head_dim so the wo_a einsum geometry matches the real model.
    v_head_dim = 16

    def __init__(self):
        self.q = None
        self.attn_sink = None

    def forward(self, **kwargs):
        self.q = kwargs["q"]
        self.attn_sink = kwargs["attn_sink"]
        return torch.zeros(
            self.q.shape[0], self.q.shape[1], self.v_head_dim, dtype=self.q.dtype
        )


def _make_fake_dspark_attn():
    n_local_heads, n_local_groups = 8, 2
    head_dim, o_lora_rank, rope_head_dim = 16, 4, 8
    wo_a_weight = torch.zeros(
        n_local_groups * o_lora_rank, n_local_heads * head_dim // n_local_groups
    )

    def _compute_q(x, positions, q_out=None, *, mega=False):
        if q_out is not None:
            return q_out
        return torch.zeros(x.shape[0], n_local_heads, head_dim)

    return SimpleNamespace(
        rope_head_dim=rope_head_dim,
        head_dim=head_dim,
        n_local_heads=n_local_heads,
        n_local_groups=n_local_groups,
        o_lora_rank=o_lora_rank,
        alt_streams=None,
        _multi_stream_bs_limit=64,
        _use_fast_kernel=False,
        freqs_cis=torch.complex(
            torch.ones(64, rope_head_dim // 2), torch.zeros(64, rope_head_dim // 2)
        ),
        attn=SimpleNamespace(),
        wo_a=SimpleNamespace(weight=wo_a_weight),
        wo_b=lambda x, **kwargs: (x, None),
        attn_sink=torch.zeros(64),
        attn_tp_size=8,
        q_head_norm=False,
        is_dsv41=False,
        kv_proj_only=lambda x: torch.zeros(x.shape[0], head_dim, dtype=x.dtype),
        _store_block_kv=lambda **kwargs: None,
        _compute_q=_compute_q,
        _mega_decode_active=lambda: False,
        _local_attn_sink=lambda: torch.zeros(max(n_local_heads, dspark._PAD_NUM_HEADS)),
    )


@contextmanager
def _dspark_runtime(is_sail: bool):
    """Patch the runtime hooks DSparkAttention.forward resolves globally."""
    backend = _CapturingAttnBackend()
    with ExitStack() as stack:
        stack.enter_context(patch.object(dspark, "_is_sail", is_sail))
        stack.enter_context(
            patch.object(
                dspark,
                "_resolve_dspark_pool",
                lambda: SimpleNamespace(
                    uniform_fp8=False,
                    get_swa_key_layout=lambda: SimpleNamespace(is_interleaved=False),
                ),
            )
        )
        stack.enter_context(patch.object(dspark, "get_is_capture_mode", lambda: False))
        stack.enter_context(
            patch.object(forward_context, "get_attn_backend", lambda: backend)
        )
        # These tests exercise Q/sink layout; rotary and GEMM device kernels
        # are boundaries and are validated separately on PPU.
        stack.enter_context(
            patch.object(dspark, "fused_rope_inplace", lambda *a, **kw: None)
        )
        stack.enter_context(
            patch.object(
                dspark,
                "_apply_wo_a_bf16_matmul",
                lambda o, w, **kw: torch.einsum("bgd,grd->bgr", o.float(), w.float()),
            )
        )
        yield backend


def _run_dspark_forward(is_sail: bool):
    fake = _make_fake_dspark_attn()
    bs = 2
    hidden_states = torch.zeros(bs, fake.head_dim)
    positions = torch.arange(bs)
    forward_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_idle=lambda: False,
            is_decode=lambda: False,
            is_target_verify=lambda: False,
        )
    )
    with _dspark_runtime(is_sail) as backend:
        out = DSparkAttention.forward(fake, positions, hidden_states, forward_batch)
    return backend, out


class TestDSparkAttentionQPadding(CustomTestCase):
    """q head padding must match the backend's attn_sink convention."""

    def test_q_padded_to_64_heads_off_ppu(self):
        backend, out = _run_dspark_forward(is_sail=False)
        self.assertEqual(
            backend.q.shape[1],
            dspark._PAD_NUM_HEADS,
            "off-PPU q must be padded to 64 heads to match the padded sink",
        )
        self.assertEqual(out.shape, (2, 8))

    def test_q_keeps_local_heads_on_ppu(self):
        backend, out = _run_dspark_forward(is_sail=True)
        self.assertEqual(
            backend.q.shape[1],
            8,
            "on PPU q must keep n_local_heads; the backend slices the full "
            "attn_sink per TP rank instead",
        )
        self.assertEqual(out.shape, (2, 8))

    def test_sink_head_count_matches_q_for_backend_assert(self):
        # The backend asserts attn_sink.shape[0] == q.shape[1]. Reproduce
        # both conventions that feed it:
        # - PPU: the full n_heads sink is sliced per TP rank by the backend.
        # - non-PPU: DSparkAttention._local_attn_sink pads the sink to 64.
        n_heads, tp_size, n_local_heads = 64, 8, 8
        full_sink = torch.arange(n_heads, dtype=torch.float32)

        q_heads_ppu = 8  # from test_q_keeps_local_heads_on_ppu
        for tp_rank in range(tp_size):
            sliced = full_sink[tp_rank * n_local_heads : (tp_rank + 1) * n_local_heads]
            self.assertEqual(sliced.shape[0], q_heads_ppu)

        fake = SimpleNamespace(
            attn_tp_size=tp_size,
            attn_tp_rank=3,
            n_local_heads=n_local_heads,
            attn_sink=full_sink,
            _attn_sink_local=None,  # non-PPU init leaves this as None
        )
        padded_sink = DSparkAttention._local_attn_sink(fake)
        self.assertEqual(padded_sink.shape[0], dspark._PAD_NUM_HEADS)
        self.assertTrue(torch.equal(padded_sink[:n_local_heads], full_sink[24:32]))


class TestDSparkMegaQueryLayout(CustomTestCase):
    """Permuted wq_b rows must only change layout on the Mega path."""

    @staticmethod
    def _make_attn(*, permuted: bool):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            pack_query,
        )

        heads, head_dim = 8, 512
        natural = (
            torch.arange(2 * heads * head_dim, dtype=torch.float32).reshape(
                2, heads, head_dim
            )
            * 0.001
        )
        permuted_rows = (
            natural.view(2, heads, 32, 16).transpose(1, 2).reshape(2, heads * head_dim)
        )
        packed = pack_query(natural, heads)
        return SimpleNamespace(
            n_local_heads=heads,
            head_dim=head_dim,
            rope_head_dim=64,
            q_head_norm=False,
            mega_wq_b_permuted=permuted,
            freqs_cis=torch.complex(torch.ones(64, 32), torch.zeros(64, 32)),
            wq_a=lambda x: (x, None),
            q_norm=lambda x: x,
            wq_b=lambda x: (permuted_rows, None),
            expected_natural=natural,
            expected_packed=packed.view(2, heads, head_dim),
        )

    def test_legacy_path_unpermutes_query_rows(self):
        attn = self._make_attn(permuted=True)
        positions = torch.zeros(2, dtype=torch.int32)
        with patch.object(dspark, "fused_rope_inplace", lambda *a, **kw: None):
            q = DSparkAttention._compute_q(
                attn, torch.empty(2, 8, dtype=torch.float32), positions, mega=False
            )
        torch.testing.assert_close(q, attn.expected_natural, rtol=0, atol=0)

    def test_mega_path_uses_permuted_rows_without_repack(self):
        attn = self._make_attn(permuted=True)
        positions = torch.zeros(2, dtype=torch.int32)
        q = DSparkAttention._compute_q(
            attn, torch.empty(2, 8, dtype=torch.float32), positions, mega=True
        )
        torch.testing.assert_close(q, attn.expected_packed, rtol=0, atol=0)

    def test_mega_path_packs_unpermuted_rows(self):
        attn = self._make_attn(permuted=False)
        attn.wq_b = lambda x: (attn.expected_natural.reshape(2, -1), None)
        positions = torch.zeros(2, dtype=torch.int32)
        q = DSparkAttention._compute_q(
            attn, torch.empty(2, 8, dtype=torch.float32), positions, mega=True
        )
        torch.testing.assert_close(q, attn.expected_packed, rtol=0, atol=0)

    def test_mega_path_passes_uninitialized_output_buffer(self):
        from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega_backend

        attn = self._make_attn(permuted=False)
        attn.wq_b = lambda x: (attn.expected_natural.reshape(2, -1), None)
        positions = torch.zeros(2, dtype=torch.int32)
        real_pack_query = mega_backend.pack_query
        seen = {}

        def spy_pack_query(q, padded_heads, out=None):
            seen["out"] = out
            return real_pack_query(q, padded_heads, out=out)

        with patch.object(mega_backend, "pack_query", spy_pack_query):
            q = DSparkAttention._compute_q(
                attn, torch.empty(2, 8, dtype=torch.float32), positions, mega=True
            )
        # The fast path supplies its own contiguous buffer so pack_query skips
        # the zero-fill launch; real heads == padded heads means full overwrite.
        self.assertIsNotNone(seen["out"])
        self.assertTrue(seen["out"].is_contiguous())
        self.assertEqual(tuple(seen["out"].shape), (2, attn.n_local_heads, 512))
        torch.testing.assert_close(q, attn.expected_packed, rtol=0, atol=0)

    def test_use_mega_gated_on_interleaved_swa_layout(self):
        class _StopAfterQ(Exception):
            pass

        for interleaved, expected in ((False, False), (True, True)):
            with self.subTest(interleaved=interleaved):
                fake = _make_fake_dspark_attn()
                fake._mega_decode_active = lambda: True
                recorded = {}

                def spy_compute_q(x, positions, q_out=None, *, mega=False):
                    recorded["mega"] = mega
                    raise _StopAfterQ()

                fake._compute_q = spy_compute_q
                backend = _CapturingAttnBackend()
                backend.mega_attn = True
                pool = SimpleNamespace(
                    uniform_fp8=False,
                    get_swa_key_layout=lambda: SimpleNamespace(
                        is_interleaved=interleaved
                    ),
                )
                forward_batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(
                        is_idle=lambda: False,
                        is_decode=lambda: True,
                        is_target_verify=lambda: False,
                    )
                )
                positions = torch.arange(2)
                hidden_states = torch.zeros(2, fake.head_dim)
                with ExitStack() as stack:
                    stack.enter_context(patch.object(dspark, "_is_sail", True))
                    stack.enter_context(
                        patch.object(dspark, "_resolve_dspark_pool", lambda: pool)
                    )
                    stack.enter_context(
                        patch.object(dspark, "get_is_capture_mode", lambda: False)
                    )
                    stack.enter_context(
                        patch.object(
                            forward_context, "get_attn_backend", lambda: backend
                        )
                    )
                    with self.assertRaises(_StopAfterQ):
                        DSparkAttention.forward(
                            fake, positions, hidden_states, forward_batch
                        )
                # The default 584-byte V4 cache (non-interleaved) must take legacy
                # attention; only the interleaved V4.1 SWA layout enables Mega.
                self.assertEqual(recorded["mega"], expected)

    def test_mega_setup_records_layout_and_locks_online_updates(self):
        heads, groups, rank, head_dim = 64, 8, 4, 512
        width = heads * head_dim // groups
        attn = SimpleNamespace(
            mega_decode_enabled=True,
            _mega_setup_done=False,
            mega_cos_sin_cache=object(),
            mega_wo_a=None,
            mega_wq_b_permuted=False,
            mega_wq_b_layout=torch.zeros(1, dtype=torch.int32),
            n_local_groups=groups,
            o_lora_rank=rank,
            n_local_heads=heads,
            head_dim=head_dim,
            wo_a=SimpleNamespace(
                weight=torch.nn.Parameter(
                    torch.randn(groups * rank, width, dtype=torch.bfloat16),
                    requires_grad=False,
                )
            ),
            wq_b=SimpleNamespace(),
        )
        attn._wq_b_is_ppu_per_channel_fp8 = lambda: False
        attn._set_mega_derived_weight_error = lambda: (
            DSparkAttention._set_mega_derived_weight_error(attn)
        )
        DSparkAttention.setup_mega_attention(attn)
        self.assertIsNotNone(attn.mega_wo_a)
        self.assertTrue(attn.mega_wo_a.is_contiguous())
        self.assertEqual(int(attn.mega_wq_b_layout.item()), 0)
        self.assertIn(
            "SGLANG_SAIL_DSPARK_MEGA_ATTN",
            attn._derived_weight_cache_error,
        )

    def test_restore_layout_marker_syncs_permutation_state(self):
        attn = SimpleNamespace(
            mega_decode_enabled=True,
            mega_wo_a=torch.ones(1),
            mega_wq_b_permuted=False,
            mega_wq_b_layout=torch.ones(1, dtype=torch.int32),
            _mega_setup_done=False,
        )
        attn._set_mega_derived_weight_error = lambda: (
            DSparkAttention._set_mega_derived_weight_error(attn)
        )
        DSparkAttention.restore_mega_attention_state(attn)
        self.assertTrue(attn.mega_wq_b_permuted)
        self.assertTrue(attn._mega_setup_done)
        self.assertIn("SGLANG_SAIL_DSPARK_MEGA_ATTN", attn._derived_weight_cache_error)

    def test_bf16_decode_probe_rejects_sm80_only_wheel(self):
        from sglang.srt.hardware_backend.sail.attention import flash_mla as sail_mla

        cpu = torch.device("cpu")

        def sm80_only_decode(**kwargs):
            # pre-#108 native guard: BF16 decode is SM80-only and rejects on SM89,
            # even though the wheel's source already carries the BF16 branch.
            if kwargs["num_per_channels"] == 0:
                raise RuntimeError("Fused INT8 and BF16 output require SM80")
            return torch.empty(1, 8, 4096), None, None

        def bf16_decode(**kwargs):
            return (
                torch.empty(1, 8, 4096, dtype=torch.bfloat16),
                None if kwargs["num_per_channels"] == 0 else torch.empty(1),
                None,
            )

        def fp8_only_decode(**kwargs):
            raise RuntimeError(
                "num_per_channels must be 32 (per-32 UE8M0) or 4096 (per-token FP32)"
            )

        # An SM80-only wheel must probe False on SM89 so the draft falls back to
        # legacy attention instead of failing mid-decode.
        self.assertFalse(sail_mla._mega_bf16_decode_probe(sm80_only_decode, cpu))
        self.assertTrue(sail_mla._mega_bf16_decode_probe(bf16_decode, cpu))
        self.assertFalse(sail_mla._mega_bf16_decode_probe(fp8_only_decode, cpu))

        # The cached entry point falls back when no CUDA device is available.
        sail_mla.flash_mla_mega_supports_bf16_output.cache_clear()
        with (
            patch.object(
                sail_mla, "_load_mega", return_value=SimpleNamespace(decode=bf16_decode)
            ),
            patch.object(sail_mla.torch.cuda, "is_available", return_value=False),
        ):
            self.assertFalse(sail_mla.flash_mla_mega_supports_bf16_output())
        sail_mla.flash_mla_mega_supports_bf16_output.cache_clear()

        # With a device present the entry point delegates to the device probe.
        with (
            patch.object(
                sail_mla, "_load_mega", return_value=SimpleNamespace(decode=bf16_decode)
            ),
            patch.object(sail_mla.torch.cuda, "is_available", return_value=True),
            patch.object(sail_mla.torch.cuda, "current_device", return_value=0),
            patch.object(
                sail_mla, "_mega_bf16_decode_probe", return_value=True
            ) as probe,
        ):
            self.assertTrue(sail_mla.flash_mla_mega_supports_bf16_output())
            probe.assert_called_once()
        sail_mla.flash_mla_mega_supports_bf16_output.cache_clear()


if __name__ == "__main__":
    unittest.main()
