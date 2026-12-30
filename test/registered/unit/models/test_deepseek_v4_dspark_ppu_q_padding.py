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

import ast
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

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

    def _compute_q(x, positions, q_out=None, *, mega=False, mega_fp8=False):
        assert not mega_fp8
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
        draft_mega_wv=None,
        draft_wv_fp8=None,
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
                lambda: SimpleNamespace(uniform_fp8=False),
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


class TestDraftWvOMegaDispatch(CustomTestCase):
    def test_draft_mega_bf16_and_native_fp8_are_independent(self):
        from sglang.srt.layers import ppu_dspark_wv_o

        rows = 48
        hidden = torch.zeros((rows, 5120), dtype=torch.bfloat16)
        q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
        context = torch.zeros((rows, 8, 4096), dtype=torch.bfloat16)
        direct_out = torch.zeros((rows, 5120), dtype=torch.bfloat16)
        positions = torch.arange(rows)
        batch = SimpleNamespace(
            batch_size=16,
            forward_mode=SimpleNamespace(
                is_idle=lambda: False,
                is_decode=lambda: False,
                is_target_verify=lambda: True,
            ),
        )
        for uniform, native_hit in ((False, False), (True, True), (True, False)):
            with self.subTest(uniform=uniform, native_hit=native_hit):
                attn = _make_fake_dspark_attn()
                attn.n_local_heads = 64
                attn.n_local_groups = 8
                attn.head_dim = 512
                attn.o_lora_rank = 1
                attn.attn_tp_size = 1
                attn.draft_mega_wv = object()
                attn.draft_mega_q_b = object()
                attn.draft_wv_fp8 = object()
                attn._draft_mega_rows = (rows,)
                attn.draft_mega_rope = object()
                attn._compute_q = Mock(return_value=q)
                attn._mega_decode_active = lambda: True
                attn.mega_wo_a = torch.ones((8, 1, 4096))
                attn.mega_cos_sin_cache = object()
                attn.wo_a.weight = torch.ones((8, 4096))
                # The native FlashMLA fallback returns an unpacked context.
                backend = SimpleNamespace(
                    mega_attn=True,
                    forward=Mock(return_value=context if not uniform else q),
                )
                pool = SimpleNamespace(
                    uniform_fp8=uniform,
                    get_swa_key_layout=lambda: SimpleNamespace(
                        is_interleaved=not uniform
                    ),
                )
                with (
                    _dspark_runtime(is_sail=True),
                    patch.object(dspark, "_resolve_dspark_pool", return_value=pool),
                    patch.object(
                        forward_context, "get_attn_backend", return_value=backend
                    ),
                    patch.object(
                        ppu_dspark_wv_o,
                        "try_draft_mega_wv_o",
                        return_value=direct_out if native_hit else None,
                    ) as native,
                    patch.object(
                        ppu_dspark_wv_o, "try_draft_wv_o", return_value=None
                    ) as split,
                    patch.object(dspark, "fused_q_norm_rope") as repack,
                ):
                    out = DSparkAttention.forward(attn, positions, hidden, batch)
                args = attn._compute_q.call_args.kwargs
                self.assertEqual(args["mega"], not uniform)
                self.assertEqual(args["mega_fp8"], uniform)
                if uniform:
                    native.assert_called_once()
                    if native_hit:
                        self.assertIs(out, direct_out)
                        backend.forward.assert_not_called()
                        split.assert_not_called()
                        repack.assert_not_called()
                    else:
                        repack.assert_called_once()
                        self.assertIs(
                            backend.forward.call_args.kwargs["q"], args["q_out"]
                        )
                        split.assert_called_once()
                else:
                    backend.forward.assert_called_once()
                    self.assertTrue(
                        backend.forward.call_args.kwargs["mega_bf16_output"]
                    )
                    native.assert_not_called()
                    split.assert_not_called()
                    repack.assert_not_called()


_MEGA_HEADS, _MEGA_GROUPS, _MEGA_HEAD_DIM = 8, 1, 512
_MEGA_Q_LORA_RANK, _MEGA_O_LORA_RANK = 8, 2
_MEGA_DERIVED_ATTRS = ("mega_wo_a", "mega_wq_b", "mega_cos_sin_cache")
_MEGA_ROWS = _MEGA_HEADS * _MEGA_HEAD_DIM
_MEGA_WIDTH = _MEGA_ROWS // _MEGA_GROUPS


def _fp8_gemm_ref(x, weight, scale):
    """CPU stand-in for ``apply_fp8_linear``: weight (in, out), scale (out, 1)."""
    return x.float() @ (weight.float() * scale.float().reshape(1, -1))


class _FakePerChannelWqB:
    """wq_b carrying per-output-channel FP8 weights, in either loader shape."""

    def __init__(self, weight, scale):
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        self.input_scale = None
        self.quant_method = object.__new__(W8A8Fp8LinearMethod)
        self.quant_method.cutlass_fp8_supported = False
        self.bias = None
        self.skip_bias_add = False

    def canonical_weight(self):
        w = self.weight.data
        return w if w.shape[0] == _MEGA_ROWS else w.t()

    def __call__(self, x):
        return _fp8_gemm_ref(
            x, self.canonical_weight().t(), self.weight_scale.data
        ), None


class _MegaAttnDescriptors:
    """Borrow the real setup and its private-storage descriptors."""

    _wq_b_is_ppu_per_channel_fp8 = DSparkAttention._wq_b_is_ppu_per_channel_fp8
    setup_mega_attention = DSparkAttention.setup_mega_attention
    _clear_mega_derived = DSparkAttention._clear_mega_derived
    mega_wo_a = DSparkAttention.mega_wo_a
    mega_cos_sin_cache = DSparkAttention.mega_cos_sin_cache


class _MegaAttnStub(_MegaAttnDescriptors):
    """Carries only what setup_mega_attention and _compute_q read."""


class _MegaAttnModule(torch.nn.Module, _MegaAttnDescriptors):
    """The same fixture as a module, so the presharded loader can walk it."""


def _make_mega_attn(
    *, transposed: bool, per_channel_fp8: bool = True, cls=_MegaAttnStub
):
    gen = torch.Generator().manual_seed(7)
    w = (torch.randn(_MEGA_ROWS, _MEGA_Q_LORA_RANK, generator=gen) / 8).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(_MEGA_ROWS, 1, generator=gen) + 0.5
    wo_a = torch.randn(_MEGA_GROUPS * _MEGA_O_LORA_RANK, _MEGA_WIDTH, generator=gen).to(
        torch.bfloat16
    )
    # process_weights_after_loading stores Parameter(weight.t()): (in, out)
    # with the input dimension contiguous.
    wq_b = _FakePerChannelWqB(w.t() if transposed else w, scale)
    if not per_channel_fp8:
        wq_b.input_scale = torch.ones(1)
    attn = cls()
    attn.mega_decode_enabled = True
    attn.mega_wo_a = None
    attn.mega_wq_b = None
    attn.n_local_heads = _MEGA_HEADS
    attn.n_local_groups = _MEGA_GROUPS
    attn.head_dim = _MEGA_HEAD_DIM
    attn.q_lora_rank = _MEGA_Q_LORA_RANK
    attn.o_lora_rank = _MEGA_O_LORA_RANK
    attn.rope_head_dim = 64
    attn.q_head_norm = False
    attn.freqs_cis = None
    attn.wo_a = SimpleNamespace(weight=wo_a)
    attn.wq_b = wq_b
    attn.wq_a = lambda x: (x, None)
    attn.q_norm = lambda x: x
    attn.rope_kwargs = dict(
        dim=64,
        seqlen=128,
        original_seq_len=0,
        base=10000.0,
        factor=1.0,
        beta_fast=32,
        beta_slow=1,
    )
    attn.mega_cos_sin_cache = None
    return attn


@contextmanager
def _mega_setup_runtime(*, interleaved=True, bf16_output=True):
    import sglang.srt.hardware_backend.sail.attention.flash_mla as flash_mla
    import sglang.srt.layers.quantization.fp8_utils as fp8_utils
    import sglang.srt.mem_cache.deepseek_v4_memory_pool as memory_pool

    with ExitStack() as stack:
        stack.enter_context(patch.object(dspark, "_is_sail", True))
        stack.enter_context(
            patch.object(
                memory_pool, "dsv4_swa_layout_interleaved", lambda: interleaved
            )
        )
        stack.enter_context(
            patch.object(
                flash_mla,
                "flash_mla_mega_supports_bf16_output",
                lambda: bf16_output,
            )
        )
        stack.enter_context(
            patch.object(
                fp8_utils,
                "apply_fp8_linear",
                lambda x, w, s, **kw: _fp8_gemm_ref(x, w, s),
            )
        )
        stack.enter_context(
            patch.object(dspark, "fused_rope_inplace", lambda *a, **kw: None)
        )
        yield


def _ppu_method(name):
    """Extract a PPU fixture method so its wiring is checkable on CPU."""
    from sglang.srt.environ import envs

    path = (
        Path(__file__).resolve().parents[2]
        / "kernels/ops/attention/dsv4/test_mega_attention_ppu.py"
    )
    tree = ast.parse(path.read_text(), filename=str(path))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TestDSparkAttentionMegaPpu"
    )
    func = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    namespace = {
        "SimpleNamespace": SimpleNamespace,
        "MethodType": MethodType,
        "envs": envs,
    }
    module = ast.Module(body=[func], type_ignores=[])
    exec(
        compile(ast.fix_missing_locations(module), str(path), "exec"),
        namespace,
    )
    return namespace[name]


class TestDSparkMegaDerivedWeightCache(CustomTestCase):
    """The Mega layouts are derived copies; the parameters stay canonical."""

    def _setup(self, attn):
        with _mega_setup_runtime():
            DSparkAttention.setup_mega_attention(attn)

    def _assert_derived(self, attn):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_output_columns,
            interleave_query_rows,
        )

        weight, scale = attn.mega_wq_b
        self.assertEqual(tuple(weight.shape), (_MEGA_Q_LORA_RANK, _MEGA_ROWS))
        # The layout W8A8Fp8LinearMethod.apply hands to apply_fp8_linear.
        self.assertEqual(weight.stride(), (1, _MEGA_Q_LORA_RANK))
        self.assertTrue(
            torch.equal(
                weight.t().contiguous().view(torch.uint8),
                interleave_query_rows(
                    attn.wq_b.canonical_weight().contiguous(), _MEGA_HEADS
                )
                .contiguous()
                .view(torch.uint8),
            )
        )
        self.assertTrue(
            torch.equal(
                scale,
                interleave_query_rows(attn.wq_b.weight_scale.data, _MEGA_HEADS),
            )
        )
        self.assertTrue(
            torch.equal(
                attn.mega_wo_a,
                interleave_output_columns(
                    attn.wo_a.weight.view(_MEGA_GROUPS, _MEGA_O_LORA_RANK, _MEGA_WIDTH)
                ),
            )
        )

    def test_setup_keeps_parameters_canonical_for_both_weight_shapes(self):
        for transposed in (False, True):
            with self.subTest(transposed=transposed):
                attn = _make_mega_attn(transposed=transposed)
                weight = attn.wq_b.weight.data.clone()
                scale = attn.wq_b.weight_scale.data.clone()
                wo_a = attn.wo_a.weight.clone()
                self._setup(attn)
                self.assertTrue(attn.mega_decode_enabled)
                self.assertTrue(
                    torch.equal(
                        attn.wq_b.weight.data.view(torch.uint8),
                        weight.view(torch.uint8),
                    ),
                    "setup must not permute the parameter in place",
                )
                self.assertTrue(torch.equal(attn.wq_b.weight_scale.data, scale))
                self.assertTrue(torch.equal(attn.wo_a.weight, wo_a))
                self._assert_derived(attn)

    def test_second_setup_updates_in_place_and_keeps_addresses(self):
        for transposed in (False, True):
            with self.subTest(transposed=transposed):
                attn = _make_mega_attn(transposed=transposed)
                self._setup(attn)
                addresses = (
                    attn.mega_wo_a.data_ptr(),
                    attn.mega_wq_b[0].data_ptr(),
                    attn.mega_wq_b[1].data_ptr(),
                )
                # A weight reload writes new canonical rows, then re-runs setup.
                attn.wq_b.weight.data.copy_(
                    attn.wq_b.weight.data.float().mul(0.5).to(torch.float8_e4m3fn)
                )
                attn.wq_b.weight_scale.data.mul_(1.5)
                attn.wo_a.weight.data.mul_(0.25)
                self._setup(attn)
                self.assertEqual(
                    addresses,
                    (
                        attn.mega_wo_a.data_ptr(),
                        attn.mega_wq_b[0].data_ptr(),
                        attn.mega_wq_b[1].data_ptr(),
                    ),
                    "a reload must keep the addresses captured CUDA graphs read",
                )
                self._assert_derived(attn)

    def test_mega_query_equals_pack_query_of_canonical_projection(self):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import pack_query

        for transposed in (False, True):
            with self.subTest(transposed=transposed):
                attn = _make_mega_attn(transposed=transposed)
                self._setup(attn)
                x = torch.randn(3, _MEGA_Q_LORA_RANK)
                with _mega_setup_runtime():
                    mega_q = DSparkAttention._compute_q(
                        attn, x, torch.arange(3), mega=True
                    )
                canonical, _ = attn.wq_b(x)
                expected = pack_query(
                    canonical.view(-1, _MEGA_HEADS, _MEGA_HEAD_DIM), _MEGA_HEADS
                )
                self.assertEqual(tuple(mega_q.shape), tuple(expected.shape))
                self.assertTrue(torch.equal(mega_q, expected))

    def test_non_mega_query_reads_canonical_rows_without_unpermutation(self):
        for transposed in (False, True):
            with self.subTest(transposed=transposed):
                attn = _make_mega_attn(transposed=transposed)
                self._setup(attn)
                x = torch.randn(3, _MEGA_Q_LORA_RANK)
                with _mega_setup_runtime():
                    q = DSparkAttention._compute_q(attn, x, torch.arange(3))
                canonical, _ = attn.wq_b(x)
                self.assertTrue(
                    torch.equal(q, canonical.view(-1, _MEGA_HEADS, _MEGA_HEAD_DIM))
                )

    def test_mega_query_packs_when_wq_b_is_not_per_channel_fp8(self):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import pack_query

        attn = _make_mega_attn(transposed=False, per_channel_fp8=False)
        self._setup(attn)
        self.assertIsNone(attn.mega_wq_b)
        self.assertIsNotNone(attn.mega_wo_a)
        x = torch.randn(3, _MEGA_Q_LORA_RANK)
        with _mega_setup_runtime():
            mega_q = DSparkAttention._compute_q(attn, x, torch.arange(3), mega=True)
        canonical, _ = attn.wq_b(x)
        self.assertTrue(
            torch.equal(
                mega_q,
                pack_query(
                    canonical.view(-1, _MEGA_HEADS, _MEGA_HEAD_DIM), _MEGA_HEADS
                ),
            )
        )

    def test_setup_rebuilds_a_stale_cos_sin_cache(self):
        from sglang.kernels.ops.attention.dsv4.rope import precompute_cos_sin_table

        attn = _make_mega_attn(transposed=True)
        self._setup(attn)
        expected = precompute_cos_sin_table(**attn.rope_kwargs)
        self.assertTrue(torch.equal(attn.mega_cos_sin_cache, expected))
        # A presharded restore can overwrite the attribute with a table saved
        # under a shorter context; the shard key covers neither length nor RoPE.
        attn.mega_cos_sin_cache = expected[:4].clone()
        stage = SimpleNamespace(
            self_attn=attn, refresh_mhc_norm_weight_cache=lambda: None
        )
        holder = SimpleNamespace(stages=[stage])
        holder.post_load_weights = MethodType(
            dspark.DeepseekV4ForCausalLMDSpark.post_load_weights, holder
        )
        with _mega_setup_runtime():
            dspark.DeepseekV4ForCausalLMDSpark.post_presharded_load(holder)
        self.assertEqual(attn.mega_cos_sin_cache.shape, expected.shape)
        self.assertTrue(torch.equal(attn.mega_cos_sin_cache, expected))

    def test_setup_rebuilds_the_cos_sin_cache_on_the_weight_device(self):
        from sglang.kernels.ops.attention.dsv4 import rope as rope_mod

        attn = _make_mega_attn(transposed=True)
        self._setup(attn)
        weight_device = attn.wo_a.weight.device
        seen = []
        real = rope_mod.precompute_cos_sin_table

        def record(**kwargs):
            seen.append(torch.empty(()).device)
            return real(**kwargs)

        stage = SimpleNamespace(
            self_attn=attn, refresh_mhc_norm_weight_cache=lambda: None
        )
        holder = SimpleNamespace(stages=[stage])
        holder.post_load_weights = MethodType(
            dspark.DeepseekV4ForCausalLMDSpark.post_load_weights, holder
        )
        # The loader reaches this hook with no device context of its own, so an
        # ambient device that differs from the weight's proves the rebuild states
        # its own; the fused kernel rejects a table that is not on the device.
        with (
            _mega_setup_runtime(),
            patch.object(rope_mod, "precompute_cos_sin_table", record),
            torch.device("meta"),
        ):
            dspark.DeepseekV4ForCausalLMDSpark.post_presharded_load(holder)
        self.assertEqual(seen, [weight_device])
        self.assertEqual(attn.mega_cos_sin_cache.device, weight_device)

    def test_construction_defers_the_probe_and_the_rope_table_to_setup(self):
        import inspect
        import textwrap

        def called(method):
            tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
            return {
                (
                    node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else getattr(node.func, "id", "")
                )
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
            }

        # A presharded signature build constructs the model under
        # torch.device("meta"), so __init__ must stay config-only: a decode probe
        # or a RoPE allocation there would touch the real device.
        init_calls = called(DSparkAttention.__init__)
        setup_calls = called(DSparkAttention.setup_mega_attention)
        for name in ("flash_mla_mega_supports_bf16_output", "precompute_cos_sin_table"):
            with self.subTest(name=name):
                self.assertNotIn(name, init_calls)
                self.assertIn(name, setup_calls)

    def test_non_interleaved_layout_disables_mega_without_a_rope_table(self):
        from sglang.kernels.ops.attention.dsv4 import rope as rope_mod

        attn = _make_mega_attn(transposed=True)
        built = []
        with (
            _mega_setup_runtime(interleaved=False),
            patch.object(
                rope_mod,
                "precompute_cos_sin_table",
                lambda **kw: built.append(kw),
            ),
        ):
            attn.setup_mega_attention()
        self.assertEqual(built, [], "a disabled fused path must not fill the cache")
        self.assertFalse(attn.mega_decode_enabled)
        self._assert_cleared(attn)

    def test_failed_bf16_probe_disables_mega_and_clears_derived(self):
        from sglang.kernels.ops.attention.dsv4 import rope as rope_mod

        attn = _make_mega_attn(transposed=True)
        self._setup(attn)
        self.assertTrue(attn.mega_decode_enabled)
        built = []
        with (
            _mega_setup_runtime(bf16_output=False),
            patch.object(
                rope_mod,
                "precompute_cos_sin_table",
                lambda **kw: built.append(kw),
            ),
        ):
            attn.setup_mega_attention()
        self.assertEqual(built, [])
        self.assertFalse(attn.mega_decode_enabled)
        self._assert_cleared(attn)

    def _assert_cleared(self, attn):
        for name in _MEGA_DERIVED_ATTRS:
            self.assertIsNone(getattr(attn, name), name)

    def test_presharded_hook_fixture_binds_the_real_post_load_method(self):
        # The PPU fixture drives the model hooks over a bare namespace; without
        # a bound post_load_weights the delegation raises AttributeError. Run the
        # real fixture helper, extracted so this check needs no GPU.
        calls = []
        attn = SimpleNamespace(setup_mega_attention=lambda: calls.append("setup"))
        _ppu_method("_load_hook")(
            None, attn, dspark.DeepseekV4ForCausalLMDSpark.post_presharded_load
        )
        self.assertEqual(calls, ["setup"])


class TestDSparkDirectWeightUpdateGuard(CustomTestCase):
    """load_format='direct' skips post_load_weights, so it must be rejected."""

    class _Model(torch.nn.Module):
        _direct_weight_update_error = (
            dspark.DeepseekV4ForCausalLMDSpark._direct_weight_update_error
        )

        def __init__(self, config):
            super().__init__()
            self.config = config

    def _config(self, **overrides):
        base = dict(
            model_type="deepseek_v41",
            q_head_norm=False,
            num_attention_heads=64,
            o_groups=8,
            head_dim=512,
            qk_rope_head_dim=64,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def _error(
        self,
        config,
        *,
        is_sail=True,
        backend="flashmla_mega",
        gate=True,
        interleaved=True,
    ):
        import sglang.srt.mem_cache.deepseek_v4_memory_pool as memory_pool
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _direct_weight_update_error,
        )
        from sglang.srt.runtime_context import get_exec

        model = self._Model(config)
        with ExitStack() as stack:
            stack.enter_context(patch.object(dspark, "_is_sail", is_sail))
            stack.enter_context(get_exec().kernel.override(dsv4_attn_backend=backend))
            stack.enter_context(envs.SGLANG_SAIL_DSPARK_MEGA_ATTN.override(gate))
            stack.enter_context(
                patch.object(
                    memory_pool, "dsv4_swa_layout_interleaved", lambda: interleaved
                )
            )
            return _direct_weight_update_error(model)

    def setUp(self):
        self._saved_server_args = get_context()._server_args
        get_context().set_server_args(ServerArgs(model_path="dummy"))
        stack = ExitStack()
        self.addCleanup(stack.close)
        # Scoped overrides, not override(): the predicate reads widths only, and
        # override() would validate them against process groups built by other
        # tests in the same session.
        stack.enter_context(
            patch.dict(
                get_parallel()._overrides,
                {
                    "tp_rank": 0,
                    "tp_size": 1,
                    "attn_tp_rank": 0,
                    "attn_tp_size": 1,
                    "attn_cp_size": 1,
                    "enable_cp_decode_attn_tp": False,
                },
            )
        )

    def tearDown(self):
        if self._saved_server_args is None:
            reset_context()
        else:
            get_context().set_server_args(self._saved_server_args)

    def test_enabled_mega_deployment_rejects_direct_updates(self):
        error = self._error(self._config())
        self.assertIsNotNone(error)
        self.assertIn("load_format='direct'", error)
        self.assertIn("SGLANG_SAIL_DSPARK_MEGA_ATTN=0", error)

    def test_any_disabled_gate_allows_direct_updates(self):
        cases = {
            "not sail": dict(is_sail=False),
            "other model": dict(config=self._config(model_type="deepseek_v3")),
            "q head norm": dict(config=self._config(q_head_norm=True)),
            "heads": dict(config=self._config(num_attention_heads=32)),
            "groups": dict(config=self._config(o_groups=4)),
            "head dim": dict(config=self._config(head_dim=128)),
            "rope dim": dict(config=self._config(qk_rope_head_dim=32)),
            "legacy backend": dict(backend="flashmla"),
            "gate off": dict(gate=False),
            "block-split swa rows": dict(interleaved=False),
        }
        for name, kwargs in cases.items():
            with self.subTest(case=name):
                kwargs.setdefault("config", self._config())
                self.assertIsNone(self._error(**kwargs))

    def test_tensor_parallel_and_cp_decode_sharding_allow_direct_updates(self):
        for name, override in (
            ("attn tp", {"attn_tp_size": 2}),
            ("cp decode", {"attn_cp_size": 2, "enable_cp_decode_attn_tp": True}),
        ):
            with self.subTest(case=name):
                with patch.dict(get_parallel()._overrides, override):
                    self.assertIsNone(self._error(self._config()))


class TestDsv4RopeCacheDeviceKeying(CustomTestCase):
    """Meta builds must neither read nor populate the real-device caches."""

    KWARGS = dict(
        dim=64,
        seqlen=128,
        original_seq_len=0,
        base=10000.0,
        factor=1.0,
        beta_fast=32,
        beta_slow=1,
    )

    def setUp(self):
        from sglang.kernels.ops.attention.dsv4 import rope

        self.rope = rope
        for fn in (
            rope._precompute_freqs_cis_cached,
            rope._precompute_cos_sin_table_cached,
        ):
            fn.cache_clear()
            self.addCleanup(fn.cache_clear)

    def _call(self, name, device):
        fn = getattr(self.rope, name)
        if device is None:
            return fn(**self.KWARGS)
        with torch.device(device):
            return fn(**self.KWARGS)

    def _cache_info(self, name):
        return getattr(self.rope, f"_{name}_cached").cache_info()

    def test_meta_and_cpu_alternate_in_both_orders(self):
        for name in ("precompute_freqs_cis", "precompute_cos_sin_table"):
            for order in (("meta", "cpu", "cpu"), ("cpu", "meta", "cpu")):
                with self.subTest(fn=name, order=order):
                    for fn in (
                        self.rope._precompute_freqs_cis_cached,
                        self.rope._precompute_cos_sin_table_cached,
                    ):
                        fn.cache_clear()
                    results = [self._call(name, device) for device in order]
                    for device, out in zip(order, results):
                        self.assertEqual(out.device.type, device)
                        self.assertEqual(out.is_meta, device == "meta")
                    # The two CPU calls share one cached object; the meta call
                    # neither reads nor writes an entry.
                    cpu = [
                        out for device, out in zip(order, results) if device == "cpu"
                    ]
                    self.assertIs(cpu[0], cpu[1])
                    info = self._cache_info(name)
                    self.assertEqual(info.currsize, 1)
                    self.assertEqual(info.misses, 1)
                    self.assertEqual(info.hits, 1)

    def test_cpu_result_has_storage_and_meta_result_does_not(self):
        for name in ("precompute_freqs_cis", "precompute_cos_sin_table"):
            with self.subTest(fn=name):
                meta = self._call(name, "meta")
                self.assertTrue(meta.is_meta)
                cpu = self._call(name, "cpu")
                self.assertFalse(cpu.is_meta)
                self.assertGreater(cpu.untyped_storage().nbytes(), 0)
                self.assertIs(self._call(name, "cpu"), cpu)


class TestPreshardedPostLoadHook(CustomTestCase):
    """The loader must run the model hook after rebinding parameter aliases."""

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False)
            self.derived = None
            self.rebound = False

        def post_presharded_load(self):
            assert self.rebound, "hook ran before parameter aliases were rebound"
            self.derived = self.proj.weight.data.double().sum().item()

    def _write_checkpoint(self, tmp, tensor):
        from safetensors.torch import save_file

        from sglang.srt.model_loader.loader import PreshardedModelLoader

        manifest_dir = os.path.join(tmp, "manifests")
        presharded_dir = os.path.join(tmp, "presharded")
        os.makedirs(manifest_dir)
        os.makedirs(presharded_dir)
        manifest = {
            "proj.weight": {
                "checksum": PreshardedModelLoader._hash_tensor(tensor),
                "size": tensor.numel() * tensor.element_size(),
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            }
        }
        with open(os.path.join(manifest_dir, "manifest_00000.json"), "w") as f:
            json.dump(manifest, f)
        plan = PreshardedModelLoader._build_dump_plan(
            world_size=1, tmp_dir=manifest_dir, max_file_bytes=10**12
        )
        entry = plan["files"][0]
        save_file(
            {t["stored_key"]: tensor for t in entry["tensors"]},
            os.path.join(presharded_dir, entry["filename"]),
        )
        with open(os.path.join(presharded_dir, "checksum.json"), "w") as f:
            json.dump(plan, f)
        return presharded_dir

    def test_hook_rebuilds_a_derived_value_from_restored_parameters(self):
        import sglang.srt.model_loader.loader as loader_mod
        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader.loader import PreshardedModelLoader

        tensor = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        loader = PreshardedModelLoader(LoadConfig())
        model_config = SimpleNamespace(dtype=torch.float32)
        order = []
        real_rebind = PreshardedModelLoader._rebind_parameter_aliases

        def initialize_model(*args, **kwargs):
            model = self._Model()
            model.proj.weight.data.zero_()
            return model

        def rebind(model):
            order.append("rebind")
            model.rebound = True
            real_rebind(model)

        with tempfile.TemporaryDirectory() as tmp:
            presharded_dir = self._write_checkpoint(tmp, tensor)
            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(loader_mod, "_initialize_model", initialize_model)
                )
                stack.enter_context(
                    patch.object(
                        loader_mod, "_get_quantization_config", lambda *a, **kw: None
                    )
                )
                stack.enter_context(
                    patch.object(
                        PreshardedModelLoader,
                        "_world_rank_and_size",
                        staticmethod(lambda: (0, 1)),
                    )
                )
                stack.enter_context(
                    patch.object(
                        PreshardedModelLoader,
                        "_rebind_parameter_aliases",
                        staticmethod(rebind),
                    )
                )
                model = loader._load_from_presharded(
                    model_config, DeviceConfig(device="cpu"), presharded_dir
                )
        self.assertEqual(order, ["rebind"])
        self.assertTrue(torch.equal(model.proj.weight.data, tensor))
        self.assertEqual(model.derived, tensor.double().sum().item())


class TestMegaDerivedTensorsStayOutOfPreshardedExtras(CustomTestCase):
    """A shard exported with Mega on must not feed a Mega-off rank."""

    DERIVED = _MEGA_DERIVED_ATTRS

    def _module(self, *, mega_enabled):
        attn = _make_mega_attn(transposed=True, cls=_MegaAttnModule)
        attn.mega_decode_enabled = mega_enabled
        if mega_enabled:
            with _mega_setup_runtime():
                attn.setup_mega_attention()
        return attn

    def _apply_extras(self, attn, extras):
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader.loader import PreshardedModelLoader

        PreshardedModelLoader(LoadConfig())._apply_presharded_file(
            items=[
                {"name": name, "stored_key": name, "is_extra": True} for name in extras
            ],
            cached=extras,
            model=attn,
            state_dict={},
            target_device=torch.device("cpu"),
            loaded_param_keys=set(),
            verify_hashes=[],
        )

    def _run_hook(self, attn):
        stage = SimpleNamespace(
            self_attn=attn, refresh_mhc_norm_weight_cache=lambda: None
        )
        holder = SimpleNamespace(stages=[stage])
        holder.post_load_weights = MethodType(
            dspark.DeepseekV4ForCausalLMDSpark.post_load_weights, holder
        )
        with _mega_setup_runtime():
            dspark.DeepseekV4ForCausalLMDSpark.post_presharded_load(holder)

    def _assert_no_derived(self, attn):
        for name in self.DERIVED:
            self.assertIsNone(getattr(attn, name), name)

    def test_export_with_mega_on_saves_no_derived_tensors(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            dspark_mega_gate_enabled,
        )
        from sglang.srt.model_loader.loader import PreshardedModelLoader

        donor = self._module(mega_enabled=True)
        for name in self.DERIVED:
            self.assertIsNotNone(getattr(donor, name), name)
        # Control: a public tensor on the same module is collected, so the
        # missing derived names come from the exclusion, not a blind walk.
        donor.public_control = torch.zeros(2)
        extras = PreshardedModelLoader._collect_extra_tensors(donor)
        self.assertIn("public_control", extras)
        for name in self.DERIVED:
            self.assertNotIn(name, extras)

        with envs.SGLANG_SAIL_DSPARK_MEGA_ATTN.override(False):
            restored = self._module(mega_enabled=dspark_mega_gate_enabled())
            self._apply_extras(restored, extras)
            self._run_hook(restored)
        self._assert_no_derived(restored)

    def test_legacy_shard_derived_tensors_are_dropped_when_mega_is_off(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            dspark_mega_gate_enabled,
        )

        donor = self._module(mega_enabled=True)
        # Shards dumped before the derived tensors moved behind private storage
        # still carry them as extras, and the loader restores them onto a rank
        # that never reads them.
        legacy = {
            "mega_wo_a": donor.mega_wo_a.clone(),
            "mega_cos_sin_cache": donor.mega_cos_sin_cache.clone(),
        }
        with envs.SGLANG_SAIL_DSPARK_MEGA_ATTN.override(False):
            attn = self._module(mega_enabled=dspark_mega_gate_enabled())
            self._apply_extras(attn, legacy)
            # The restore really does hand the tensors to the Mega-off module.
            for name in legacy:
                self.assertIsNotNone(getattr(attn, name), name)
            self._run_hook(attn)
        self.assertFalse(attn.mega_decode_enabled)
        self._assert_no_derived(attn)


class TestMegaBf16CapabilityGate(CustomTestCase):
    """The hard-fail switch must not let a missing prerequisite look green."""

    def test_every_missing_prerequisite_fails_instead_of_skipping(self):
        import sglang.srt.hardware_backend.sail.attention.flash_mla as flash_mla
        import sglang.srt.layers.deep_gemm_wrapper.configurer as configurer
        import sglang.srt.mem_cache.deepseek_v4_memory_pool as memory_pool
        from sglang.srt.environ import envs

        require = _ppu_method("_require_mega_support")

        class _Probe(unittest.TestCase):
            def runTest(self):
                pass

        probe = _Probe()
        prerequisites = (
            (configurer, "ENABLE_JIT_DEEPGEMM", False),
            (memory_pool, "dsv4_swa_layout_interleaved", lambda: False),
            (flash_mla, "flash_mla_mega_supports_bf16_output", lambda: False),
        )
        for owner, name, missing in prerequisites:
            for required, expected in (
                (True, AssertionError),
                (False, unittest.SkipTest),
            ):
                with self.subTest(prerequisite=name, required=required):
                    with (
                        _mega_setup_runtime(),
                        patch.object(owner, name, missing),
                        envs.SGLANG_TEST_REQUIRE_FLASHMLA_MEGA_BF16.override(required),
                        self.assertRaises(expected),
                    ):
                        require(probe)


if __name__ == "__main__":
    unittest.main()
