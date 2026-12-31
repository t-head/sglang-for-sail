"""Kimi K3's own kernels for a layer's sums and gathers serve its
attention-residual bank only: the standard residual path keeps the
boundary's collectives, even where those kernels run.
With SGLANG_K3_SP_ATTN_RES the bank and the stream stay on each rank's shard
across SP-MoE layers."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import test_declared_decoder_boundary as fixture
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_ar_fusion, k3_sp_collective
from sglang.srt.layers.layer_boundary import BatchVariant, layer_stack
from sglang.srt.layers.layer_boundary.residual.attn_bank import (
    AttnBank,
    AttnBankOutputRead,
)
from sglang.srt.models import kimi_k3
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# A latent MoE on every layer after the first.
CONFIG = SimpleNamespace(
    is_moe=True,
    num_experts=8,
    first_k_dense_replace=1,
    moe_layer_freq=1,
    routed_expert_hidden_size=2,
    num_hidden_layers=4,
    is_kda_layer=lambda layer_idx: False,
)


@contextmanager
def k3_planning(parallel, **options):
    """fixture.planning, also for the parallel layout K3's own declaration
    code reads (prefill CP, pipeline width)."""
    if not hasattr(parallel, "pp_size"):
        parallel.pp_size = 1
    if not hasattr(parallel, "cp_strategy"):
        parallel.cp_strategy = None
    if not hasattr(parallel, "enable_cp_tp_group_sharing"):
        parallel.enable_cp_tp_group_sharing = False
    with (
        fixture.planning(parallel, **options),
        patch.object(kimi_k3, "get_parallel", lambda: parallel),
    ):
        yield


def moe_layer(*, bank, sp_moe, all_reduce_fusion):
    """A K3 latent MoE layer's attributes that its stage declarations read."""
    layer = kimi_k3.KimiK3DecoderLayer.__new__(kimi_k3.KimiK3DecoderLayer)
    nn.Module.__init__(layer)
    layer.use_attn_residuals = bank
    layer.is_block_write_layer = False
    layer._sp_moe = sp_moe
    layer.all_reduce_fusion = all_reduce_fusion
    layer.input_layernorm = fixture.Norm()
    layer.post_attention_layernorm = fixture.Norm()
    for name in (
        "self_attention_res_proj",
        "self_attention_res_norm",
        "mlp_res_proj",
        "mlp_res_norm",
    ):
        setattr(layer, name, None)
    return layer


def declare(
    layers, *, sp_moe, carries=False, sp_collective=True, config=CONFIG, sp=False
):
    """Declare ``layers`` (index -> layer) in one layer stack, as if the
    stack enabled bank carry (``carries``), using K3's eligibility check.
    The final bank read gathers an SP-MoE layer's rows through the selected
    collective backend."""
    bank = AttnBank()
    has_bank = any(layer.use_attn_residuals for layer in layers.values())
    # Every layer of a model with a bank block size carries the bank.
    config = SimpleNamespace(
        **{**vars(config), "attn_res_block_size": 4 if has_bank else None}
    )
    parallel = fixture.parallel_of(attn_dp=1, attn_tp=2, pp_size=1)
    with (
        patch.object(k3_sp_collective, "enabled", return_value=sp_collective),
        patch.object(k3_ar_fusion, "enabled", return_value=True),
        patch.object(kimi_k3, "_shards_moe_rows", return_value=sp_moe),
        patch.object(kimi_k3, "get_parallel", return_value=parallel),
        patch.object(
            kimi_k3,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm=None),
        ),
        envs.SGLANG_K3_SP_ATTN_RES.override(carries),
        k3_planning(
            parallel,
            a2a=sp_moe,
            boundary_reduction="ar",
            sp=sp,
        ),
    ):
        final_read = (
            AttnBankOutputRead(
                bank,
                None,
                None,
                fixture.Norm(),
                attn_tp_gather=(
                    k3_sp_collective.all_gather if sp_moe and sp_collective else None
                ),
                reads_attn_tp_slices=kimi_k3._carries_bank_slices(config),
            )
            if has_bank
            else None
        )
        with layer_stack(final_read=final_read):
            for idx, layer in layers.items():
                layer._declare_stages(config, idx, bank)


class TestKimiK3BankOnShards(CustomTestCase):
    def stack(self, *, carries):
        layers = {
            idx: moe_layer(bank=True, sp_moe=True, all_reduce_fusion=False)
            for idx in (1, 2, 3)
        }
        declare(layers, sp_moe=True, carries=carries)
        return [
            (
                layer.attn_boundary.plan.paths[BatchVariant.ORDINARY],
                layer.ffn_boundary.plan.paths[BatchVariant.ORDINARY],
            )
            for layer in layers.values()
        ]

    def test_the_shard_mode_is_decided_at_construction(self):
        # A rank holds only its own rows of the bank: no pipeline rank after
        # it, no EAGLE3 capture, and no dense layer after an MoE layer.
        # DFLASH/DSPARK remain enabled on SAIL/PPU (aggregating local slices
        # and gathering only captured layers) while non-SAIL stays unchanged.
        cases = {
            (None, 1, 1, False): True,
            ("EAGLE", 1, 1, False): True,
            (None, 2, 1, False): False,
            ("EAGLE3", 1, 1, False): False,
            ("EAGLE3", 1, 1, True): False,
            ("DFLASH", 1, 1, False): False,
            ("DSPARK", 1, 1, False): False,
            ("DFLASH", 1, 1, True): True,
            ("DSPARK", 1, 1, True): True,
            (None, 1, 2, False): False,
        }
        for (algorithm, pp_size, moe_layer_freq, sail), carries in cases.items():
            config = SimpleNamespace(
                **{
                    **vars(CONFIG),
                    "attn_res_block_size": 4,
                    "num_hidden_layers": 6,
                    "moe_layer_freq": moe_layer_freq,
                }
            )
            with (
                self.subTest(
                    algorithm=algorithm,
                    pp_size=pp_size,
                    moe_layer_freq=moe_layer_freq,
                    sail=sail,
                ),
                patch.object(kimi_k3, "_shards_moe_rows", return_value=True),
                patch.object(kimi_k3, "is_sail", return_value=sail),
                envs.SGLANG_K3_SP_ATTN_RES.override(True),
                patch.object(
                    kimi_k3, "get_parallel", lambda: SimpleNamespace(pp_size=pp_size)
                ),
                patch.object(
                    kimi_k3,
                    "get_spec",
                    lambda: SimpleNamespace(speculative_algorithm=algorithm),
                ),
            ):
                self.assertEqual(kimi_k3._carries_bank_slices(config), carries)

    def test_dspark_capture_stream_aggregates_local_slice_and_gathers(self):
        import torch

        from sglang.srt.layers.attn_residual import AttnResidual, aggregate_stream
        from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBank

        torch.manual_seed(7)
        total_rows, attn_tp_size, hidden = 16, 4, 32
        shard_rows = total_rows // attn_tp_size
        nvb = 2

        full_hidden = torch.randn(total_rows, hidden, dtype=torch.bfloat16)
        full_bank_tensor = torch.randn(total_rows, 3, hidden, dtype=torch.bfloat16)

        class _Proj(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(1, hidden, dtype=torch.bfloat16) * 0.05
                )

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight), None

        class _Norm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.ones(hidden, dtype=torch.bfloat16)
                )
                self.variance_epsilon = 1e-6

            def forward(self, x):
                xf = x.float()
                inv = torch.rsqrt(
                    (xf * xf).mean(dim=-1, keepdim=True) + self.variance_epsilon
                )
                return (xf * inv * self.weight.float()).to(x.dtype)

        score_proj = _Proj()
        score_norm = _Norm()

        expected = aggregate_stream(
            full_hidden, full_bank_tensor, nvb, score_proj, score_norm
        )

        # Simulate each rank holding only its own slice of hidden_states and
        # bank rows (poisoning all non-local rows with NaN to prove they are
        # never read), then gathering across attention TP. Return a distinct
        # full-row sentinel tensor from fake_gather so the test fails if
        # _dspark_capture_stream ignores _gather's return value.
        local_slices = []
        for rank in range(attn_tp_size):
            r_slice = slice(rank * shard_rows, (rank + 1) * shard_rows)
            poisoned_bank = torch.full_like(full_bank_tensor, float("nan"))
            poisoned_bank[r_slice].copy_(full_bank_tensor[r_slice])

            bank = AttnBank()
            ar = AttnResidual(full_hidden, 3)
            ar.block_residual.copy_(poisoned_bank)
            ar.num_valid_blocks = nvb
            ar.written_on_slice = True
            bank.current = ar

            gathered_calls = []
            full_sentinel = torch.full(
                (total_rows, hidden), float(rank + 1), dtype=full_hidden.dtype
            )

            def fake_gather(local_out):
                gathered_calls.append(local_out.shape)
                local_slices.append(local_out.clone())
                return full_sentinel

            fake_model = SimpleNamespace(
                end_layer=4,
                layers=[
                    None,
                    None,
                    SimpleNamespace(
                        self_attention_res_proj=score_proj,
                        self_attention_res_norm=score_norm,
                        prev_valid_blocks=nvb,
                    ),
                ],
                attn_bank=bank,
                carries_bank_slices=True,
                _final_read=SimpleNamespace(_gather=fake_gather),
            )
            with (
                patch.object(
                    kimi_k3.residual_batch,
                    "snapshot",
                    side_effect=lambda h, fb: h,
                ),
                patch.object(kimi_k3, "_is_gfx95", False),
                get_parallel().override(attn_tp_size=attn_tp_size, attn_tp_rank=rank),
            ):
                out_gathered = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                    fake_model, 1, full_hidden[r_slice], SimpleNamespace()
                )
            self.assertEqual(gathered_calls, [(shard_rows, hidden)])
            self.assertIs(out_gathered, full_sentinel)
            self.assertEqual(out_gathered.shape, (total_rows, hidden))

        reconstructed = torch.cat(local_slices, dim=0)
        torch.testing.assert_close(reconstructed, expected, rtol=0, atol=0)

    def test_pre_gather_projector_registration_and_protocol(self):
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            _SupportsDSparkTargetHiddenProjection,
        )

        causal_lm = kimi_k3.KimiK3LinearForCausalLM.__new__(
            kimi_k3.KimiK3LinearForCausalLM
        )
        nn.Module.__init__(causal_lm)
        causal_lm.config = SimpleNamespace(hidden_size=32)
        causal_lm.logits_processor = SimpleNamespace(expected_aux_hidden_states=None)

        inner = kimi_k3.KimiK3LinearModel.__new__(kimi_k3.KimiK3LinearModel)
        nn.Module.__init__(inner)
        inner.config = causal_lm.config
        inner.pp_group = SimpleNamespace(world_size=1)
        inner.dspark_layers_to_capture = [0, 2, 3]
        inner.carries_bank_slices = True
        inner.attn_bank = AttnBank()
        inner._target_hidden_projector = None
        inner._project_decode_target_hidden = False
        causal_lm.model = inner

        self.assertIsInstance(causal_lm, _SupportsDSparkTargetHiddenProjection)

        vlm = kimi_k3.KimiK3ForConditionalGeneration.__new__(
            kimi_k3.KimiK3ForConditionalGeneration
        )
        nn.Module.__init__(vlm)
        vlm.language_model = causal_lm
        self.assertIsInstance(vlm, _SupportsDSparkTargetHiddenProjection)

        def projector(x):
            return x[:, :32]

        # Declines when carries_bank_slices is False.
        inner.carries_bank_slices = False
        with patch.object(kimi_k3, "_is_gfx95", False):
            self.assertFalse(
                causal_lm.set_dspark_target_hidden_projector(
                    projector, num_context_features=3
                )
            )
        inner.carries_bank_slices = True

        # Declines on feature count mismatch.
        with patch.object(kimi_k3, "_is_gfx95", False):
            self.assertFalse(
                causal_lm.set_dspark_target_hidden_projector(
                    projector, num_context_features=6
                )
            )

        # Declines when raw aux hidden export is requested.
        causal_lm.logits_processor.expected_aux_hidden_states = 3
        with patch.object(kimi_k3, "_is_gfx95", False):
            self.assertFalse(
                causal_lm.set_dspark_target_hidden_projector(
                    projector, num_context_features=3
                )
            )
        causal_lm.logits_processor.expected_aux_hidden_states = None

        # Prefill-only registration (DSpark / megakernel-aux mode).
        with patch.object(kimi_k3, "_is_gfx95", False):
            self.assertTrue(
                causal_lm.set_dspark_target_hidden_projector(
                    projector, num_context_features=3, project_decode=False
                )
            )
        self.assertEqual(causal_lm.get_aux_hidden_states_width(), 3 * 32)
        self.assertTrue(
            causal_lm.should_project_dspark_target_hidden(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
        )
        self.assertFalse(
            causal_lm.should_project_dspark_target_hidden(
                forward_mode=ForwardMode.TARGET_VERIFY,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
        )
        # Active layernorm_sp must disable pre-gather projection.
        fb_extend = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        with patch.object(
            kimi_k3, "get_forward", return_value=SimpleNamespace(sp_active=True)
        ):
            self.assertFalse(inner._should_project_aux_hidden_states(fb_extend))
        with patch.object(
            kimi_k3, "get_forward", return_value=SimpleNamespace(sp_active=False)
        ):
            self.assertTrue(inner._should_project_aux_hidden_states(fb_extend))
        self.assertFalse(
            causal_lm.should_project_dspark_target_hidden(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.LAST,
            )
        )

        # Prefill + decode registration (DFlash non-megakernel mode) shrinks
        # decode graph aux width from K*H to H.
        with patch.object(kimi_k3, "_is_gfx95", False):
            self.assertTrue(
                vlm.set_dspark_target_hidden_projector(
                    projector, num_context_features=3, project_decode=True
                )
            )
        self.assertEqual(vlm.get_aux_hidden_states_width(), 32)
        for mode in (
            ForwardMode.EXTEND,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DECODE,
            ForwardMode.IDLE,
        ):
            self.assertTrue(
                vlm.should_project_dspark_target_hidden(
                    forward_mode=mode,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                )
            )
        self.assertFalse(
            vlm.should_project_dspark_target_hidden(
                forward_mode=ForwardMode.TARGET_VERIFY,
                capture_hidden_mode=CaptureHiddenMode.NULL,
            )
        )
        # Forward-side _should_project_aux_hidden_states must match
        # should_project_dspark_target_hidden across FULL/LAST/NULL modes.
        for mode in (ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY):
            for cap_mode in (
                CaptureHiddenMode.FULL,
                CaptureHiddenMode.LAST,
                CaptureHiddenMode.NULL,
            ):
                fb = SimpleNamespace(forward_mode=mode, capture_hidden_mode=cap_mode)
                self.assertEqual(
                    inner._should_project_aux_hidden_states(fb),
                    causal_lm.should_project_dspark_target_hidden(
                        forward_mode=mode, capture_hidden_mode=cap_mode
                    ),
                )
        self.assertFalse(
            inner._should_project_aux_hidden_states(
                SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    capture_hidden_mode=CaptureHiddenMode.LAST,
                )
            )
        )

    def test_pre_gather_projection_single_gather_and_exact_parity(self):
        import torch

        from sglang.srt.layers.attn_residual import AttnResidual, aggregate_stream
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
        from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBank

        torch.manual_seed(17)
        total_rows, attn_tp_size, hidden = 16, 4, 24
        shard_rows = total_rows // attn_tp_size
        num_captures = 3
        nvb = 2

        class _Proj(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(1, hidden, dtype=torch.float32) * 0.05
                )

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight), None

        class _Norm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.ones(hidden, dtype=torch.float32)
                )
                self.variance_epsilon = 1e-6

            def forward(self, x):
                inv = torch.rsqrt(
                    (x * x).mean(dim=-1, keepdim=True) + self.variance_epsilon
                )
                return x * inv * self.weight

        layer_hiddens = [
            torch.randn(total_rows, hidden, dtype=torch.float32)
            for _ in range(num_captures)
        ]
        layer_banks = [
            torch.randn(total_rows, 3, hidden, dtype=torch.float32)
            for _ in range(num_captures)
        ]
        score_projs = [_Proj() for _ in range(num_captures)]
        score_norms = [_Norm() for _ in range(num_captures)]

        fc = torch.nn.Linear(num_captures * hidden, hidden, bias=False)
        hidden_norm = _Norm()

        def draft_projector(x: torch.Tensor) -> torch.Tensor:
            return hidden_norm(fc(x))

        # Baseline: capture full unsharded streams across all 3 layers, concat,
        # and run draft fc + hidden_norm on all total_rows.
        baseline_captures = [
            aggregate_stream(
                layer_hiddens[k],
                layer_banks[k],
                nvb,
                score_projs[k],
                score_norms[k],
            )
            for k in range(num_captures)
        ]
        expected = draft_projector(torch.cat(baseline_captures, dim=-1))

        # Pre-gather path: simulate 4 ranks with NaN-poisoned non-local bank
        # rows, mixing an unsharded dense layer (k=0) and sharded SP-MoE layers
        # (k=1, 2). Each rank must project its [shard_rows, 3*H] local pack and
        # perform exactly 1 gather of [shard_rows, H].
        rank_local_packs = []
        for rank in range(attn_tp_size):
            r_slice = slice(rank * shard_rows, (rank + 1) * shard_rows)
            gather_calls = []

            bank = AttnBank()
            fake_layers = [
                None,
                SimpleNamespace(
                    self_attention_res_proj=score_projs[0],
                    self_attention_res_norm=score_norms[0],
                    prev_valid_blocks=nvb,
                ),
                SimpleNamespace(
                    self_attention_res_proj=score_projs[1],
                    self_attention_res_norm=score_norms[1],
                    prev_valid_blocks=nvb,
                ),
                SimpleNamespace(
                    self_attention_res_proj=score_projs[2],
                    self_attention_res_norm=score_norms[2],
                    prev_valid_blocks=nvb,
                ),
            ]
            fake_model = SimpleNamespace(
                config=SimpleNamespace(hidden_size=hidden),
                end_layer=4,
                layers=fake_layers,
                attn_bank=bank,
                carries_bank_slices=True,
                _final_read=SimpleNamespace(
                    _gather=lambda x: gather_calls.append(tuple(x.shape)) or x
                ),
                _target_hidden_projector=draft_projector,
            )

            packer = AuxHiddenStatePacker(num_captures)
            with (
                patch.object(
                    kimi_k3.residual_batch,
                    "snapshot",
                    side_effect=lambda h, fb: h,
                ),
                patch.object(kimi_k3, "_is_gfx95", False),
                get_parallel().override(attn_tp_size=attn_tp_size, attn_tp_rank=rank),
            ):
                for k in range(num_captures):
                    poisoned = torch.full_like(layer_banks[k], float("nan"))
                    poisoned[r_slice].copy_(layer_banks[k][r_slice])
                    ar = AttnResidual(layer_hiddens[k], 3)
                    ar.block_residual.copy_(poisoned)
                    ar.num_valid_blocks = nvb
                    ar.written_on_slice = True
                    bank.current = ar
                    # Layer 0 arrives unsharded (dense); layers 1-2 arrive sharded.
                    h_in = layer_hiddens[k] if k == 0 else layer_hiddens[k][r_slice]
                    captured = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                        fake_model,
                        k,
                        h_in,
                        SimpleNamespace(),
                        local_rows=r_slice,
                        defer_gather=True,
                    )
                    self.assertEqual(tuple(captured.shape), (shard_rows, hidden))
                    packer.append(captured)

                # Zero gathers during layer captures.
                self.assertEqual(gather_calls, [])
                local_packed = packer.finalize()
                self.assertEqual(
                    tuple(local_packed.shape), (shard_rows, num_captures * hidden)
                )
                rank_local_packs.append(local_packed)

        # Simulate the real all-gather across ranks returning a distinct
        # full-row [total_rows, hidden] tensor copied into full-row static_out.
        projected_shards = [draft_projector(p) for p in rank_local_packs]
        for rank in range(attn_tp_size):
            r_slice = slice(rank * shard_rows, (rank + 1) * shard_rows)
            gather_calls = []
            proj_input_shapes = []

            def fake_full_gather(local_out, _rank=rank):
                gather_calls.append(tuple(local_out.shape))
                shards = list(projected_shards)
                shards[_rank] = local_out
                return torch.cat(shards, dim=0).clone()

            def tracked_projector(x):
                proj_input_shapes.append(tuple(x.shape))
                return draft_projector(x)

            fake_model = SimpleNamespace(
                config=SimpleNamespace(hidden_size=hidden),
                _final_read=SimpleNamespace(_gather=fake_full_gather),
                _target_hidden_projector=tracked_projector,
            )
            static_out = torch.full(
                (total_rows, hidden), float("nan"), dtype=torch.float32
            )
            out = kimi_k3.KimiK3LinearModel._finalize_projected_aux_hidden_states(
                fake_model,
                rank_local_packs[rank],
                forward_batch=SimpleNamespace(aux_hidden_states_buffer=static_out),
                gather=True,
            )
            self.assertIs(out, static_out)
            self.assertEqual(tuple(out.shape), (total_rows, hidden))
            self.assertEqual(proj_input_shapes, [(shard_rows, num_captures * hidden)])
            self.assertEqual(gather_calls, [(shard_rows, hidden)])
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)

    def test_pre_gather_projection_unpadded_and_empty_fallback(self):
        import torch

        hidden = 16
        gather_calls = []
        proj_calls = []

        def fake_projector(x):
            proj_calls.append(tuple(x.shape))
            return x[:, :hidden] * 2.0

        fake_model = SimpleNamespace(
            config=SimpleNamespace(hidden_size=hidden),
            _projected_aux_width=hidden,
            _target_hidden_projector=fake_projector,
            _final_read=SimpleNamespace(
                _gather=lambda x: gather_calls.append(tuple(x.shape)) or x
            ),
        )

        # Unpadded eager batch (gather=False): projects without gathering.
        unpadded = torch.randn(7, 3 * hidden)
        out = kimi_k3.KimiK3LinearModel._finalize_projected_aux_hidden_states(
            fake_model,
            unpadded,
            forward_batch=SimpleNamespace(aux_hidden_states_buffer=None),
            gather=False,
        )
        self.assertEqual(tuple(out.shape), (7, hidden))
        self.assertEqual(proj_calls, [(7, 3 * hidden)])
        self.assertEqual(gather_calls, [])
        torch.testing.assert_close(out, unpadded[:, :hidden] * 2.0)

        # Empty batch (0 rows): skips both projector and gather.
        proj_calls.clear()
        empty = torch.empty(0, 3 * hidden)
        out_empty = kimi_k3.KimiK3LinearModel._finalize_projected_aux_hidden_states(
            fake_model,
            empty,
            forward_batch=SimpleNamespace(aux_hidden_states_buffer=None),
            gather=False,
        )
        self.assertEqual(tuple(out_empty.shape), (0, hidden))
        self.assertEqual(proj_calls, [])
        self.assertEqual(gather_calls, [])

    def test_dflash_draft_and_worker_pre_gather_wiring(self):
        import torch

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import dflash
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        draft = dflash.DFlashDraftModel.__new__(dflash.DFlashDraftModel)
        draft.fc_tp_columns = None
        draft.quantizable = False
        draft.shards_context_fc = True
        draft.fc = SimpleNamespace(out_features=64)
        with patch.object(dflash, "muse_gfx95_like", False):
            self.assertTrue(draft.supports_pre_gather_target_hidden_projection)

        # ROCm collective-backed context fc must be excluded when attn_dp is off
        # and allowed once attn_dp is enabled.
        with (
            patch.object(dflash, "muse_gfx95_like", True),
            get_parallel().override(tp_size=8, attn_dp_enabled=False),
        ):
            self.assertFalse(draft.supports_pre_gather_target_hidden_projection)
        with (
            patch.object(dflash, "muse_gfx95_like", True),
            get_parallel().override(tp_size=8, attn_dp_enabled=True),
        ):
            self.assertTrue(draft.supports_pre_gather_target_hidden_projection)

        draft.fc_tp_columns = (0, 8)
        self.assertFalse(draft.supports_pre_gather_target_hidden_projection)

        # Verify DFlashWorkerV2 configures project_decode=True without megakernel
        # and forwards projected=True in _append_target_hidden_decode without
        # calling draft_model.project_target_hidden again.
        recorded_set = []

        class _FakeTarget:
            def set_dspark_target_hidden_projector(
                self, projector, *, num_context_features, project_decode=False
            ):
                recorded_set.append((num_context_features, project_decode))
                self._project_decode = project_decode
                return True

            def should_project_dspark_target_hidden(
                self, *, forward_mode, capture_hidden_mode
            ):
                return capture_hidden_mode.is_full() and (
                    self._project_decode
                    or forward_mode.is_extend_or_draft_extend_or_mixed()
                )

        def fail_if_reprojected(_x):
            raise AssertionError("project_target_hidden must not run twice")

        fake_worker = SimpleNamespace(
            draft_model=SimpleNamespace(
                supports_pre_gather_target_hidden_projection=True,
                project_target_hidden=fail_if_reprojected,
                num_context_features=6,
                fc_tp_columns=None,
            ),
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(model=_FakeTarget())
            ),
            _megakernel_dflash_runtime=None,
            _target_tp_rank=0,
            _target_hidden_projection_enabled=False,
            _aux_graph_runner=None,
        )
        enabled = DFlashWorkerV2._configure_target_hidden_projection(fake_worker)
        self.assertTrue(enabled)
        self.assertEqual(recorded_set, [(6, True)])
        fake_worker._target_hidden_projection_enabled = enabled
        self.assertTrue(
            DFlashWorkerV2._is_target_hidden_projected(
                fake_worker, forward_mode=ForwardMode.TARGET_VERIFY
            )
        )

        # With megakernel aux active, decode projection stays disabled (prefill only).
        fake_worker._megakernel_dflash_runtime = object()
        recorded_set.clear()
        enabled_mega = DFlashWorkerV2._configure_target_hidden_projection(fake_worker)
        self.assertTrue(enabled_mega)
        self.assertEqual(recorded_set, [(6, False)])
        self.assertFalse(
            DFlashWorkerV2._is_target_hidden_projected(
                fake_worker, forward_mode=ForwardMode.TARGET_VERIFY
            )
        )
        self.assertTrue(
            DFlashWorkerV2._is_target_hidden_projected(
                fake_worker, forward_mode=ForwardMode.EXTEND
            )
        )

        # _append_target_hidden_decode forwards projected=True cleanly.
        appended = []
        fake_worker._append_target_hidden_to_draft_kv_by_loc = lambda **kwargs: (
            appended.append(kwargs)
        )
        dummy = torch.zeros(4, 16)
        DFlashWorkerV2._append_target_hidden_decode(
            fake_worker,
            target_hidden=dummy,
            cache_loc=torch.zeros(4, dtype=torch.int64),
            positions=torch.zeros(4, dtype=torch.int64),
            cache_loc_2d=torch.zeros(2, 2, dtype=torch.int64),
            commit_lens=torch.ones(2, dtype=torch.int32),
            projected=True,
        )
        self.assertEqual(len(appended), 1)
        self.assertTrue(appended[0]["projected"])

        # Subclasses overriding _split_target_hidden (e.g. DMTPWorker) must opt out.
        class _SplitSubclass(DFlashWorkerV2):
            target_worker = fake_worker.target_worker

            def _split_target_hidden(self, hidden):
                return hidden, None

        split_worker = _SplitSubclass.__new__(_SplitSubclass)
        split_worker.draft_model = fake_worker.draft_model
        split_worker._megakernel_dflash_runtime = None
        split_worker._target_tp_rank = 0
        self.assertFalse(split_worker._configure_target_hidden_projection())

        # _append_target_hidden_decode with an active aux graph runner does not
        # double-project when projected=True and forwards projected=True on fallback.
        appended.clear()
        fake_worker._aux_graph_runner = SimpleNamespace(
            can_run_graph=lambda _bs, _h: False,
            max_bs=4,
            hidden_width=16,
            hidden_dtype=dummy.dtype,
        )
        fake_worker._logged_aux_graph_mismatch = True
        DFlashWorkerV2._append_target_hidden_decode(
            fake_worker,
            target_hidden=dummy,
            cache_loc=torch.zeros(4, dtype=torch.int64),
            positions=torch.zeros(4, dtype=torch.int64),
            cache_loc_2d=torch.zeros(2, 2, dtype=torch.int64),
            commit_lens=torch.ones(2, dtype=torch.int32),
            projected=True,
        )
        self.assertEqual(len(appended), 1)
        self.assertTrue(appended[0]["projected"])

    def test_pre_gather_projected_width_and_worker_selection(self):
        import torch

        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        hidden, draft_hidden = 48, 32
        causal_lm = kimi_k3.KimiK3LinearForCausalLM.__new__(
            kimi_k3.KimiK3LinearForCausalLM
        )
        nn.Module.__init__(causal_lm)
        causal_lm.config = SimpleNamespace(hidden_size=hidden)
        causal_lm.logits_processor = SimpleNamespace(expected_aux_hidden_states=None)

        inner = kimi_k3.KimiK3LinearModel.__new__(kimi_k3.KimiK3LinearModel)
        nn.Module.__init__(inner)
        inner.config = causal_lm.config
        inner.pp_group = SimpleNamespace(world_size=1)
        inner.dspark_layers_to_capture = [0, 2, 3]
        inner.carries_bank_slices = True
        inner.attn_bank = AttnBank()
        inner._target_hidden_projector = None
        inner._project_decode_target_hidden = False
        inner._projected_aux_width = hidden
        causal_lm.model = inner

        def narrow_projector(x):
            return x[:, :draft_hidden]

        with patch.object(kimi_k3, "_is_gfx95", False):
            self.assertTrue(
                causal_lm.set_dspark_target_hidden_projector(
                    narrow_projector,
                    num_context_features=3,
                    project_decode=True,
                    projected_width=draft_hidden,
                )
            )
        self.assertEqual(causal_lm.get_aux_hidden_states_width(), draft_hidden)

        # Non-H projected width routes through layer_boundary_ops.attn_tp_gather.
        final_read_calls = []
        attn_tp_calls = []
        inner._final_read = SimpleNamespace(
            _gather=lambda t: final_read_calls.append(tuple(t.shape)) or t
        )
        with patch.object(
            kimi_k3.layer_boundary_ops,
            "attn_tp_gather",
            side_effect=lambda t, owned=True: attn_tp_calls.append(tuple(t.shape)) or t,
        ):
            out = inner._finalize_projected_aux_hidden_states(
                torch.randn(4, 3 * hidden),
                forward_batch=SimpleNamespace(aux_hidden_states_buffer=None),
                gather=True,
            )
        self.assertEqual(tuple(out.shape), (4, draft_hidden))
        self.assertEqual(final_read_calls, [])
        self.assertEqual(attn_tp_calls, [(4, draft_hidden)])

        # Empty batch returns (0, projected_width).
        out_empty = inner._finalize_projected_aux_hidden_states(
            torch.empty(0, 3 * hidden),
            forward_batch=SimpleNamespace(aux_hidden_states_buffer=None),
            gather=False,
        )
        self.assertEqual(tuple(out_empty.shape), (0, draft_hidden))

        # DFlashWorkerV2 forwards draft_model.config.hidden_size as projected_width.
        registered = []

        class _FakeTarget:
            def set_dspark_target_hidden_projector(
                self,
                projector,
                *,
                num_context_features,
                project_decode=False,
                projected_width=None,
            ):
                registered.append((projector.__name__, project_decode, projected_width))
                return True

            def should_project_dspark_target_hidden(
                self, *, forward_mode, capture_hidden_mode
            ):
                return capture_hidden_mode.is_full()

        def project_target_hidden(x):
            return x[:, :draft_hidden]

        fake_worker = SimpleNamespace(
            draft_model=SimpleNamespace(
                config=SimpleNamespace(hidden_size=draft_hidden),
                supports_pre_gather_target_hidden_projection=True,
                project_target_hidden=project_target_hidden,
                num_context_features=3,
                fc_tp_columns=None,
            ),
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(model=_FakeTarget())
            ),
            _megakernel_dflash_runtime=None,
            _target_tp_rank=0,
            _target_hidden_projection_enabled=False,
        )
        self.assertTrue(DFlashWorkerV2._configure_target_hidden_projection(fake_worker))
        self.assertEqual(registered, [("project_target_hidden", True, draft_hidden)])

        # Internal TypeError raised inside setter must propagate, not silently degrade.
        class _BrokenTarget:
            def set_dspark_target_hidden_projector(
                self,
                projector,
                *,
                num_context_features,
                project_decode=False,
                projected_width=None,
            ):
                raise TypeError("internal bug inside setter")

            def should_project_dspark_target_hidden(
                self, *, forward_mode, capture_hidden_mode
            ):
                return False

        broken_worker = SimpleNamespace(
            draft_model=fake_worker.draft_model,
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(model=_BrokenTarget())
            ),
            _megakernel_dflash_runtime=None,
            _target_tp_rank=0,
            _target_hidden_projection_enabled=False,
        )
        with self.assertRaisesRegex(TypeError, "internal bug inside setter"):
            DFlashWorkerV2._configure_target_hidden_projection(broken_worker)

        # DSparkWorkerV2 configures prefill-only Level 1 projection on KimiK3.
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            _configure_target_hidden_projection as configure_dspark_proj,
        )

        inner._target_hidden_projector = None
        inner._project_decode_target_hidden = False
        inner._projected_aux_width = hidden
        dspark_draft = SimpleNamespace(
            supports_pre_gather_target_hidden_projection=True,
            project_target_hidden=project_target_hidden,
            num_context_features=3,
        )
        with patch.object(kimi_k3, "_is_gfx95", False):
            self.assertTrue(
                configure_dspark_proj(
                    target_model=causal_lm,
                    draft_model=dspark_draft,
                    is_deepseek_v4_draft=False,
                )
            )
        self.assertEqual(causal_lm.get_aux_hidden_states_width(), 3 * hidden)
        self.assertTrue(
            causal_lm.should_project_dspark_target_hidden(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
        )
        self.assertFalse(
            causal_lm.should_project_dspark_target_hidden(
                forward_mode=ForwardMode.TARGET_VERIFY,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
        )

    def test_pre_gather_projection_skips_attn_tp_slicing_on_cp_extend(self):
        """Context-parallel extend ranks hold distinct CP token shards; do not
        re-slice or all-gather them over attention TP even when
        ``attn_tp_size > 1`` divides the local CP row count."""
        import torch

        from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
        from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBank
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )

        cp_rows, hidden, draft_hidden = 16, 16, 12
        torch.manual_seed(2026)
        w_fc = torch.randn(draft_hidden, 2 * hidden) * 0.1

        def projector(x):
            return torch.nn.functional.linear(x, w_fc)

        def _make_bank_and_model(rank_hidden):
            bank = AttnBank()
            bank.open(rank_hidden, block_num=2)
            bank.require().write(rank_hidden * 0.5)
            layer = SimpleNamespace(
                self_attention_res_proj=SimpleNamespace(
                    weight=torch.randn(1, hidden) * 0.1
                ),
                self_attention_res_norm=lambda x: x,
                prev_valid_blocks=1,
            )
            gather_calls = []
            model = SimpleNamespace(
                attn_bank=bank,
                layers=[layer, layer],
                end_layer=2,
                config=SimpleNamespace(hidden_size=hidden, attn_res_block_size=1),
                output_attn_res_proj=SimpleNamespace(
                    weight=torch.randn(1, hidden) * 0.1
                ),
                output_attn_res_norm=lambda x: x,
                _target_hidden_projector=projector,
                _projected_aux_width=draft_hidden,
                _final_read=SimpleNamespace(
                    _gather=lambda x: gather_calls.append(tuple(x.shape)) or x
                ),
            )
            return model, gather_calls

        rank0_tokens = torch.randn(cp_rows, hidden)
        model, gather_calls = _make_bank_and_model(rank0_tokens)
        cp_extend_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            aux_hidden_states_buffer=None,
        )
        decode_batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            aux_hidden_states_buffer=None,
        )

        with (
            get_parallel().override(
                attn_tp_size=4,
                attn_tp_rank=1,
                attn_cp_size=4,
                attn_cp_rank=1,
            ),
            patch.object(kimi_k3, "_is_gfx95", False),
            patch.object(
                kimi_k3.residual_batch, "snapshot", side_effect=lambda h, fb: h
            ),
            patch.object(
                kimi_k3,
                "aggregate_stream",
                side_effect=lambda h, br, nvb, sp, sn: h + br[:, 0, :],
            ),
        ):
            # Active CP extend: must NOT slice 16 -> 4 or gather over attn_tp.
            with patch.object(kimi_k3, "_batch_shards_over_cp", return_value=True):
                local_rows = kimi_k3.KimiK3LinearModel._aux_capture_local_rows(
                    model, cp_extend_batch
                )
                self.assertIsNone(local_rows)
                packer = AuxHiddenStatePacker(2)
                for layer_idx in (0, 1):
                    packer.append(
                        kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                            model,
                            layer_idx,
                            rank0_tokens,
                            cp_extend_batch,
                            local_rows=local_rows,
                            defer_gather=True,
                        )
                    )
                out = kimi_k3.KimiK3LinearModel._finalize_projected_aux_hidden_states(
                    model,
                    packer.finalize(),
                    forward_batch=cp_extend_batch,
                    gather=local_rows is not None,
                )
            self.assertEqual(gather_calls, [])
            expected_cap = rank0_tokens + rank0_tokens * 0.5
            expected_out = projector(torch.cat([expected_cap, expected_cap], dim=-1))
            self.assertEqual(tuple(out.shape), (cp_rows, draft_hidden))
            torch.testing.assert_close(out, expected_out, rtol=0, atol=0)

            # Non-CP batch (e.g. decode verify or short non-CP extend) on a
            # CP-configured server still slices & gathers over attn_tp.
            with patch.object(kimi_k3, "_batch_shards_over_cp", return_value=False):
                decode_rows = kimi_k3.KimiK3LinearModel._aux_capture_local_rows(
                    model, decode_batch
                )
                self.assertEqual(decode_rows, slice(4, 8))


if __name__ == "__main__":
    unittest.main()
