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
from sglang.srt.layers.layer_boundary import prepare as comm_ops
from sglang.srt.layers.layer_boundary.ops import attn_tp_gather_input, keep_output
from sglang.srt.layers.layer_boundary.residual.attn_bank import (
    AttnBank,
    AttnBankOutputRead,
)
from sglang.srt.models import kimi_k3
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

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


def declare(layers, *, sp_moe, carries=False, sp_collective=True, config=CONFIG):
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


class TestKimiK3StageKernels(CustomTestCase):
    def ffn_path(self, *, bank, sp_moe, all_reduce_fusion):
        layer = moe_layer(bank=bank, sp_moe=sp_moe, all_reduce_fusion=all_reduce_fusion)
        declare({1: layer}, sp_moe=sp_moe)
        return layer.ffn_boundary.plan.paths[BatchVariant.ORDINARY]

    @staticmethod
    def kernels(path):
        step = path.entry.prepare.keywords["step"]
        gather = getattr(path.output_move, "keywords", {}).get("gather")
        fusions = tuple(f.run for f in step.keywords["read_fusions"])
        return step.func, fusions, gather

    def test_the_standard_path_keeps_the_boundary_collectives(self):
        for sp_moe in (True, False):
            with self.subTest(sp_moe=sp_moe):
                entry, fusions, gather = self.kernels(
                    self.ffn_path(bank=False, sp_moe=sp_moe, all_reduce_fusion=True)
                )
                self.assertIs(
                    entry,
                    comm_ops._attn_tp_reduce_scatter_update_read
                    if sp_moe
                    else comm_ops._reduce_update_read,
                )
                self.assertEqual(fusions, ())
                self.assertIsNone(gather)

    def test_the_bank_takes_the_tuned_reduce_scatter_and_gather(self):
        entry, fusions, gather = self.kernels(
            self.ffn_path(bank=True, sp_moe=True, all_reduce_fusion=False)
        )
        self.assertIs(entry, comm_ops._attn_tp_reduce_scatter_update_read)
        self.assertEqual(fusions, (kimi_k3._k3_reduce_scatter_add,))
        self.assertIs(gather, k3_sp_collective.all_gather)

    def test_the_bank_takes_the_fused_all_reduce(self):
        entry, fusions, gather = self.kernels(
            self.ffn_path(bank=True, sp_moe=False, all_reduce_fusion=True)
        )
        self.assertIs(entry, comm_ops._reduce_update_read)
        self.assertEqual(fusions, (kimi_k3._k3_all_reduce_add,))
        self.assertIsNone(gather)


class TestKimiK3BankOnShards(CustomTestCase):
    def test_nccl_keeps_bank_shards_without_custom_collectives(self):
        layers = {
            idx: moe_layer(bank=True, sp_moe=True, all_reduce_fusion=False)
            for idx in (1, 2, 3)
        }
        # Exercise the real eligibility check and stage planner. No custom
        # communicator or device tuning table is available on this path.
        declare(layers, sp_moe=True, carries=True, sp_collective=False)
        for idx, layer in layers.items():
            with self.subTest(layer=idx):
                attn = layer.attn_boundary.plan.paths[BatchVariant.ORDINARY]
                ffn = layer.ffn_boundary.plan.paths[BatchVariant.ORDINARY]
                self.assertIs(ffn.output_move, keep_output)
                step = ffn.entry.prepare.keywords["step"]
                self.assertIs(step.func, comm_ops._attn_tp_reduce_scatter_update_read)
                self.assertEqual(step.keywords["read_fusions"], ())
                self.assertEqual(step.keywords["scatters_residual"], idx == 1)
                if idx > 1:
                    self.assertIs(attn.entry.input_move, attn_tp_gather_input)
                    read = attn.entry.prepare.keywords["step"]
                    self.assertEqual(read.keywords["read_gathers"], ())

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

    def test_consecutive_moe_layers_stay_on_their_shards(self):
        for idx, (attn, ffn) in enumerate(self.stack(carries=True)):
            with self.subTest(layer=idx + 1):
                # The stack's last FFN too: the final read takes its shard.
                self.assertIs(ffn.output_move, keep_output)
                step = ffn.entry.prepare.keywords["step"]
                self.assertIs(step.func, comm_ops._attn_tp_reduce_scatter_update_read)
                self.assertEqual(step.keywords["scatters_residual"], idx == 0)
                # The bank's fused reduce-scatter and read first, then K3's
                # reduce-scatter with the residual add.
                fusions = step.keywords["read_fusions"]
                self.assertEqual([f.reads for f in fusions], [True, False])
                self.assertIs(fusions[1].run, kimi_k3._k3_reduce_scatter_add)
                if idx == 0:
                    self.assertIsNone(attn.entry.input_move)
                    continue
                # Read on the shard, then gathered: by the bank's kernel that
                # does both, else K3's tuned all-gather, else the boundary's.
                self.assertIs(attn.entry.input_move.func, attn_tp_gather_input)
                self.assertIs(
                    attn.entry.input_move.keywords["gather"],
                    k3_sp_collective.all_gather,
                )
                read = attn.entry.prepare.keywords["step"]
                self.assertEqual(len(read.keywords["read_gathers"]), 1)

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
        projected_shards = []
        for rank in range(attn_tp_size):
            r_slice = slice(rank * shard_rows, (rank + 1) * shard_rows)
            gather_calls = []
            proj_input_shapes = []

            def fake_gather(local_out):
                gather_calls.append(tuple(local_out.shape))
                return local_out

            def tracked_projector(x):
                proj_input_shapes.append(tuple(x.shape))
                return draft_projector(x)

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
                _final_read=SimpleNamespace(_gather=fake_gather),
                _target_hidden_projector=tracked_projector,
            )

            packer = AuxHiddenStatePacker(num_captures)
            with (
                patch.object(
                    kimi_k3.residual_batch,
                    "snapshot",
                    side_effect=lambda h, fb: h,
                ),
                patch.object(kimi_k3, "_is_gfx95", False),
                patch(
                    "sglang.srt.layers.layer_boundary.residual.attn_bank.get_parallel",
                    return_value=SimpleNamespace(
                        attn_tp_size=attn_tp_size, attn_tp_rank=rank
                    ),
                ),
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

                static_out = torch.empty((shard_rows, hidden), dtype=torch.float32)
                out = kimi_k3.KimiK3LinearModel._finalize_projected_aux_hidden_states(
                    fake_model,
                    local_packed,
                    forward_batch=SimpleNamespace(aux_hidden_states_buffer=static_out),
                    gather=True,
                )
                self.assertIs(out, static_out)

            self.assertEqual(proj_input_shapes, [(shard_rows, num_captures * hidden)])
            self.assertEqual(gather_calls, [(shard_rows, hidden)])
            projected_shards.append(out)

        reconstructed = torch.cat(projected_shards, dim=0)
        torch.testing.assert_close(reconstructed, expected, rtol=1e-5, atol=1e-6)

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
        with (
            patch.object(dflash, "_muse_gfx95_like", False),
            patch.object(
                dflash,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=8, attn_dp_enabled=True),
            ),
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
            _megakernel_aux=None,
            _target_tp_rank=0,
            _target_hidden_projection_enabled=False,
            _use_aux_graph=False,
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
        fake_worker._megakernel_aux = object()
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

    def test_pre_gather_mla_kv_projection_exact_parity_and_reload_safety(self):
        import torch

        from sglang.srt.models import dflash

        torch.manual_seed(29)
        num_tokens, hidden, num_captures = 12, 48, 3
        kv_lora_rank, qk_rope_head_dim, q_lora_rank = 8, 4, 10
        kv_dim = kv_lora_rank + qk_rope_head_dim
        num_layers = 3  # 3 * 12 = 36 < 48

        class _Norm(torch.nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(dim) * 0.1 + 1.0)
                self.eps = 1e-6

            def forward(self, x):
                inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
                return x * inv * self.weight

        def fake_rotary(positions, q, k):
            scale = (positions.float() * 0.05 + 1.0).view(-1, 1, 1)
            return q, k * scale

        layers = torch.nn.ModuleList()
        for idx in range(num_layers):
            attn = dflash.DFlashMLAAttention.__new__(dflash.DFlashMLAAttention)
            nn.Module.__init__(attn)
            attn.kv_lora_rank = kv_lora_rank
            attn.qk_rope_head_dim = qk_rope_head_dim
            attn.rotary_emb = fake_rotary
            attn.kv_a_layernorm = _Norm(kv_lora_rank)
            attn.attn_mqa = SimpleNamespace(layer_id=idx)
            # Mix fused_qkv_a_proj_with_mqa (q_lora_rank set) and kv_a_proj_with_mqa.
            if idx < 2:
                attn.q_lora_rank = q_lora_rank
                attn.fused_qkv_a_proj_with_mqa = torch.nn.Linear(
                    hidden, q_lora_rank + kv_dim, bias=False
                )
            else:
                attn.q_lora_rank = None
                lin = torch.nn.Linear(hidden, kv_dim, bias=False)
                attn.kv_a_proj_with_mqa = SimpleNamespace(
                    weight=lin.weight,
                    quant_method=None,
                    __call__=lambda x, _l=lin: (_l(x), None),
                )
                attn.kv_a_proj_with_mqa = torch.nn.Module()
                attn.kv_a_proj_with_mqa.weight = lin.weight
                attn.kv_a_proj_with_mqa.quant_method = None
                attn.kv_a_proj_with_mqa.forward = lambda x, _l=lin: (_l(x), None)
            layer = nn.Module()
            layer.self_attn = attn
            layers.append(layer)

        draft = dflash.DFlashDraftModel.__new__(dflash.DFlashDraftModel)
        nn.Module.__init__(draft)
        draft.config = SimpleNamespace(hidden_size=hidden)
        draft.num_context_features = num_captures
        draft.fc_tp_columns = None
        draft.quantizable = False
        draft.shards_context_fc = False
        draft.fc = torch.nn.Linear(num_captures * hidden, hidden, bias=False)
        draft.hidden_norm = _Norm(hidden)
        draft.layers = layers
        draft._fused_mla_kv_a_weight = None

        with (
            patch.object(dflash, "_muse_gfx95_like", False),
            patch.object(
                dflash,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=8, attn_dp_enabled=True),
            ),
        ):
            self.assertTrue(draft.supports_pre_gather_mla_kv_projection)
            self.assertEqual(draft.pre_gather_mla_kv_width, num_layers * kv_dim)

            # Declines when combined KV latent width is not narrower than hidden_size.
            draft.config.hidden_size = num_layers * kv_dim
            self.assertFalse(draft.supports_pre_gather_mla_kv_projection)
            draft.config.hidden_size = hidden

            # Baseline: project_target_hidden -> per-layer write_context_kv.
            target_hidden = torch.randn(num_tokens, num_captures * hidden)
            positions = torch.arange(num_tokens, dtype=torch.int64)
            cache_loc = torch.arange(num_tokens, dtype=torch.int64)

            baseline_writes = []
            preproj_writes = []

            class _FakePool:
                def __init__(self, sink):
                    self.sink = sink

                def set_mla_kv_buffer(self, attn_mqa, loc, k_nope, k_pe):
                    self.sink.append((attn_mqa.layer_id, k_nope.clone(), k_pe.clone()))

            with patch.object(dflash, "layer_window_locs", return_value=None):
                ctx_hidden = draft.project_target_hidden(target_hidden)
                for layer in draft.layers:
                    layer.self_attn.write_context_kv(
                        pool=_FakePool(baseline_writes),
                        positions=positions,
                        hidden_states=ctx_hidden,
                        cache_loc=cache_loc,
                    )

                # Level 2: fused multi-layer kv_a_proj + kv_a_layernorm -> preprojected_kv write.
                packed_kv = draft.project_target_hidden_to_mla_kv(target_hidden)
                self.assertEqual(
                    tuple(packed_kv.shape), (num_tokens, num_layers * kv_dim)
                )
                self.assertIsNotNone(draft._fused_mla_kv_a_weight)

                offset = 0
                for layer in draft.layers:
                    w = layer.self_attn.context_kv_latent_width
                    layer.self_attn.write_context_kv(
                        pool=_FakePool(preproj_writes),
                        positions=positions,
                        hidden_states=packed_kv[..., offset : offset + w],
                        cache_loc=cache_loc,
                        preprojected_kv=True,
                    )
                    offset += w

            self.assertEqual(len(baseline_writes), num_layers)
            self.assertEqual(len(preproj_writes), num_layers)
            for (lid_b, nope_b, pe_b), (lid_p, nope_p, pe_p) in zip(
                baseline_writes, preproj_writes
            ):
                self.assertEqual(lid_b, lid_p)
                self.assertTrue(nope_p.is_contiguous())
                self.assertTrue(pe_p.is_contiguous())
                torch.testing.assert_close(nope_p, nope_b, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(pe_p, pe_b, rtol=1e-5, atol=1e-6)

            # Weight reload safety: mutating a weight and calling post_load_weights
            # invalidates _fused_mla_kv_a_weight and produces updated outputs.
            with torch.no_grad():
                draft.layers[0].self_attn.fused_qkv_a_proj_with_mqa.weight.mul_(2.0)
            with patch.object(
                dflash.DFlashMLAAttention, "absorb_kv_b_proj", return_value=None
            ):
                draft.post_load_weights()
            self.assertIsNone(draft._fused_mla_kv_a_weight)
            reloaded_kv = draft.project_target_hidden_to_mla_kv(target_hidden)
            self.assertFalse(
                torch.allclose(reloaded_kv[..., :kv_dim], packed_kv[..., :kv_dim])
            )
            torch.testing.assert_close(
                reloaded_kv[..., kv_dim:], packed_kv[..., kv_dim:], rtol=1e-5, atol=1e-6
            )

    def test_pre_gather_mla_kv_width_and_worker_selection(self):
        import torch

        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        hidden, kv_width = 48, 36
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

        def kv_projector(x):
            return x[:, :kv_width]

        with patch.object(kimi_k3, "_is_gfx95", False):
            self.assertTrue(
                causal_lm.set_dspark_target_hidden_projector(
                    kv_projector,
                    num_context_features=3,
                    project_decode=True,
                    projected_width=kv_width,
                )
            )
        self.assertEqual(causal_lm.get_aux_hidden_states_width(), kv_width)

        # Non-H gather routes through layer_boundary_ops.attn_tp_gather (not _final_read._gather).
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
        self.assertEqual(tuple(out.shape), (4, kv_width))
        self.assertEqual(final_read_calls, [])
        self.assertEqual(attn_tp_calls, [(4, kv_width)])

        # Empty batch returns (0, projected_width).
        out_empty = inner._finalize_projected_aux_hidden_states(
            torch.empty(0, 3 * hidden),
            forward_batch=SimpleNamespace(aux_hidden_states_buffer=None),
            gather=False,
        )
        self.assertEqual(tuple(out_empty.shape), (0, kv_width))

        # DFlashWorkerV2 selects Level 2 when lilicorr is None and falls back to Level 1 otherwise.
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
            return x[:, :hidden]

        def project_target_hidden_to_mla_kv(x):
            return x[:, :kv_width]

        fake_worker = SimpleNamespace(
            draft_model=SimpleNamespace(
                supports_pre_gather_target_hidden_projection=True,
                supports_pre_gather_mla_kv_projection=True,
                pre_gather_mla_kv_width=kv_width,
                project_target_hidden=project_target_hidden,
                project_target_hidden_to_mla_kv=project_target_hidden_to_mla_kv,
                num_context_features=3,
                fc_tp_columns=None,
            ),
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(model=_FakeTarget())
            ),
            _megakernel_aux=None,
            _target_tp_rank=0,
            _target_hidden_projection_enabled=False,
            _target_hidden_kv_preprojected=False,
            lilicorr=None,
            _mla_context_kv=lambda: None,
        )
        self.assertTrue(DFlashWorkerV2._configure_target_hidden_projection(fake_worker))
        self.assertTrue(fake_worker._target_hidden_kv_preprojected)
        self.assertEqual(
            registered, [("project_target_hidden_to_mla_kv", True, kv_width)]
        )

        # With lilicorr enabled, Level 2 declines and Level 1 is registered.
        registered.clear()
        fake_worker.lilicorr = object()
        self.assertTrue(DFlashWorkerV2._configure_target_hidden_projection(fake_worker))
        self.assertFalse(fake_worker._target_hidden_kv_preprojected)
        self.assertEqual(registered, [("project_target_hidden", True, None)])


if __name__ == "__main__":
    unittest.main()
