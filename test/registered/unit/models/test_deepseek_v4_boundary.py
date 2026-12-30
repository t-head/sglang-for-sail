"""mHC consumer ownership, replicated shared add, and source row contracts."""

import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.layers.layer_boundary.layout import Layout, SumGroup
from sglang.srt.layers.layer_boundary.row_transport import TransportRows
from sglang.srt.models import deepseek_v4_boundary as boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_common import moe_transport
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestHcConsumer(unittest.TestCase):
    def test_dspark_tap_hands_materialized_stream_to_next_layer(self):
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4

        class Layer(torch.nn.Module):
            engram = None
            boundary_mhc_fusions = False
            boundary_pre_from_prev = True
            hc_cfg = mhc.HcConfig(2, 4, 1e-5, 1e-6, 4, True, False)

            def __init__(self, value):
                super().__init__()
                self.value = value

            def forward(self, hidden_states, forward_batch, **kwargs):
                stream = residual_batch.stream_of(forward_batch)
                stream.check(hidden_states)
                update = boundary.HcUpdate(self, False)
                update.post = lambda value, state, **kw: mhc.HcState(
                    state.residual + value, torch.ones(3, 2)
                )
                return stream.record(torch.full((3, 2, 4), self.value), update)

        model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
        torch.nn.Module.__init__(model)
        model.layers = torch.nn.ModuleList([Layer(1.0), Layer(2.0)])
        model.start_layer, model.end_layer = 0, 2
        model.pp_group = SimpleNamespace(world_size=1)
        model.engram_hasher = model.late_layer_start = None
        model.engram_wkv_stream = None
        model.dspark_layers_to_capture = [1]
        positions = torch.arange(3)
        batch = SimpleNamespace(
            positions=positions,
            input_ids=positions,
            forward_mode=ForwardMode.EXTEND,
            residual_stream=None,
        )
        source = torch.arange(24.0).reshape(3, 2, 4)
        aux = AuxHiddenStatePacker(1)
        recorder = SimpleNamespace(with_current_layer=lambda _: nullcontext())
        with (
            patch.object(deepseek_v4, "_is_cuda", True),
            patch.object(deepseek_v4, "_is_hip", False),
            patch.object(deepseek_v4, "is_cp_active", return_value=False),
            patch.object(deepseek_v4, "check_cuda_graph_backend", return_value=False),
            patch.object(
                deepseek_v4,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
        ):
            output, pre, tail = model._forward_layers_hc_pre_from_prev(
                positions, source, batch, positions, positions, True, aux
            )
        torch.testing.assert_close(output, source + 3)
        torch.testing.assert_close(aux.finalize(), (source + 1).mean(1))
        torch.testing.assert_close(pre, torch.ones(3, 2))
        self.assertIsNone(tail)
        self.assertIsNone(batch.residual_stream)

    def test_engram_loop_fused_and_declined_branches(self):
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4

        T, HC, D = 3, 2, 4
        source = torch.arange(24.0).reshape(T, HC, D)
        v0, v1 = 1.0, 2.0
        fused_residual = source + 10.0
        engram_out = source + 7.0

        class Layer(torch.nn.Module):
            boundary_mhc_fusions = True
            boundary_pre_from_prev = True
            hc_cfg = mhc.HcConfig(HC, 4, 1e-5, 1e-6, D, True, False)

            def __init__(self, value, engram=None):
                super().__init__()
                self.value = value
                self.engram = engram
                self.seen = []

            def forward(self, hidden_states, forward_batch, **kwargs):
                stream = residual_batch.stream_of(forward_batch)
                stream.check(hidden_states)
                self.seen.append(hidden_states.residual.clone())
                update = boundary.HcUpdate(self, False)
                update.post = lambda value, state, **kw: mhc.HcState(
                    state.residual + value, torch.ones(T, HC)
                )
                return stream.record(torch.full((T, HC, D), self.value), update)

        for fused in (True, False):
            with self.subTest(fused=fused):
                engram = Mock(return_value=engram_out)
                engram.layer_hash_index = 0
                producer = Layer(v0)
                consumer = Layer(v1, engram=engram)
                model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
                torch.nn.Module.__init__(model)
                model.layers = torch.nn.ModuleList([producer, consumer])
                model.start_layer, model.end_layer = 0, 2
                model.pp_group = SimpleNamespace(world_size=1)
                model.hc_pre_from_prev_sublayer = True
                model.late_layer_start = None
                model.decoder_replay_tail = None
                model.engram_wkv_stream = None
                model.dspark_layers_to_capture = []
                model.engram_hasher = Mock(
                    return_value=torch.zeros(T, 2, dtype=torch.int64)
                )
                positions = torch.arange(T)
                batch = SimpleNamespace(
                    positions=positions,
                    input_ids=positions,
                    forward_mode=ForwardMode.EXTEND,
                    residual_stream=None,
                )
                recorder = SimpleNamespace(with_current_layer=lambda _: nullcontext())
                fused_state = mhc.HcState(fused_residual, torch.ones(T, HC))
                materialize = Mock(wraps=boundary.materialize)
                with (
                    patch.object(deepseek_v4, "_is_cuda", True),
                    patch.object(deepseek_v4, "_is_hip", False),
                    patch.object(deepseek_v4, "is_cp_active", return_value=False),
                    patch.object(
                        deepseek_v4, "is_in_breakable_cuda_graph", return_value=False
                    ),
                    patch.object(
                        deepseek_v4, "check_cuda_graph_backend", return_value=False
                    ),
                    patch.object(
                        deepseek_v4,
                        "get_global_expert_distribution_recorder",
                        return_value=recorder,
                    ),
                    patch.object(
                        boundary,
                        "materialize_engram",
                        return_value=fused_state if fused else None,
                    ),
                    patch.object(boundary, "materialize", materialize),
                    patch.object(boundary, "HcRead") as hc_read,
                ):
                    hc_read.return_value.bind.return_value.next_boundary = None
                    output, pre, tail = model._forward_layers_hc_pre_from_prev(
                        positions, source, batch, positions, positions, False, None
                    )
                want_residual = fused_residual if fused else engram_out
                torch.testing.assert_close(consumer.seen[0], want_residual)
                torch.testing.assert_close(output, want_residual + v1)
                torch.testing.assert_close(pre, torch.ones(T, HC))
                self.assertIsNone(tail)
                if fused:
                    materialize.assert_not_called()
                    engram.assert_not_called()
                else:
                    materialize.assert_called_once()
                    engram.assert_called_once()

    def test_replicated_shared_is_added_after_the_sum(self):
        routed = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
        other = torch.tensor([[-1.0, -0.5]], dtype=torch.bfloat16)
        shared = torch.tensor([[0.01, 0.003]], dtype=torch.bfloat16)
        pieces = SimpleNamespace(
            get_merged=lambda: routed, shared=shared, shared_is_replicated=True
        )
        with (
            patch(
                "sglang.srt.layers.moe.post_experts_all_reduce",
                side_effect=lambda x: x + other,
            ) as reduce,
            patch(
                "sglang.srt.layers.moe.utils.should_add_replicated_moe_output",
                return_value=True,
            ),
        ):
            output = boundary.MoeFinalize(pieces).complete()
        reduce.assert_called_once_with(routed)
        torch.testing.assert_close(output, (routed + other) + shared, atol=0, rtol=0)
        self.assertFalse(torch.equal(output, (routed + shared) + other))


class TestAttentionCompletion(unittest.TestCase):
    def test_projection_and_deferred_sum_preserve_full_precision_policy(self):
        from sglang.srt.layers import linear
        from sglang.srt.layers.moe import utils as moe_utils
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4
        from sglang.srt.runtime_context import get_forward

        group = SimpleNamespace(all_reduce=Mock(side_effect=lambda value: value * 2))
        parallel = SimpleNamespace(tp_size=4, tp_group=group, attn_tp_group=group)

        class Projection:
            tp_group = group
            input_is_parallel = True
            bias = None
            skip_bias_add = False
            reduce_results = False
            use_decode_attn_tp = False
            use_dp_attention_reduce = False
            parallel_group = "attn_tp"
            quant_method = SimpleNamespace(apply=lambda layer, value, bias: value + 1)

            def __call__(self, value, **kwargs):
                return linear.RowParallelLinear.forward(self, value, **kwargs)

        attention = deepseek_v4.MQALayer.__new__(deepseek_v4.MQALayer)
        torch.nn.Module.__init__(attention)
        attention.attn_tp_size = 2
        attention.wo_b = Projection()
        layer = SimpleNamespace(boundary_mhc_fusions=False)
        value = torch.arange(12.0).view(3, 4)
        rows = TransportRows(
            Layout(frozenset()),
            Layout(frozenset()),
            Layout(frozenset()),
            SumGroup.ATTN_TP,
        )
        for quant in (False, True):
            for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                batch = SimpleNamespace(forward_mode=mode)
                with (
                    self.subTest(quant=quant, mode=mode),
                    get_forward().scoped(sp_active=False),
                    patch.object(linear, "get_group_rank_size", return_value=(0, 2)),
                    patch.object(linear, "get_parallel", return_value=parallel),
                    patch.object(
                        linear,
                        "get_exec",
                        return_value=SimpleNamespace(
                            comm=SimpleNamespace(enable_quant_communications=quant)
                        ),
                    ),
                    patch.object(
                        linear,
                        "use_symmetric_memory",
                        side_effect=lambda *a, **k: nullcontext(),
                    ),
                    patch.object(linear, "is_allocation_symmetric", return_value=False),
                    patch.object(
                        linear, "should_skip_mlp_all_reduce", return_value=False
                    ),
                    patch.object(
                        linear,
                        "tensor_model_parallel_all_reduce",
                        side_effect=group.all_reduce,
                    ),
                    patch.object(
                        linear,
                        "tensor_model_parallel_quant_all_reduce",
                        side_effect=AssertionError("unexpected quantized sum"),
                    ),
                    patch.object(
                        moe_utils, "should_skip_mlp_all_reduce", return_value=False
                    ),
                    patch.object(deepseek_v4, "get_parallel", return_value=parallel),
                    patch.object(boundary, "_sum_group", return_value=group),
                    patch.object(
                        deepseek_v4, "attn_tp_all_reduce", side_effect=group.all_reduce
                    ),
                    patch.object(
                        boundary,
                        "get_cp_decode_attn_tp_ctx",
                        return_value=SimpleNamespace(use_decode_attn_tp=False),
                    ),
                ):
                    # The production projection never passes forward_batch to
                    # RowParallelLinear, so this flag does not quantize its sum.
                    with patch.object(deepseek_v4, "_is_cuda", False):
                        immediate = attention._project_wo_b(
                            value, defer_all_reduce=True
                        )
                    with patch.object(deepseek_v4, "_is_cuda", True):
                        deferred = attention._project_wo_b(value, defer_all_reduce=True)
                    transport = boundary.AttentionTransport(
                        layer, value, batch, None, rows
                    )
                    completed = transport.prepare_output(deferred).complete()
                torch.testing.assert_close(completed, immediate, atol=0, rtol=0)
                torch.testing.assert_close(completed, (value + 1) * 2, atol=0, rtol=0)


class TestMoeSourceRows(unittest.TestCase):
    def test_cp_operand_is_released_before_return_and_v41_uses_contiguous_rows(self):
        from sglang.srt.layers.layer_boundary.layout import TokenAxis

        layer = SimpleNamespace(
            boundary_mhc_fusions=False,
            boundary_pre_from_prev=False,
            mlp=SimpleNamespace(),
        )
        rows = TransportRows(
            Layout.sharded_over(TokenAxis.ATTN_CP, axis_sizes={TokenAxis.ATTN_CP: 2}),
            Layout.sharded_over(axis_sizes={TokenAxis.ATTN_CP: 2}),
            Layout.sharded_over(TokenAxis.ATTN_CP, axis_sizes={TokenAxis.ATTN_CP: 2}),
            SumGroup.MOE_OUTPUT,
        )
        backend = SimpleNamespace(is_none=lambda: True)
        group = SimpleNamespace(all_reduce=lambda value: value * 2)
        parallel = SimpleNamespace(attn_cp_size=2, attn_cp_rank=1, tp_group=group)
        batch = SimpleNamespace(dp_padding_mode=None)
        with (
            patch.object(moe_transport, "get_moe_a2a_backend", return_value=backend),
            patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
            patch.object(moe_transport, "get_parallel", return_value=parallel),
            patch.object(
                moe_transport,
                "attn_cp_interleave_gather",
                side_effect=lambda value: torch.cat((value, value)),
            ),
            patch.object(
                moe_transport,
                "attn_cp_interleave_reduce_scatter",
                side_effect=lambda value: value[1::2] * 2,
            ) as interleave,
        ):
            for kind in ("deepseek_v4", "deepseek_v41"):
                layer.config = SimpleNamespace(model_type=kind)
                call = boundary.MoeTransport(
                    layer, torch.ones(2, 3), batch, boundary.LayerCall(), rows
                )
                reference = weakref.ref(call.input)
                value = torch.arange(12.0).reshape(4, 3)
                output = call.prepare_output(value)
                self.assertIsNone(reference())
                result = call.return_output(output)
                expected = value[1::2] if kind == "deepseek_v4" else value[2:]
                torch.testing.assert_close(result, expected * 2)
                call.release()
        interleave.assert_called_once()

    def test_a2a_output_finalizes_locally_only_after_its_combine_summed(self):
        from sglang.srt.layers.layer_boundary.layout import TokenAxis
        from sglang.srt.layers.moe import utils as moe_utils
        from sglang.srt.layers.moe.utils import MoeA2ABackend
        from sglang.srt.models.deepseek_v2 import MergedMoEOutput

        layer = SimpleNamespace(
            boundary_mhc_fusions=False,
            boundary_pre_from_prev=False,
            mlp=SimpleNamespace(),
            config=SimpleNamespace(model_type="deepseek_v4"),
        )
        local = Layout.sharded_over(
            TokenAxis.ATTN_DP, axis_sizes={TokenAxis.ATTN_DP: 2}
        )
        rows = TransportRows(local, local, local, None)
        shared = torch.full((2, 3), 0.5)
        # A rank other than TP rank 0 adds the replicated shared output only
        # when no later sum would count it again.
        parallel = SimpleNamespace(dwdp_size=1, tp_size=2, tp_rank=1)
        batch = SimpleNamespace(dp_padding_mode=None)
        for backend in (MoeA2ABackend.FLASHINFER_MEGAMOE, MoeA2ABackend.MEGAMOE):
            # The local finalize adds the shared output into routed in place.
            routed = torch.arange(6.0).reshape(2, 3)
            expected = routed + shared
            # flashinfer hands back an already-merged output; the DeepGEMM
            # fallback hands back raw pieces that still owe their expert sum.
            pieces = (
                MergedMoEOutput(routed, shared, None, 1.0, True)
                if backend.is_flashinfer_megamoe()
                else boundary.MoEOutput(routed, shared, None, 1.0, True)
            )
            with (
                self.subTest(backend=backend.value),
                patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
                patch.object(
                    moe_transport, "get_moe_a2a_backend", return_value=backend
                ),
                patch.object(moe_utils, "get_moe_a2a_backend", return_value=backend),
                patch.object(moe_utils, "get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.layers.moe.post_experts_all_reduce",
                    side_effect=AssertionError("an a2a output takes no TP sum"),
                ),
            ):
                call = boundary.MoeTransport(
                    layer, torch.ones(2, 3), batch, boundary.LayerCall(), rows
                )
                output = call.prepare_output(pieces)
                if backend.is_flashinfer_megamoe():
                    torch.testing.assert_close(output, expected, atol=0, rtol=0)
                else:
                    # The DeepGEMM fallback leaves expert sums that no declared
                    # group completes, so the transport must still reject it.
                    self.assertIsInstance(output, boundary.MoeFinalize)
                    self.assertIs(output.completion_group, SumGroup.MOE_OUTPUT)
                call.release()


class TestMoeSharedDefer(CustomTestCase):
    def _setup(self, *, allow=True, fusions=True):
        from sglang.srt.layers.layer_boundary.layout import TokenAxis

        layer = SimpleNamespace(
            boundary_mhc_fusions=fusions,
            boundary_pre_from_prev=True,
            _can_fuse_ffn_mhc=False,
            mlp=SimpleNamespace(),
            config=SimpleNamespace(model_type="deepseek_v41"),
        )
        local = Layout.sharded_over(
            TokenAxis.ATTN_DP, axis_sizes={TokenAxis.ATTN_DP: 2}
        )
        rows = TransportRows(local, local, local, None)
        batch = SimpleNamespace(dp_padding_mode=None)
        call = boundary.LayerCall(allow_cross_layer_fusion=allow)
        return layer, rows, batch, call

    def test_merged_output_defers_shared_add_to_boundary(self):
        from sglang.srt.layers.moe.mega_moe import DeferredSharedOutput
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        layer, rows, batch, call = self._setup()
        backend = MoeA2ABackend.MEGAMOE
        routed = torch.arange(6.0).reshape(2, 3)
        shared = torch.full((2, 3), 0.5)
        original = routed.clone()
        with (
            patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
            patch.object(moe_transport, "get_moe_a2a_backend", return_value=backend),
        ):
            transport = boundary.MoeTransport(
                layer, torch.ones(2, 3), batch, call, rows
            )
            self.assertTrue(transport._defer_shared_add)
            merged = DeferredSharedOutput(routed, shared)
            prepared = transport.prepare_output(merged)
            # The deferred add rides the boundary seam: rows stay untouched.
            self.assertIs(prepared, merged)
            torch.testing.assert_close(routed, original, atol=0, rtol=0)
            returned = transport.return_output(prepared)
            self.assertIs(returned, merged)
            transport.release()

    def test_merged_output_restored_when_ineligible(self):
        from sglang.srt.layers.moe.mega_moe import DeferredSharedOutput
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        backend = MoeA2ABackend.MEGAMOE
        for allow, fusions in ((False, True), (True, False)):
            with self.subTest(allow=allow, fusions=fusions):
                layer, rows, batch, call = self._setup(allow=allow, fusions=fusions)
                routed = torch.arange(6.0).reshape(2, 3)
                shared = torch.full((2, 3), 0.5)
                expected = routed + shared
                with (
                    patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
                    patch.object(
                        moe_transport, "get_moe_a2a_backend", return_value=backend
                    ),
                ):
                    transport = boundary.MoeTransport(
                        layer, torch.ones(2, 3), batch, call, rows
                    )
                    self.assertFalse(transport._defer_shared_add)
                    prepared = transport.prepare_output(
                        DeferredSharedOutput(routed, shared)
                    )
                    # No seam owns the add: restore a plain tensor, added once.
                    self.assertIsInstance(prepared, torch.Tensor)
                    torch.testing.assert_close(prepared, expected, atol=0, rtol=0)
                    # These rows are not a registered pending value yet, so the
                    # restore adds in place instead of allocating a temporary.
                    self.assertIs(prepared, routed)
                    torch.testing.assert_close(routed, expected, atol=0, rtol=0)
                    returned = transport.return_output(prepared)
                    torch.testing.assert_close(returned, expected, atol=0, rtol=0)
                    transport.release()

    def test_cp_identity_transport_defers_shared_add(self):
        # Regression: an identity CP transport moves no rows and runs no
        # collective, so the replicated shared add still rides the boundary seam.
        # mlp_reduce_scatter is True under CP and must not veto it.
        from sglang.srt.layers.layer_boundary.layout import TokenAxis
        from sglang.srt.layers.moe.mega_moe import DeferredSharedOutput
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        backend = MoeA2ABackend.MEGAMOE
        cp = Layout.sharded_over(TokenAxis.ATTN_CP, axis_sizes={TokenAxis.ATTN_CP: 8})
        for mega_cp_prefill in (True, False):
            with self.subTest(mega_cp_prefill=mega_cp_prefill):
                layer, _, batch, call = self._setup()
                rows = TransportRows(cp, cp, cp, None)
                routed = torch.arange(6.0).reshape(2, 3)
                shared = torch.full((2, 3), 0.5)
                original = routed.clone()
                expected = routed + shared
                with (
                    patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
                    patch.object(
                        moe_transport, "get_moe_a2a_backend", return_value=backend
                    ),
                    patch.object(
                        boundary.mhc,
                        "_mega_mhc_cp_prefill_batch",
                        return_value=mega_cp_prefill,
                    ),
                ):
                    transport = boundary.MoeTransport(
                        layer, torch.ones(2, 3), batch, call, rows
                    )
                    self.assertTrue(transport._use_cp)
                    self.assertTrue(transport.mlp_reduce_scatter)
                    self.assertFalse(transport._use_tp_moe_gather)
                    self.assertFalse(transport._use_tp_attn_a2a_scatter)
                    merged = DeferredSharedOutput(routed, shared)
                    prepared = transport.prepare_output(merged)
                    if mega_cp_prefill:
                        self.assertTrue(transport._defer_shared_add)
                        self.assertIs(prepared, merged)
                        torch.testing.assert_close(routed, original, atol=0, rtol=0)
                        self.assertIs(transport.return_output(prepared), merged)
                    else:
                        # MegaMHC will not run on this CP batch, so no seam owns
                        # the add: restore a plain tensor in place, added once.
                        self.assertFalse(transport._defer_shared_add)
                        self.assertIs(prepared, routed)
                        torch.testing.assert_close(prepared, expected, atol=0, rtol=0)
                        # Identity transport: the rows pass through untouched by
                        # any collective on the way out.
                        self.assertIs(transport.return_output(prepared), prepared)
                    transport.release()

    def test_merged_moe_output_under_megamoe_keeps_completion_path(self):
        # Regression (High #1): the dual-stream MergedMoEOutput fallback must not
        # be mistaken for a deferred shared add even under MEGAMOE; it keeps the
        # original MoEOutput completion semantics.
        from sglang.srt.layers.moe import utils as moe_utils
        from sglang.srt.layers.moe.utils import MoeA2ABackend
        from sglang.srt.models.deepseek_v2 import MergedMoEOutput

        layer, rows, batch, call = self._setup()
        backend = MoeA2ABackend.MEGAMOE
        routed = torch.arange(6.0).reshape(2, 3)
        shared = torch.full((2, 3), 0.5)
        original = routed.clone()
        experts = SimpleNamespace(quant_method=object())
        with (
            patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
            patch.object(moe_transport, "get_moe_a2a_backend", return_value=backend),
            patch.object(moe_utils, "get_moe_a2a_backend", return_value=backend),
            patch.object(
                moe_utils, "get_parallel", return_value=SimpleNamespace(dwdp_size=1)
            ),
            patch.object(
                moe_utils,
                "should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            ),
        ):
            transport = boundary.MoeTransport(
                layer, torch.ones(2, 3), batch, call, rows
            )
            self.assertTrue(transport._defer_shared_add)
            pieces = MergedMoEOutput(routed, shared, experts, 1.0, True)
            prepared = transport.prepare_output(pieces)
            # Not intercepted as deferred: it takes the MoEOutput completion path
            # and the routed rows are not pre-added with the shared output.
            self.assertNotIsInstance(prepared, boundary.DeferredSharedOutput)
            self.assertIsInstance(prepared, boundary.MoeFinalize)
            torch.testing.assert_close(routed, original, atol=0, rtol=0)
            transport.release()


class TestHcUpdateSharedRouting(CustomTestCase):
    def _layer_state(self):
        layer = SimpleNamespace(
            boundary_pre_from_prev=True,
            ffn_hc=SimpleNamespace(cfg=mhc.HcConfig(2, 4, 1e-5, 1e-6, 8, True, False)),
            mlp=SimpleNamespace(tp_size=1),
        )
        residual = torch.randn(3, 2, 8, dtype=torch.bfloat16)
        state = SimpleNamespace(
            streams=residual,
            stats=None,
            stats_stream=None,
            call=boundary.LayerCall(),
            batch=None,
        )
        return layer, state, residual

    def test_post_unpacks_mega_merged_but_passes_tp_pieces_through(self):
        from sglang.srt.layers.moe.mega_moe import DeferredSharedOutput
        from sglang.srt.layers.moe.utils import MoeA2ABackend
        from sglang.srt.models.deepseek_v2 import MergedMoEOutput

        y = torch.randn(3, 8, dtype=torch.bfloat16)
        shared = torch.randn(3, 8, dtype=torch.bfloat16)
        experts = SimpleNamespace(quant_method=object())
        cases = [
            (
                MoeA2ABackend.MEGAMOE,
                DeferredSharedOutput(y, shared),
                "unpack",
            ),
            (
                MoeA2ABackend.NONE,
                boundary.MoEOutput(y, shared, experts, 1.0, True),
                "pass",
            ),
            (
                MoeA2ABackend.FLASHINFER_MEGAMOE,
                MergedMoEOutput(y, shared, None, 1.0, True),
                "pass",
            ),
        ]
        for backend, pieces, mode in cases:
            with self.subTest(backend=backend.value):
                layer, state, residual = self._layer_state()
                update = boundary.HcUpdate(layer, False)
                with (
                    patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
                    patch.object(boundary.mhc, "run_moe_post") as run,
                ):
                    update.post(pieces, state, next=None)
                args, kwargs = run.call_args
                if mode == "unpack":
                    self.assertIs(args[1], y)
                    self.assertIs(kwargs["shared"], shared)
                else:
                    # TP / flashinfer pieces keep their reduction path intact.
                    self.assertIs(args[1], pieces)
                    self.assertIsNone(kwargs["shared"])

    def test_tp_moe_output_keeps_post_experts_all_reduce(self):
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        y = torch.randn(3, 8, dtype=torch.bfloat16)
        shared = torch.randn(3, 8, dtype=torch.bfloat16)
        other = torch.randn(3, 8, dtype=torch.bfloat16)
        experts = SimpleNamespace(quant_method=object())
        triplet = (torch.rand(3, 2), torch.rand(3, 2), torch.rand(3, 2, 2))
        layer, state, residual = self._layer_state()
        update = boundary.HcUpdate(layer, False)
        captured = {}

        def fake_post_fusion(hc, out, res, coeff, nxt, batch, shared=None):
            captured["out"], captured["shared"] = out, shared
            return mhc.HcState(res, torch.ones(3, 2))

        with (
            patch.object(
                boundary, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
            ),
            patch(
                "sglang.srt.layers.moe.post_experts_all_reduce",
                side_effect=lambda x: x + other,
            ) as reduce,
            patch(
                "sglang.srt.layers.moe.utils.should_add_replicated_moe_output",
                return_value=True,
            ),
            patch.object(boundary.mhc, "_compute_triplet", return_value=triplet),
            patch.object(boundary.mhc, "_post_fusion", side_effect=fake_post_fusion),
        ):
            update.post(
                boundary.MoEOutput(y, shared, experts, 1.0, True), state, next=None
            )
        reduce.assert_called_once()
        self.assertIsNone(captured["shared"])
        torch.testing.assert_close(
            captured["out"], (y + other) + shared, atol=0, rtol=0
        )


class TestEngramMaterialize(unittest.TestCase):
    T, HC, D = 5, 2, 8

    def _make_case(
        self, *, attention=False, value_kind="tensor", shared=None, owed=False
    ):
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream

        batch = SimpleNamespace(forward_batch_id=1)
        layer = SimpleNamespace(
            boundary_pre_from_prev=True,
            boundary_mhc_fusions=True,
            ffn_hc=SimpleNamespace(
                cfg=mhc.HcConfig(self.HC, 4, 1e-5, 1e-6, self.D, True, False)
            ),
        )
        update = boundary.HcUpdate(layer, attention)
        residual = torch.randn(self.T, self.HC, self.D, dtype=torch.bfloat16)
        y = torch.randn(self.T, self.D, dtype=torch.bfloat16)
        state = SimpleNamespace(
            streams=residual, stats=None, stats_stream=None, batch=batch
        )
        stream = ResidualStream(state)
        batch.residual_stream = stream
        value = (
            y
            if value_kind == "tensor"
            else boundary.DeferredSharedOutput(y, shared)
            if value_kind == "merged"
            else boundary.MoEOutput(y, shared, None, 1.0, False)
        )
        hidden = (
            stream.record(value, update, declared_sum=SumGroup.MOE_OUTPUT)
            if owed
            else stream.record(value, update)
        )
        return SimpleNamespace(
            batch=batch,
            stream=stream,
            state=state,
            residual=residual,
            y=y,
            value=value,
            hidden=hidden,
            pending=stream.pending,
        )

    def test_second_engram_prefetched_shared_pair(self):
        from sglang.kernels.ops.embeddings import engram_gate

        for enabled, prefetched, eligible in (
            (False, True, True),
            (True, False, True),
            (True, True, False),
            (True, True, True),
        ):
            with self.subTest(
                enabled=enabled, prefetched=prefetched, eligible=eligible
            ):
                shared = torch.full((self.T, self.D), 0.5, dtype=torch.bfloat16)
                case = self._make_case(value_kind="merged", shared=shared)
                pair = case.value
                kv = object() if prefetched else None
                engram = Mock(
                    q_weight=torch.ones(self.HC, self.D, dtype=torch.bfloat16),
                    k_weight=torch.ones(self.HC, self.D, dtype=torch.bfloat16),
                    image_token_id=None,
                    return_value=case.residual,
                )
                pre, post, comb = object(), object(), object()
                with (
                    patch.object(
                        boundary,
                        "get_moe_a2a_backend",
                        return_value=SimpleNamespace(is_megamoe=lambda: True),
                    ),
                    patch.object(
                        engram_gate, "engram_post_gate_available", return_value=True
                    ) as upstream_gate,
                    patch.object(
                        engram_gate,
                        "can_fuse_second_engram_post_gate",
                        return_value=eligible,
                    ) as prefetched_gate,
                    patch.object(
                        mhc, "_compute_triplet", return_value=(pre, post, comb)
                    ) as triplet,
                ):
                    result = boundary.materialize_engram(
                        case.hidden,
                        case.batch,
                        engram=engram,
                        hash_ids=None,
                        input_ids=None,
                        prepared_kv=kv,
                        allow_shared_post=enabled,
                    )
                if prefetched and not (enabled and eligible):
                    self.assertIsNone(result)
                    self.assertIs(case.stream.pending, case.pending)
                    self.assertIs(case.pending.value, pair)
                    triplet.assert_not_called()
                    engram.assert_not_called()
                    continue
                engram.assert_called_once()
                self.assertIs(engram.call_args.kwargs.get("prepared_kv"), kv)
                if prefetched:
                    prefetched_gate.assert_called_once()
                    upstream_gate.assert_not_called()
                else:
                    upstream_gate.assert_called_once()
                    prefetched_gate.assert_not_called()
                actual = engram.call_args.kwargs["post_fusion"]
                for got, expected in zip(
                    actual, (case.y, shared, post, comb), strict=True
                ):
                    self.assertIs(got, expected)
                self.assertIs(result.pre, pre)
                self.assertIsNone(case.stream.pending)
                self.assertIsNone(case.pending.value)

    def test_fuses_pending_ffn_post_once(self):
        pre = torch.randn(self.T, self.HC, dtype=torch.float32)
        post_mix = torch.rand(self.T, self.HC, dtype=torch.float32)
        comb = torch.rand(self.T, self.HC, self.HC, dtype=torch.float32)
        triplet = (pre, post_mix, comb)
        hash_ids = torch.zeros(self.T, dtype=torch.int64)
        input_ids = torch.arange(self.T, dtype=torch.int32)
        case = self._make_case()
        new_residual = torch.randn(self.T, self.HC, self.D, dtype=torch.bfloat16)
        calls = []

        def engram(
            residual,
            hash_ids_in,
            batch,
            *,
            input_ids,
            cp_all_tokens=False,
            post_fusion=None,
        ):
            calls.append(
                (
                    residual,
                    hash_ids_in,
                    batch,
                    input_ids,
                    cp_all_tokens,
                    post_fusion,
                )
            )
            return new_residual

        engram.q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        engram.k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)

        with (
            patch(
                "sglang.kernels.ops.embeddings.engram_gate.engram_post_gate_available",
                return_value=True,
            ),
            patch.object(boundary.mhc, "_compute_triplet", return_value=triplet),
        ):
            result = boundary.materialize_engram(
                case.hidden,
                case.batch,
                engram=engram,
                hash_ids=hash_ids,
                input_ids=input_ids,
            )
        self.assertEqual(len(calls), 1)
        residual, got_hash_ids, batch, ids, cp, fusion = calls[0]
        self.assertIs(residual, case.residual)
        self.assertIs(got_hash_ids, hash_ids)
        self.assertIs(batch, case.batch)
        self.assertIs(ids, input_ids)
        self.assertFalse(cp)
        self.assertEqual(len(fusion), 4)
        self.assertIs(fusion[0], case.y)
        self.assertIsNone(fusion[1])
        self.assertIs(fusion[2], post_mix)
        self.assertIs(fusion[3], comb)
        self.assertIsInstance(result, mhc.HcState)
        self.assertIs(result.residual, new_residual)
        self.assertIs(result.pre, pre)
        self.assertIs(case.stream.residual, result)
        self.assertIsNone(case.stream.pending)
        # The consumed contribution released its tensors.
        self.assertIsNone(case.pending.value)
        self.assertIsNone(case.pending.update)

    def test_merged_shared_fuses_into_engram_gate_once(self):
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        shared = torch.randn(self.T, self.D, dtype=torch.bfloat16)
        case = self._make_case(value_kind="merged", shared=shared)
        original_y = case.y.clone()
        pre = torch.randn(self.T, self.HC, dtype=torch.float32)
        post_mix = torch.rand(self.T, self.HC, dtype=torch.float32)
        comb = torch.rand(self.T, self.HC, self.HC, dtype=torch.float32)
        triplet = (pre, post_mix, comb)
        new_residual = torch.randn(self.T, self.HC, self.D, dtype=torch.bfloat16)
        calls = []

        def engram(
            residual,
            hash_ids_in,
            batch,
            *,
            input_ids,
            cp_all_tokens=False,
            post_fusion=None,
        ):
            calls.append(post_fusion)
            return new_residual

        engram.q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        engram.k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        available = Mock(return_value=True)
        with (
            patch.object(
                boundary, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
            patch(
                "sglang.kernels.ops.embeddings.engram_gate.engram_post_gate_available",
                available,
            ),
            patch.object(boundary.mhc, "_compute_triplet", return_value=triplet),
        ):
            result = boundary.materialize_engram(
                case.hidden,
                case.batch,
                engram=engram,
                hash_ids=torch.zeros(self.T, dtype=torch.int64),
                input_ids=torch.arange(self.T, dtype=torch.int32),
            )
        self.assertIsInstance(result, mhc.HcState)
        self.assertEqual(len(calls), 1)
        fusion = calls[0]
        # The fused gate natively adds shared with the same bf16 rounding as an
        # explicit add, so both original tensors enter it untouched: no pre-add,
        # no allocation, and the pending routed rows stay clean for a re-read.
        self.assertIs(fusion[0], case.y)
        self.assertIs(fusion[1], shared)
        self.assertIs(fusion[2], post_mix)
        self.assertIs(fusion[3], comb)
        torch.testing.assert_close(case.y, original_y, atol=0, rtol=0)
        # The eligibility probe validates the same shared tensor it will receive.
        available.assert_called_once()
        self.assertIs(available.call_args.args[1], case.y)
        self.assertIs(available.call_args.args[2], shared)
        self.assertIs(result.residual, new_residual)
        self.assertIs(result.pre, pre)
        self.assertIs(case.stream.residual, result)
        self.assertIsNone(case.stream.pending)

    def test_merged_shared_decline_leaves_y_for_single_regular_add(self):
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        shared = torch.randn(self.T, self.D, dtype=torch.bfloat16)
        case = self._make_case(value_kind="merged", shared=shared)
        case.state.call = boundary.LayerCall()
        case.pending.update.layer.mlp = SimpleNamespace(tp_size=1)
        original_y = case.y.clone()
        engram = Mock(side_effect=AssertionError("engram must not run"))
        engram.q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        engram.k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        triplet = (
            torch.rand(self.T, self.HC),
            torch.rand(self.T, self.HC),
            torch.rand(self.T, self.HC, self.HC),
        )
        # A non-mega backend never owns the deferred add: decline, y untouched.
        with (
            patch.object(
                boundary, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
            ),
            patch(
                "sglang.kernels.ops.embeddings.engram_gate.engram_post_gate_available",
                return_value=True,
            ),
        ):
            self.assertIsNone(
                boundary.materialize_engram(
                    case.hidden,
                    case.batch,
                    engram=engram,
                    hash_ids=torch.zeros(self.T, dtype=torch.int64),
                    input_ids=torch.arange(self.T, dtype=torch.int32),
                )
            )
        torch.testing.assert_close(case.y, original_y, atol=0, rtol=0)
        # Gate unavailable: decline before the add, leaving y and pending intact.
        with (
            patch.object(
                boundary, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
            patch(
                "sglang.kernels.ops.embeddings.engram_gate.engram_post_gate_available",
                return_value=False,
            ),
            patch.object(boundary.mhc, "_compute_triplet") as compute,
        ):
            result = boundary.materialize_engram(
                case.hidden,
                case.batch,
                engram=engram,
                hash_ids=torch.zeros(self.T, dtype=torch.int64),
                input_ids=torch.arange(self.T, dtype=torch.int32),
            )
        self.assertIsNone(result)
        engram.assert_not_called()
        compute.assert_not_called()
        torch.testing.assert_close(case.y, original_y, atol=0, rtol=0)
        self.assertIs(case.stream.pending, case.pending)
        self.assertIs(case.pending.value, case.value)
        # The regular materialize() path now owns the single shared add: it hands
        # the untouched routed rows plus the shared kwarg to the mHC post.
        captured = {}

        def fake_post_fusion(hc, out, res, coeff, nxt, batch, shared=None):
            captured["out"], captured["shared"] = out, shared
            return mhc.HcState(res, torch.ones(self.T, self.HC))

        with (
            patch.object(
                boundary, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
            patch(
                "sglang.srt.layers.moe.post_experts_all_reduce",
                side_effect=AssertionError("a mega output takes no TP sum"),
            ),
            patch.object(boundary.mhc, "_compute_triplet", return_value=triplet),
            patch.object(boundary.mhc, "_post_fusion", side_effect=fake_post_fusion),
        ):
            boundary.materialize(case.hidden, case.batch, next=None)
        self.assertIs(captured["out"], case.y)
        self.assertIs(captured["shared"], shared)
        torch.testing.assert_close(case.y, original_y, atol=0, rtol=0)

    def test_consume_false_then_true_adds_shared_once(self):
        # Regression (High #2): a consume=False read must not mutate the pending
        # routed rows, so a following consume=True read adds shared exactly once
        # rather than double-adding into an already-polluted routed tensor.
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        shared = torch.randn(self.T, self.D, dtype=torch.bfloat16)
        case = self._make_case(value_kind="merged", shared=shared)
        case.state.call = boundary.LayerCall()
        case.pending.update.layer.mlp = SimpleNamespace(tp_size=1)
        original_y = case.y.clone()
        triplet = (
            torch.rand(self.T, self.HC),
            torch.rand(self.T, self.HC),
            torch.rand(self.T, self.HC, self.HC),
        )
        seen = []
        sentinel = torch.randn(self.T, self.HC, self.D, dtype=torch.bfloat16)

        def fake_post(cfg, y, residual, post_mix, comb):
            seen.append(y.clone())
            return sentinel

        with (
            patch.object(
                boundary, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
            patch.object(boundary.mhc, "_compute_triplet", return_value=triplet),
            patch.object(boundary.mhc, "post", side_effect=fake_post),
        ):
            first = boundary.materialize(
                case.hidden, case.batch, consume=False, next=None
            )
            # The closed-seam fallback hands post routed+shared exactly once ...
            torch.testing.assert_close(seen[-1], original_y + shared, atol=0, rtol=0)
            # ... non-inplace, so the pending routed rows stay pristine for re-read.
            torch.testing.assert_close(
                case.pending.value.routed, original_y, atol=0, rtol=0
            )
            self.assertIs(case.stream.pending, case.pending)
            second = boundary.materialize(
                case.hidden, case.batch, consume=True, next=None
            )
        # The second read adds shared once again, never twice.
        self.assertEqual(len(seen), 2)
        torch.testing.assert_close(seen[-1], original_y + shared, atol=0, rtol=0)
        torch.testing.assert_close(case.y, original_y, atol=0, rtol=0)
        self.assertIsNone(case.stream.pending)
        self.assertIs(first.residual, sentinel)
        self.assertIs(second.residual, sentinel)

    def test_rejections_keep_pending_for_regular_path(self):
        from sglang.kernels.ops.embeddings import engram_gate
        from sglang.srt.environ import envs

        engram = Mock(side_effect=AssertionError("engram must not run"))
        engram.q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        engram.k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        hash_ids = torch.zeros(self.T, dtype=torch.int64)
        input_ids = torch.arange(self.T, dtype=torch.int32)
        triplet = (
            torch.rand(self.T, self.HC),
            torch.rand(self.T, self.HC),
            torch.rand(self.T, self.HC, self.HC),
        )
        cases = (
            ("attention", dict(attention=True), True),
            ("owed", dict(owed=True), True),
            ("kernel_unavailable", dict(), False),
            # Raw MoE pieces still owe scaling/reduction/shared work.
            ("raw_moe_output", dict(value_kind="output"), True),
            (
                "raw_moe_output_shared",
                dict(
                    value_kind="output",
                    shared=torch.randn(self.T, self.D, dtype=torch.bfloat16),
                ),
                True,
            ),
        )
        for name, kwargs, available in cases:
            with self.subTest(case=name):
                case = self._make_case(**kwargs)
                compute = Mock(return_value=triplet)
                with (
                    patch.object(
                        engram_gate,
                        "engram_post_gate_available",
                        return_value=available,
                    ),
                    patch.object(boundary.mhc, "_compute_triplet", compute),
                ):
                    result = boundary.materialize_engram(
                        case.hidden,
                        case.batch,
                        engram=engram,
                        hash_ids=hash_ids,
                        input_ids=input_ids,
                    )
                self.assertIsNone(result)
                engram.assert_not_called()
                compute.assert_not_called()
                self.assertIs(case.stream.pending, case.pending)
                self.assertIs(case.stream.residual, case.state)
                self.assertIs(case.pending.value, case.value)
                self.assertEqual(case.pending.owed is not None, name == "owed")

        # FP32, strided, or misaligned gate weights would force the fused op
        # into its eager post fallback, so fusion must decline them and keep
        # the regular optimized mHC post path.
        good = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        unaligned = torch.empty(self.HC * self.D + 8, dtype=torch.bfloat16)[
            1 : 1 + self.HC * self.D
        ].view(self.HC, self.D)
        bad_weights = (
            ("fp32", torch.ones(self.HC, self.D, dtype=torch.float32)),
            ("strided", torch.ones(self.D, self.HC, dtype=torch.bfloat16).t()),
            ("unaligned", unaligned),
        )
        for attr in ("q_weight", "k_weight"):
            for kind, weight in bad_weights:
                with self.subTest(case=f"{kind}_{attr}"):
                    case = self._make_case()
                    setattr(engram, attr, weight)
                    compute = Mock(return_value=triplet)
                    with (
                        patch.object(
                            engram_gate,
                            "engram_post_gate_available",
                            return_value=True,
                        ),
                        patch.object(boundary.mhc, "_compute_triplet", compute),
                    ):
                        result = boundary.materialize_engram(
                            case.hidden,
                            case.batch,
                            engram=engram,
                            hash_ids=hash_ids,
                            input_ids=input_ids,
                        )
                    self.assertIsNone(result)
                    engram.assert_not_called()
                    compute.assert_not_called()
                    self.assertIs(case.stream.pending, case.pending)
                    self.assertIs(case.stream.residual, case.state)
                    self.assertIs(case.pending.value, case.y)
                    setattr(engram, attr, good)

        case = self._make_case()
        compute = Mock(return_value=triplet)
        with (
            patch.object(engram_gate, "is_sail", return_value=True),
            patch.object(engram_gate, "get_device_sm", return_value=89),
            patch.object(
                engram_gate,
                "current_arch",
                return_value=SimpleNamespace(smem_per_block_optin=240 * 1024),
            ),
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(boundary.mhc, "_compute_triplet", compute),
        ):
            with envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(True):
                self.assertTrue(
                    engram_gate.engram_post_gate_available(case.residual, case.y, None)
                )
            with envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(False):
                self.assertFalse(
                    engram_gate.engram_post_gate_available(case.residual, case.y, None)
                )
                result = boundary.materialize_engram(
                    case.hidden,
                    case.batch,
                    engram=engram,
                    hash_ids=hash_ids,
                    input_ids=input_ids,
                )
        self.assertIsNone(result)
        engram.assert_not_called()
        compute.assert_not_called()
        self.assertIs(case.stream.pending, case.pending)
        self.assertIs(case.stream.residual, case.state)
        self.assertIs(case.pending.value, case.y)

    def test_availability_respects_device_smem_cap(self):
        from sglang.kernels.ops.embeddings import engram_gate
        from sglang.srt.environ import envs

        x = torch.randn(2, 4, 5120, dtype=torch.bfloat16)
        y = torch.randn(2, 5120, dtype=torch.bfloat16)
        with (
            patch.object(engram_gate, "is_sail", return_value=True),
            patch.object(engram_gate, "get_device_sm", return_value=89),
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(True),
        ):
            # ~41 KiB of dynamic shared memory for this shape.
            for optin_bytes, expected in (
                (240 * 1024, True),
                (32 * 1024, False),
                (1024 * 1024, True),
            ):
                with self.subTest(optin_bytes=optin_bytes):
                    with patch.object(
                        engram_gate,
                        "current_arch",
                        return_value=SimpleNamespace(smem_per_block_optin=optin_bytes),
                    ):
                        self.assertEqual(
                            engram_gate.engram_post_gate_available(x, y, None),
                            expected,
                        )
                        self.assertEqual(
                            engram_gate._engram_gate_sail_available(x, 4, 5120),
                            expected,
                        )
            # The estimate stays clamped at 240 KiB even on a device that
            # reports a larger opt-in limit.
            big_x = torch.randn(2, 8, 15360, dtype=torch.bfloat16)
            big_y = torch.randn(2, 15360, dtype=torch.bfloat16)
            with patch.object(
                engram_gate,
                "current_arch",
                return_value=SimpleNamespace(smem_per_block_optin=1024 * 1024),
            ):
                self.assertFalse(
                    engram_gate.engram_post_gate_available(big_x, big_y, None)
                )
                self.assertFalse(
                    engram_gate._engram_gate_sail_available(big_x, 8, 15360)
                )

    def test_compile_never_reads_tensor_pointers(self):
        from sglang.kernels.ops.embeddings import engram_gate
        from sglang.srt.environ import envs

        x = torch.randn(self.T, self.HC, self.D, dtype=torch.bfloat16)
        y = torch.randn(self.T, self.D, dtype=torch.bfloat16)
        kv = torch.randn(self.T, (self.HC + 1) * self.D, dtype=torch.bfloat16)
        q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        post_mix = torch.rand(self.T, self.HC)
        comb = torch.rand(self.T, self.HC, self.HC)
        case = self._make_case()
        engram = Mock(return_value=torch.randn_like(case.residual))
        engram.q_weight = q_weight
        engram.k_weight = k_weight
        kernel = MagicMock()
        with (
            patch.object(torch.compiler, "is_compiling", return_value=True),
            patch.object(engram_gate, "is_sail", return_value=True),
            patch.object(engram_gate, "get_device_sm", return_value=89),
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(
                torch.Tensor,
                "data_ptr",
                side_effect=AssertionError("data_ptr is not traceable by Dynamo"),
            ),
            patch.object(engram_gate, "_engram_gate_kernel", kernel),
            patch.object(
                engram_gate,
                "_engram_gate_sail_module",
                side_effect=AssertionError("SAIL gate must not run under compile"),
            ),
            patch.object(
                engram_gate,
                "_engram_post_gate_sail_module",
                side_effect=AssertionError("SAIL post gate must not run under compile"),
            ),
            envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(True),
        ):
            # The availability predicate declines fusion without pointers.
            self.assertFalse(engram_gate.engram_post_gate_available(x, y, None))
            self.assertFalse(
                engram_gate.engram_post_gate_available(x, y, torch.randn_like(y))
            )
            # Both ops short-circuit to the Triton fallback before any
            # data_ptr() call, so full-graph capture never sees a pointer.
            engram_gate.fused_engram_gate(x, kv, q_weight, k_weight, 1e-6, 1e-6)
            engram_gate.fused_engram_post_gate(
                x, y, None, post_mix, comb, kv, q_weight, k_weight, 1e-6, 1e-6
            )
            self.assertEqual(kernel.__getitem__.call_count, 2)
            # Even with availability forced on, the boundary's gate-weight
            # check stays pointer-free under compile and keeps the fusion.
            with (
                patch.object(
                    engram_gate, "engram_post_gate_available", return_value=True
                ),
                patch.object(
                    boundary.mhc,
                    "_compute_triplet",
                    return_value=(post_mix, post_mix, comb),
                ),
            ):
                result = boundary.materialize_engram(
                    case.hidden,
                    case.batch,
                    engram=engram,
                    hash_ids=torch.zeros(self.T, dtype=torch.int64),
                    input_ids=torch.arange(self.T, dtype=torch.int32),
                )
            self.assertIsNotNone(result)
            engram.assert_called_once()

    def test_sail_launchers_receive_exact_int_image_id(self):
        from sglang.kernels.ops.embeddings import engram_gate
        from sglang.srt.environ import envs

        image_id = 2**53 + 1  # rounds to 2**53 if passed through float64
        x = torch.randn(self.T, self.HC, self.D, dtype=torch.bfloat16)
        y = torch.randn(self.T, self.D, dtype=torch.bfloat16)
        kv = torch.randn(self.T, (self.HC + 1) * self.D, dtype=torch.bfloat16)
        q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        post_mix = torch.rand(self.T, self.HC)
        comb = torch.rand(self.T, self.HC, self.HC)
        ids = torch.full((self.T,), image_id, dtype=torch.int64)
        gate_mod = MagicMock()
        post_mod = MagicMock()
        with (
            patch.object(engram_gate, "is_sail", return_value=True),
            patch.object(engram_gate, "get_device_sm", return_value=89),
            patch.object(
                engram_gate,
                "current_arch",
                return_value=SimpleNamespace(smem_per_block_optin=240 * 1024),
            ),
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(
                engram_gate, "_engram_gate_sail_module", return_value=gate_mod
            ),
            patch.object(
                engram_gate, "_engram_post_gate_sail_module", return_value=post_mod
            ),
            envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(True),
        ):
            engram_gate.fused_engram_gate(
                x, kv, q_weight, k_weight, 1e-6, 1e-6, ids, image_id
            )
            engram_gate.fused_engram_post_gate(
                x,
                y,
                None,
                post_mix,
                comb,
                kv,
                q_weight,
                k_weight,
                1e-6,
                1e-6,
                ids,
                image_id,
            )
        for call in (gate_mod.gate.call_args, post_mod.post_gate.call_args):
            passed = call.args[-1]
            self.assertIsInstance(passed, int)
            self.assertEqual(passed, image_id)

    def test_declined_fallback_makes_transposed_post_contiguous(self):
        from sglang.kernels.ops.embeddings import engram_gate

        T, D, hc = 4, 8, 1
        # base.t() with hc=1 leaves y (and thus the eager post) non-contiguous.
        y = torch.randn(D, T, dtype=torch.bfloat16).t()
        self.assertFalse(y.is_contiguous())
        x = torch.randn(T, hc, D, dtype=torch.bfloat16)
        kv = torch.randn(T, (hc + 1) * D, dtype=torch.bfloat16)
        q_weight = torch.ones(hc, D, dtype=torch.bfloat16)
        k_weight = torch.ones(hc, D, dtype=torch.bfloat16)
        post_mix = torch.rand(T, hc, dtype=torch.float32)
        comb = torch.rand(T, hc, hc, dtype=torch.float32)

        captured = {}

        def fake_gate(post_out, *args, **kwargs):
            captured["post_out"] = post_out
            return post_out

        with patch.object(engram_gate, "fused_engram_gate", side_effect=fake_gate):
            engram_gate.fused_engram_post_gate(
                x, y, None, post_mix, comb, kv, q_weight, k_weight, 1e-6, 1e-6
            )
        post_out = captured["post_out"]
        # The gate asserts contiguity on its x; the fallback must hand it a
        # dense layout even though the transposed y kept post_out strided.
        self.assertTrue(post_out.is_contiguous())
        acc = post_mix.unsqueeze(-1) * y.unsqueeze(1).float()
        acc.addcmul_(comb[:, 0, :].unsqueeze(-1), x[:, 0, :].float().unsqueeze(1))
        expected = acc.type_as(y)
        self.assertFalse(expected.is_contiguous())
        torch.testing.assert_close(post_out, expected, atol=0, rtol=0)

    def test_declines_fusion_for_sum_first_torch_post(self):
        from sglang.kernels.ops.embeddings import engram_gate
        from sglang.srt.environ import envs

        case = self._make_case()
        cfg = case.pending.update.layer.ffn_hc.cfg
        # Cancellation boundary: post*y first rounds to 0, sum-first to 1.
        case.residual.zero_()
        case.residual[0, 0, 0] = 2.0
        case.residual[0, 1, 0] = -(2.0**25)
        case.y.zero_()
        case.y[0, 0] = 2.0**24
        post_mix = torch.zeros(self.T, self.HC, dtype=torch.float32)
        post_mix[0, :] = 1.0
        comb = torch.zeros(self.T, self.HC, self.HC, dtype=torch.float32)
        comb[0, :, :] = 0.5
        triplet = (torch.zeros(self.T, self.HC), post_mix, comb)
        engram = Mock(return_value=torch.randn_like(case.residual))
        engram.q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        engram.k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        hash_ids = torch.zeros(self.T, dtype=torch.int64)
        input_ids = torch.arange(self.T, dtype=torch.int32)

        with (
            patch.object(engram_gate, "engram_post_gate_available", return_value=True),
            patch.object(boundary.mhc, "_compute_triplet", return_value=triplet),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(False),
            envs.SGLANG_OPT_USE_FLASHINFER_MHC.override(False),
        ):
            # Both optimized backends off => the regular post is sum-first torch.
            self.assertTrue(mhc.post_uses_sum_first_torch(cfg, case.y))
            result = boundary.materialize_engram(
                case.hidden,
                case.batch,
                engram=engram,
                hash_ids=hash_ids,
                input_ids=input_ids,
            )
            self.assertIsNone(result)
            engram.assert_not_called()
            self.assertIs(case.stream.pending, case.pending)
            # The selected regular post sums the streams first and returns 1.
            regular = mhc.post(cfg, case.y, case.residual, post_mix, comb)
            self.assertEqual(regular[0, 0, 0].item(), 1.0)
            # The fused SAIL order would add post*y first and round to 0, so
            # declining fusion is what keeps the regular post's exact result.
            acc = post_mix.unsqueeze(-1) * case.y.unsqueeze(1).float()
            for j in range(self.HC):
                acc.addcmul_(
                    comb[:, j, :].unsqueeze(-1),
                    case.residual[:, j, :].float().unsqueeze(1),
                )
            self.assertEqual(acc.type_as(case.y)[0, 0, 0].item(), 0.0)

        # With an optimized backend on, the orders agree and fusion proceeds.
        with (
            patch.object(engram_gate, "engram_post_gate_available", return_value=True),
            patch.object(boundary.mhc, "_compute_triplet", return_value=triplet),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(True),
        ):
            self.assertFalse(mhc.post_uses_sum_first_torch(cfg, case.y))
            result = boundary.materialize_engram(
                case.hidden,
                case.batch,
                engram=engram,
                hash_ids=hash_ids,
                input_ids=input_ids,
            )
            self.assertIsInstance(result, mhc.HcState)
            engram.assert_called_once()


if __name__ == "__main__":
    unittest.main()
