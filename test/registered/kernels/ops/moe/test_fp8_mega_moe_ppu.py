"""PR336: real channelwise W8A8 SwiGLU, with a one-PPU numerical oracle.

No router implementation is substituted: routes are explicit operator inputs.
The shared helpers also support the standalone EP check and operator benchmark.
"""

import json
import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kernels.fp8_mega_moe import (
    SingleRankGroup,
    check_output,
    load_deep_gemm,
    make_weights,
    native,
    reference,
)
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=210, suite="extra-test-1-gpu-ppu")


class TestFP8MegaMoEPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.dg = load_deep_gemm()
        cls.previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        cls.distributed = SingleRankGroup()
        cls.group = cls.distributed.open()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "distributed"):
            cls.distributed.close()
        if hasattr(cls, "previous_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = cls.previous_tf32

    @torch.inference_mode()
    def test_channelwise_swiglu_numerics(self):
        # Supported upstream smoke geometry, plus cached/tail quantization shapes.
        for experts, hidden, intermediate in (
            (8, 512, 256),
            (8, 512, 640),
            (16, 1024, 512),
        ):
            with self.subTest(E=experts, H=hidden, I=intermediate):
                rng = torch.Generator(device="cuda").manual_seed(336 + intermediate)
                capacity, topk = 129, 2
                raw1 = make_weights(experts, 2 * intermediate, hidden, rng)
                raw2 = make_weights(experts, hidden, intermediate, rng)
                l1, l2 = self.dg.transform_weights_for_fp8_mega_moe(
                    raw1, raw2, quantization="channelwise"
                )
                try:
                    buffer = self.dg.get_symm_buffer_for_mega_moe(
                        self.group,
                        experts,
                        capacity,
                        topk,
                        hidden,
                        intermediate,
                        mma_type="fp8xfp8",
                        quantization="channelwise",
                    )
                except (RuntimeError, ValueError, AssertionError) as exc:
                    # A build that only supports EP4/8 is a blocker, NOT a skip or
                    # a four-rank test mislabeled as one-GPU CI.
                    raise RuntimeError(
                        "PR336 one-PPU CI blocker: real single-rank FP8 workspace construction failed; "
                        "this test cannot be satisfied by launching EP4/8 on the one-GPU lane"
                    ) from exc
                try:
                    self.assertEqual(buffer.num_ranks, 1)
                    self.assertEqual(buffer.mma_type, "fp8xfp8")
                    self.assertEqual(buffer.quantization, "channelwise")
                    source = (
                        torch.randn(
                            (capacity, hidden),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=rng,
                        )
                        * 0.1
                    )
                    for iteration, tokens in enumerate((1, 33, 129, 0, 8)):
                        with self.subTest(tokens=tokens):
                            x = source[:tokens].clone()
                            if tokens > 1:
                                x[0].zero_()
                            if iteration == 2:
                                x.mul_(
                                    128
                                )  # exercise gate/up clipping, not just small activations
                            rows = torch.arange(tokens, device="cuda")[:, None]
                            slots = torch.arange(topk, device="cuda")[None, :]
                            ids = (
                                ((rows + slots + iteration) % experts)
                                .long()
                                .contiguous()
                            )
                            if iteration == 2:
                                ids[:] = slots  # hot experts after random/sparse calls
                            weights = torch.rand(
                                (tokens, topk), device="cuda", generator=rng
                            )
                            if tokens > 1:
                                ids[
                                    1
                                ] = -1  # entire invalid route row must produce zero
                                weights[-1, 0] = 0  # valid, zero-weight assignment
                            out = torch.full(
                                (tokens, hidden),
                                float("nan"),
                                device="cuda",
                                dtype=torch.bfloat16,
                            )
                            actual = native(
                                self.dg, buffer, x, ids, weights, l1, l2, out=out
                            )
                            expected = reference(
                                x[None], ids[None], weights[None], raw1, raw2
                            )[0]
                            torch.cuda.synchronize()
                            report = check_output(actual, expected)
                            if tokens:
                                self.assertGreater(
                                    expected.float().square().sum().item(), 0
                                )
                            if tokens > 1:
                                self.assertEqual(actual[0].count_nonzero().item(), 0)
                                self.assertEqual(actual[1].count_nonzero().item(), 0)
                            print(
                                json.dumps(
                                    dict(
                                        E=experts,
                                        H=hidden,
                                        I=intermediate,
                                        tokens=tokens,
                                        **report,
                                    )
                                ),
                                flush=True,
                            )
                finally:
                    buffer.destroy()

    @torch.inference_mode()
    def test_graph_replays_changed_routes_and_live_rows(self):
        """Real SM89 capture must mask dynamic padded rows on every bucket.

        Routes, padded activations and the device-resident live-row count change
        between replays. The router only supplies explicit test routes; production
        MegaMoE masking, DeepGEMM dispatch/compute and graph capture stay real.
        """
        from sglang.srt.environ import envs
        from sglang.srt.layers.moe import MoeA2ABackend, mega_moe
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            model_capture_mode,
        )
        from sglang.srt.runtime_context import get_flags, get_parallel

        experts, hidden, intermediate = 8, 512, 256
        topk, buckets = 2, (8, 16)
        capacity = max(buckets)
        rng = torch.Generator(device="cuda").manual_seed(755)
        raw1 = make_weights(experts, 2 * intermediate, hidden, rng)
        raw2 = make_weights(experts, hidden, intermediate, rng)
        l1, l2 = self.dg.transform_weights_for_fp8_mega_moe(
            raw1, raw2, quantization="channelwise"
        )
        capture_stream = torch.cuda.Stream()
        alt_stream = torch.cuda.Stream()
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()

        with (
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            get_parallel().override(
                moe_ep_group=SimpleNamespace(device_group=self.group)
            ),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                capacity
            ),
        ):
            with torch.cuda.stream(alt_stream):
                alt_buffer = mega_moe._get_mega_moe_symm_buffer(
                    self.group,
                    experts,
                    capacity,
                    topk,
                    hidden,
                    intermediate,
                    mma_type="fp8xfp8_channelwise",
                    preallocate=True,
                )
            with torch.cuda.stream(capture_stream):
                capture_buffer = mega_moe._get_mega_moe_symm_buffer(
                    self.group,
                    experts,
                    capacity,
                    topk,
                    hidden,
                    intermediate,
                    mma_type="fp8xfp8_channelwise",
                    preallocate=True,
                )
            graphs = []
            try:
                for bucket in buckets:
                    source = (
                        torch.randn(
                            (bucket, hidden),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=rng,
                        )
                        * 0.1
                    )
                    rows = torch.arange(bucket, device="cuda")[:, None]
                    slots = torch.arange(topk, device="cuda")[None, :]
                    ids = ((rows + slots) % experts).long().contiguous()
                    weights = torch.rand((bucket, topk), device="cuda", generator=rng)
                    live = torch.tensor(bucket, device="cuda", dtype=torch.int32)
                    batch = SimpleNamespace(
                        moe_num_token_non_padded=lambda live=live: live
                    )
                    moe = SimpleNamespace(
                        experts=SimpleNamespace(
                            num_experts=experts,
                            mega_l1_weights=l1,
                            mega_l2_weights=l2,
                            _mega_moe_weights_built=True,
                            _mega_moe_mma_type="fp8xfp8_channelwise",
                            _mega_moe_nvfp4=False,
                            moe_runner_config=SimpleNamespace(swiglu_limit=10.0),
                        ),
                        config=SimpleNamespace(
                            hidden_size=hidden,
                            moe_intermediate_size=intermediate,
                            num_experts_per_tok=topk,
                        ),
                        alt_stream=alt_stream,
                        num_fused_shared_experts=0,
                        mega_shared_l1_weights=None,
                        mega_shared_l2_weights=None,
                        n_shared_experts=0,
                        routed_scaling_factor=1.0,
                        routed_scaling_factor_fused_in_topk=False,
                        is_hash=False,
                        gate=lambda x, **kwargs: None,
                        topk=lambda x, logits, ids=ids, weights=weights, **kwargs: (
                            SimpleNamespace(topk_ids=ids, topk_weights=weights)
                        ),
                        _forward_shared_experts=lambda x: torch.zeros_like(x),
                    )

                    def run_forward(moe=moe, source=source, batch=batch):
                        return mega_moe.forward_mega_moe(moe, source, batch)

                    with torch.cuda.stream(capture_stream), model_capture_mode():
                        for _ in range(2):
                            run_forward()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with model_capture_mode():
                        with torch.cuda.graph(graph, stream=capture_stream):
                            output = run_forward()
                    graphs.append((graph, output, moe, source, ids, weights, live))

                torch.cuda.synchronize()
                for graph, output, moe, source, ids, weights, live_count in graphs:
                    bucket = source.shape[0]
                    for replay, live in enumerate((1, bucket - 3, bucket)):
                        source.normal_(mean=0.0, std=0.1, generator=rng)
                        if live < bucket:
                            # The production valid_rows mask must remove these NaNs
                            # before quantization, not merely clear the final output.
                            source[live:].fill_(float("nan"))
                        rows = torch.arange(bucket, device="cuda")[:, None]
                        slots = torch.arange(topk, device="cuda")[None, :]
                        ids.copy_((3 * rows + 5 * slots + replay + bucket) % experts)
                        weights.copy_(
                            torch.rand(
                                weights.shape, device=weights.device, generator=rng
                            )
                        )
                        live_count.fill_(live)
                        output.fill_(float("nan"))
                        graph.replay()
                        torch.cuda.synchronize()

                        expected = torch.zeros_like(output)
                        expected[:live] = reference(
                            source[:live][None],
                            ids[:live][None],
                            weights[:live][None],
                            raw1,
                            raw2,
                        )[0]
                        report = check_output(output, expected)
                        self.assertEqual(output[live:].count_nonzero().item(), 0)
                        print(
                            json.dumps(
                                dict(
                                    bucket=bucket,
                                    live=live,
                                    replay=replay,
                                    **report,
                                )
                            ),
                            flush=True,
                        )
            finally:
                for graph, *_ in graphs:
                    graph.reset()
                graphs.clear()
                mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
                alt_buffer.destroy()
                capture_buffer.destroy()


if __name__ == "__main__":
    unittest.main()
