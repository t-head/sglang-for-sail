"""Exercise the checkout's masked MoE routing with mocked GEMM boundaries.

CPU tests verify that skewed routing preserves every activation and scale
and produces the independently computed weighted expert result. The CUDA
test captures dummy routing and replays real routing. FP4 kernel numerics
are covered separately; these tests isolate capacity, scatter, and combine.

Run: python test/ppu/unit/test_mxfp4_masked_moe_capacity.py
"""

import ast
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

_SOURCE = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/layers/moe/moe_runner/ppu_deepgemm_moe.py"
)
_EXPERTS, _TOP_K, _K, _N = 256, 6, 64, 128


def _load_masked_moe(gemm, activation):
    # Avoid importing the GPU-only SGLang runtime, and exercise this
    # checkout rather than whichever wheel happens to be installed.
    node = next(
        node
        for node in ast.parse(_SOURCE.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_masked_mxfp4_moe_sm90"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = {
        "torch": torch,
        "deep_gemm_wrapper": SimpleNamespace(grouped_gemm_nt_f4f4bf16_masked=gemm),
        "silu_and_mul_post_quant_mxfp4": activation,
    }
    exec(compile(module, str(_SOURCE), "exec"), namespace)
    return namespace[node.name]


class TestMxfp4MaskedMoeCapacity(unittest.TestCase):
    def _case(self, tokens, device="cpu", balanced=False, dummy=False):
        self.calls = []

        def gemm(lhs, rhs, bias, out, masked_m, expected_m):
            self.calls.append((lhs[0].clone(), lhs[1].clone(), masked_m.clone()))
            out.copy_(torch.bmm(lhs[0].float(), rhs[0].float().transpose(1, 2)))

        def activation(out, swiglu_limit=None):
            # Identity payload transition: the GEMM1 fixture places the
            # input bytes in these columns exactly, without rounding.
            payload = out[:, : _N // 4].to(torch.uint8)
            scales = torch.ones(out.shape[0], 1, dtype=torch.uint16, device=device)
            return payload, scales

        run = _load_masked_moe(gemm, activation)
        hidden = (
            (torch.arange(tokens * (_K // 2), device=device) % 7)
            .reshape(tokens, _K // 2)
            .to(torch.uint8)
        )
        hidden[:, 0] = (torch.arange(tokens, device=device) % 127 + 1).to(torch.uint8)
        scales = (
            (torch.arange(tokens, device=device) + 1)
            .to(torch.int16)
            .reshape(tokens, 1)
            .view(torch.uint16)
        )
        if dummy:
            ids = torch.zeros(tokens, _TOP_K, dtype=torch.int64, device=device)
        elif balanced:
            ids = (
                torch.arange(tokens, device=device)[:, None]
                + torch.arange(_TOP_K, device=device)[None, :]
            ) % _EXPERTS
        else:
            ids = torch.tensor([0, 3, 7, 31, 127, 255], device=device).repeat(tokens, 1)
        weights = torch.tensor(
            [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.03125], device=device
        ).repeat(tokens, 1)
        w1 = torch.zeros(_EXPERTS, _N, _K // 2, device=device)
        w1[:, : _K // 2] = torch.eye(_K // 2, device=device)
        factors = torch.arange(_EXPERTS, device=device) % 5 + 1
        w2 = factors[:, None, None].float().expand(_EXPERTS, _K, _N // 4)
        out = torch.empty(tokens, _K, dtype=torch.bfloat16, device=device)
        kwargs = dict(
            hidden_states=hidden,
            hidden_states_scale=scales,
            w1=w1,
            w1_scale=None,
            w2=w2,
            w2_scale=None,
            topk_weights=weights,
            topk_ids=ids,
            routed_scaling_factor=1.5,
            b1=None,
            b2=None,
            swiglu_limit=None,
            activation="silu",
            gemm1_alpha=None,
            gemm1_limit=None,
            gate_up_interleaved=False,
            out_hidden_states=out,
            E=_EXPERTS,
            num_tokens=tokens,
            K=_K,
            top_k=_TOP_K,
            N=_N,
        )
        return run, kwargs

    def _check_real_routing(self, kwargs):
        ids = kwargs["topk_ids"]
        hidden = kwargs["hidden_states"]
        # Direct token/expert reference, independent of the padded layout.
        expert_result = (hidden.float().sum(-1)[:, None] * (ids % 5 + 1).float()).to(
            torch.bfloat16
        )
        expected = (
            ((expert_result.float() * kwargs["topk_weights"]).sum(-1) * 1.5)
            .to(torch.bfloat16)[:, None]
            .expand(-1, _K)
        )
        torch.testing.assert_close(
            kwargs["out_hidden_states"], expected, rtol=0, atol=0
        )

        payload, scales, masked = self.calls[0]
        counts = Counter(ids.cpu().flatten().tolist())
        self.assertEqual(masked.cpu().tolist(), [counts[e] for e in range(_EXPERTS)])
        ranks = defaultdict(int)
        for token, experts in enumerate(ids.cpu().tolist()):
            for expert in experts:
                slot = ranks[expert]
                ranks[expert] += 1
                self.assertTrue(torch.equal(payload[expert, slot], hidden[token]))
                self.assertTrue(
                    torch.equal(
                        scales[expert, slot], kwargs["hidden_states_scale"][token]
                    )
                )

    def test_same_experts_for_every_token(self):
        # T=72/96 reproduces the old 64-row overflow. Also cover the full
        # expert load at larger sizes rather than relying on a 256 floor.
        for tokens in (1, 16, 64, 72, 96, 128, 256, 384):
            with self.subTest(tokens=tokens):
                run, kwargs = self._case(tokens)
                run(**kwargs)
                self._check_real_routing(kwargs)

    def test_balanced_routing(self):
        run, kwargs = self._case(96, balanced=True)
        run(**kwargs)
        self._check_real_routing(kwargs)

    def test_dummy_warmup_routing_is_bounded(self):
        for tokens in (1, 16, 96):
            with self.subTest(tokens=tokens):
                run, kwargs = self._case(tokens, dummy=True)
                run(**kwargs)
                for payload, _, masked in self.calls:
                    self.assertTrue(bool((masked <= payload.shape[1]).all()))
                self.assertTrue(bool(torch.isfinite(kwargs["out_hidden_states"]).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/PPU required")
    def test_capture_dummy_then_replay_skewed_routing(self):
        run, kwargs = self._case(96, device="cuda", dummy=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(**kwargs)
        torch.cuda.current_stream().wait_stream(stream)
        self.calls = []
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(**kwargs)
        kwargs["topk_ids"].copy_(
            torch.tensor([0, 3, 7, 31, 127, 255], device="cuda").repeat(96, 1)
        )
        graph.replay()
        torch.cuda.synchronize()
        self._check_real_routing(kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
