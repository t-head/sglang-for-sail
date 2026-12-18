"""DeepSeek-V4 wo_a FP8 activation quant for DeepGEMM fp8_einsum.

Covers the dedicated DSV4 wo_a quant helper: bit-exact FP8/packed scales against
the ordinary flat UE8M0 quant values, DeepGEMM's native TMA-aligned scale
layout, large / DSV4-shaped token axes, and the fp8_einsum consumer contract.
"""

import unittest

import torch

import sglang.kernels.ops.quantization.fp8_group_major_quant_ue8m0 as fp8_wo_a_module
from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
from sglang.kernels.ops.quantization.fp8_group_major_quant_ue8m0 import (
    sglang_per_token_group_quant_fp8_dsv4_wo_a,
    sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    fp8_dtype,
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.layers.quantization.fp8_utils import (
    block_quant_dequant,
    quant_weight_ue8m0,
    transform_scale_ue8m0,
)
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

_GROUP_SIZE = 128


class TestDeepSeekV4FP8WoA(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        if get_device_sm() < 100:
            raise unittest.SkipTest("Test requires CUDA SM 100 or higher")

        try:
            import deep_gemm
        except ImportError as exc:
            raise unittest.SkipTest("deep_gemm is required") from exc

        cls.deep_gemm = deep_gemm

    def _flat_reference(self, o):
        T, G, D = o.shape
        q_ref, s_ref = sglang_per_token_group_quant_fp8(
            o.contiguous().view(T * G, D),
            _GROUP_SIZE,
            scale_ue8m0=True,
        )
        return q_ref.view(T, G, D), s_ref.view(T, G, D // _GROUP_SIZE)

    def _strided_tgd(self, T, G, D, dtype, device):
        storage = (
            torch.randn(T, G + 1, D, device=device, dtype=torch.float32) * 0.25
        ).to(dtype)
        o = storage[:, 1:, :]
        if T > 1:
            self.assertFalse(o.is_contiguous())
        self.assertEqual(o.stride(-1), 1)
        return o

    def _assert_matches_flat_reference(self, o, o_fp8, o_s):
        T, G, D = o.shape
        q_ref, s_ref = self._flat_reference(o)
        packed_ref = (
            self.deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor(
                s_ref.transpose(0, 1).contiguous()
            ).transpose(0, 1)
        )
        torch.cuda.synchronize()

        hidden_groups = D // _GROUP_SIZE
        packed_hidden_groups = (hidden_groups + 3) // 4
        aligned_num_tokens = (T + 3) // 4 * 4
        self.assertEqual(o_fp8.shape, (T, G, D))
        self.assertEqual(o_fp8.dtype, fp8_dtype)
        self.assertEqual(o_s.shape, (T, G, packed_hidden_groups))
        self.assertEqual(o_s.dtype, torch.int32)
        self.assertEqual(
            o_s.stride(),
            (
                1,
                packed_hidden_groups * aligned_num_tokens,
                aligned_num_tokens,
            ),
        )
        self.assertTrue(
            torch.equal(o_fp8.view(torch.int8), q_ref.view(torch.int8)),
            "fp8 codes differ",
        )
        self.assertTrue(torch.equal(o_s, packed_ref), "packed scales differ")

    def test_fused_inverse_rope_quant_matches_production(self):
        torch.manual_seed(42)
        for T in (0, 1, 32, 100, 777, 2047, 8192, 8193):
            for G in (2, 16):
                with self.subTest(T=T, G=G):
                    D = 4096
                    x = self._strided_tgd(T, G, D, torch.bfloat16, torch.device("cuda"))
                    angles = torch.randn(128, 32, device="cuda")
                    freqs = torch.polar(torch.ones_like(angles), angles)
                    positions = torch.randint(128, (T,), device="cuda")
                    ref = x.clone()
                    if T:
                        heads = ref.view(T, G * (D // 512), 512)
                        fused_rope_inplace(
                            heads[..., -64:],
                            None,
                            freqs,
                            positions=positions,
                            inverse=True,
                        )
                    q_ref, s_ref = sglang_per_token_group_quant_fp8_dsv4_wo_a(ref)
                    q, s = sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
                        x, freqs, positions
                    )
                    torch.cuda.synchronize()
                    self.assertTrue(
                        torch.equal(q.view(torch.int8), q_ref.view(torch.int8))
                    )
                    self.assertTrue(torch.equal(s, s_ref))
                    self.assertEqual(s.stride(), s_ref.stride())
                    self.assertEqual(q.stride(), q_ref.stride())

    def test_fused_inverse_rope_quant_cuda_graph(self):
        T, G, D = 32, 2, 4096
        x = torch.randn(T, G, D, device="cuda", dtype=torch.bfloat16)
        angles = torch.randn(128, 32, device="cuda")
        freqs = torch.polar(torch.ones_like(angles), angles)
        positions = torch.randint(128, (T,), device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
                    x, freqs, positions
                )
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q, s = sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
                x, freqs, positions
            )
        # Replay with updated input so the test catches stale capture values.
        x.normal_()
        graph.replay()
        q_ref, s_ref = sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
            x, freqs, positions
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(q.view(torch.int8), q_ref.view(torch.int8)))
        self.assertTrue(torch.equal(s, s_ref))

    def test_dsv4_wo_a_quant_matches_flat_reference(self):
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)

        device = torch.device("cuda")
        for dtype, T, G, D in [
            (torch.bfloat16, 1, 2, 256),
            (torch.bfloat16, 9, 5, 384),
            (torch.float16, 7, 3, 512),
        ]:
            with self.subTest(dtype=dtype, T=T, G=G, D=D):
                o = (
                    torch.randn(T, G, D, device=device, dtype=torch.float32) * 0.25
                ).to(dtype)
                o_fp8, o_s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
                self._assert_matches_flat_reference(o, o_fp8, o_s)

                o = self._strided_tgd(T, G, D, dtype, device)
                o_fp8, o_s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
                self._assert_matches_flat_reference(o, o_fp8, o_s)

    def test_dsv4_wo_a_quant_empty_token_dimension(self):
        o = torch.empty(0, 3, 256, device="cuda", dtype=torch.bfloat16)
        o_fp8, o_s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)

        self.assertEqual(o_fp8.shape, o.shape)
        self.assertEqual(o_fp8.dtype, fp8_dtype)
        self.assertEqual(o_s.shape, (0, 3, 1))
        self.assertEqual(o_s.dtype, torch.int32)

    def test_dsv4_wo_a_quant_large_token_dimension(self):
        torch.manual_seed(2)
        torch.cuda.manual_seed_all(2)

        cases = [
            (10_001, 1, 128, False),
            (10_001, 8, 4096, False),
            (300_000, 1, 128, True),
        ]

        device = torch.device("cuda")
        for T, G, D, strided in cases:
            with self.subTest(T=T, G=G, D=D, strided=strided):
                if strided:
                    o = self._strided_tgd(T, G, D, torch.bfloat16, device)
                else:
                    o = (
                        torch.randn(T, G, D, device=device, dtype=torch.float32) * 0.25
                    ).to(torch.bfloat16)
                o_fp8, o_s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
                self._assert_matches_flat_reference(o, o_fp8, o_s)

    def test_dsv4_wo_a_quant_uses_dedicated_jit(self):
        torch.manual_seed(3)
        torch.cuda.manual_seed_all(3)

        original_jit_module = fp8_wo_a_module._jit_module
        jit_module_calls = 0

        def wrapped_jit_module(*args, **kwargs):
            nonlocal jit_module_calls
            jit_module_calls += 1
            return original_jit_module(*args, **kwargs)

        fp8_wo_a_module._jit_module = wrapped_jit_module
        try:
            o = self._strided_tgd(3, 2, 256, torch.bfloat16, "cuda")
            sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
            torch.cuda.synchronize()
            self.assertGreater(jit_module_calls, 0)
        finally:
            fp8_wo_a_module._jit_module = original_jit_module

    def test_fp8_wo_a_einsum_uses_tma_aligned_activation_scales(self):
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

        cases = [
            (5, 2, 256, 256),
            (7, 8, 4096, 1024),
        ]
        device = torch.device("cuda")
        for T, G, D, R in cases:
            with self.subTest(T=T, G=G, D=D, R=R):
                token_scale = torch.linspace(0.5, 1.5, T, device=device).view(T, 1, 1)
                group_scale = torch.pow(
                    2.0, (torch.arange(G, device=device).float() % 5) - 2.0
                ).view(1, G, 1)
                o = (
                    torch.randn(T, G, D, device=device, dtype=torch.float32)
                    * token_scale
                    * group_scale
                    * 0.2
                ).to(torch.bfloat16)
                weight = (
                    torch.randn(G, R, D, device=device, dtype=torch.float32) * 0.2
                ).to(torch.bfloat16)

                weight_fp8, weight_s_raw = quant_weight_ue8m0(
                    weight, weight_block_size=[_GROUP_SIZE, _GROUP_SIZE]
                )
                weight_s = transform_scale_ue8m0(weight_s_raw, mn=R)

                q_dsv4, s_dsv4 = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
                q_ref, s_ref = self._flat_reference(o)
                s_ref_group_major = s_ref.transpose(0, 1).contiguous().transpose(0, 1)
                out = torch.empty(T, G, R, device=device, dtype=torch.bfloat16)
                self.deep_gemm.fp8_einsum(
                    "bhr,hdr->bhd",
                    (q_dsv4, s_dsv4),
                    (weight_fp8, weight_s),
                    out,
                    recipe=(1, 1, _GROUP_SIZE),
                )
                out_ref = torch.empty_like(out)
                self.deep_gemm.fp8_einsum(
                    "bhr,hdr->bhd",
                    (q_ref, s_ref_group_major),
                    (weight_fp8, weight_s),
                    out_ref,
                    recipe=(1, 1, _GROUP_SIZE),
                )
                torch.cuda.synchronize()

                self.assertTrue(
                    torch.equal(out, out_ref),
                    "einsum outputs differ between packed and fp32 scales",
                )

                o_dequant = q_dsv4.float().view(
                    T, G, D // _GROUP_SIZE, _GROUP_SIZE
                ) * s_ref.unsqueeze(-1)
                weight_dequant = block_quant_dequant(
                    weight_fp8,
                    weight_s_raw,
                    block_size=[_GROUP_SIZE, _GROUP_SIZE],
                    dtype=torch.float32,
                )
                ref = torch.einsum(
                    "tgd,grd->tgr", o_dequant.view(T, G, D), weight_dequant.float()
                ).to(torch.bfloat16)
                torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)


class TestDeepSeekV4FP8WoAFP32(CustomTestCase):
    """FP32 column-major scale tests for DeepSeek-V4 wo_a quant (SM >= 89)."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        if get_device_sm() < 89:
            raise unittest.SkipTest("Test requires CUDA SM 89 or higher")

    def _strided_tgd(self, T, G, D, dtype, device):
        storage = (
            torch.randn(T, G + 1, D, device=device, dtype=torch.float32) * 0.5
        ).to(dtype)
        o = storage[:, 1:, :]
        if T > 1:
            self.assertFalse(o.is_contiguous())
        self.assertEqual(o.stride(-1), 1)
        return o

    def test_fp32_col_major_matches_flat_reference(self):
        torch.manual_seed(11)
        device = torch.device("cuda")
        for T in (0, 1, 7, 16, 32, 65):
            for G, D in ((2, 1024), (8, 4096)):
                for strided in (False, True):
                    with self.subTest(T=T, G=G, D=D, strided=strided):
                        if strided:
                            o = self._strided_tgd(T, G, D, torch.bfloat16, device)
                        else:
                            o = (
                                torch.randn(T, G, D, device=device, dtype=torch.float32)
                                * 0.5
                            ).to(torch.bfloat16)
                        if T > 0:
                            o[0, 0, :_GROUP_SIZE].zero_()
                        q, s = sglang_per_token_group_quant_fp8_dsv4_wo_a(
                            o, scale_ue8m0=False
                        )
                        hidden_groups = D // _GROUP_SIZE
                        self.assertEqual(q.shape, (T, G, D))
                        self.assertEqual(q.dtype, fp8_dtype)
                        self.assertEqual(s.shape, (T, G, hidden_groups))
                        self.assertEqual(s.dtype, torch.float32)
                        if T == 0:
                            continue
                        self.assertEqual(s.stride(), (1, hidden_groups * T, T))
                        q_ref, s_ref = sglang_per_token_group_quant_fp8(
                            o.contiguous().view(T * G, D), _GROUP_SIZE
                        )
                        torch.cuda.synchronize()
                        self.assertTrue(
                            torch.equal(
                                q.view(torch.int8), q_ref.view(T, G, D).view(torch.int8)
                            ),
                            "fp8 codes differ",
                        )
                        self.assertTrue(
                            torch.equal(s, s_ref.view(T, G, hidden_groups)),
                            "fp32 scales differ",
                        )

    def test_fp32_fused_inverse_rope_matches_unfused(self):
        torch.manual_seed(17)
        device = torch.device("cuda")
        angles = torch.randn(128, 32, device=device)
        freqs = torch.polar(torch.ones_like(angles), angles)
        for T in (0, 1, 16, 65):
            for G in (2, 8):
                for strided in (False, True):
                    with self.subTest(T=T, G=G, strided=strided):
                        D = 4096
                        if strided:
                            x = self._strided_tgd(T, G, D, torch.bfloat16, device)
                        else:
                            x = (
                                torch.randn(T, G, D, device=device, dtype=torch.float32)
                                * 0.5
                            ).to(torch.bfloat16)
                        positions = torch.randint(128, (T,), device=device)
                        ref = x.clone()
                        if T > 0:
                            heads = ref.view(T, G * (D // 512), 512)
                            fused_rope_inplace(
                                heads[..., -64:],
                                None,
                                freqs,
                                positions=positions,
                                inverse=True,
                            )
                        q_ref, s_ref = sglang_per_token_group_quant_fp8_dsv4_wo_a(
                            ref, scale_ue8m0=False
                        )
                        q, s = sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
                            x, freqs, positions, scale_ue8m0=False
                        )
                        torch.cuda.synchronize()
                        self.assertTrue(
                            torch.equal(q.view(torch.int8), q_ref.view(torch.int8)),
                            "fused inv_rope fp8 codes differ",
                        )
                        self.assertTrue(
                            torch.equal(s, s_ref),
                            "fused inv_rope fp32 scales differ",
                        )

    def test_fp32_bf16_nan_parity(self):
        torch.manual_seed(19)
        device = torch.device("cuda")
        T, G, D = 7, 2, 1024
        angles = torch.randn(128, 32, device=device)
        freqs = torch.polar(torch.ones_like(angles), angles)
        positions = torch.randint(128, (T,), device=device)
        for strided in (False, True):
            with self.subTest(strided=strided):
                if strided:
                    o = self._strided_tgd(T, G, D, torch.bfloat16, device)
                else:
                    o = (
                        torch.randn(T, G, D, device=device, dtype=torch.float32) * 0.5
                    ).to(torch.bfloat16)
                # All-NaN group, mixed NaN/finite non-RoPE lanes, and NaN in RoPE tail.
                o[0, 0, :_GROUP_SIZE] = float("nan")
                o[2, 1, 130:132] = float("nan")
                o[3, 0, 512 - 10] = float("nan")
                o[6, 1, -1] = float("nan")

                # Plain wo_a FP32 quant vs flat reference.
                q, s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o, scale_ue8m0=False)
                q_ref, s_ref = sglang_per_token_group_quant_fp8(
                    o.contiguous().view(T * G, D), _GROUP_SIZE
                )
                torch.cuda.synchronize()
                q_ref = q_ref.view(T, G, D)
                s_ref = s_ref.view(T, G, D // _GROUP_SIZE)
                self.assertTrue(
                    torch.equal(torch.isnan(q.float()), torch.isnan(o)),
                    "wo_a fp32 quant did not preserve BF16 NaNs",
                )
                self.assertTrue(
                    torch.equal(q.view(torch.int8), q_ref.view(torch.int8)),
                    "wo_a fp32 NaN codes differ from flat reference",
                )
                self.assertTrue(
                    torch.equal(s, s_ref),
                    "wo_a fp32 scales with NaN differ from flat reference",
                )

                # Fused inverse RoPE + wo_a FP32 quant vs unfused inverse RoPE + flat quant.
                ref = o.clone()
                fused_rope_inplace(
                    ref.view(T, G * (D // 512), 512)[..., -64:],
                    None,
                    freqs,
                    positions=positions,
                    inverse=True,
                )
                q_rope_ref, s_rope_ref = sglang_per_token_group_quant_fp8(
                    ref.contiguous().view(T * G, D), _GROUP_SIZE
                )
                q_rope, s_rope = sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
                    o, freqs, positions, scale_ue8m0=False
                )
                torch.cuda.synchronize()
                q_rope_ref = q_rope_ref.view(T, G, D)
                s_rope_ref = s_rope_ref.view(T, G, D // _GROUP_SIZE)
                self.assertTrue(
                    torch.equal(torch.isnan(q_rope.float()), torch.isnan(ref)),
                    "fused inv_rope wo_a fp32 quant did not preserve BF16 NaNs",
                )
                self.assertTrue(
                    torch.equal(q_rope.view(torch.int8), q_rope_ref.view(torch.int8)),
                    "fused inv_rope wo_a fp32 NaN codes differ from unfused reference",
                )
                self.assertTrue(
                    torch.equal(s_rope, s_rope_ref),
                    "fused inv_rope wo_a fp32 scales with NaN differ from unfused reference",
                )

    def test_fp32_fp8_einsum_parity_and_cuda_graph(self):
        try:
            import deep_gemm
        except ImportError as exc:
            self.skipTest(f"deep_gemm is required: {exc}")

        torch.manual_seed(23)
        device = torch.device("cuda")
        G, D, R = 2, 1024, 512
        angles = torch.randn(128, 32, device=device)
        freqs = torch.polar(torch.ones_like(angles), angles)
        w = (torch.randn(G, R, D, device=device, dtype=torch.float32) * 0.25).to(
            fp8_dtype
        )
        ws = (
            torch.ones(
                (G, R // _GROUP_SIZE, D // _GROUP_SIZE),
                device=device,
                dtype=torch.float32,
            )
            * 0.01
        )

        # Exercise odd/unpadded decode token counts (T=1, 7) as well as 16B-aligned T=16.
        for T in (1, 7, 16):
            with self.subTest(T=T):
                positions = torch.randint(128, (T,), device=device)
                o = (torch.randn(T, G, D, device=device, dtype=torch.float32) * 0.5).to(
                    torch.bfloat16
                )

                ref = o.clone()
                fused_rope_inplace(
                    ref.view(T, G * (D // 512), 512)[..., -64:],
                    None,
                    freqs,
                    positions=positions,
                    inverse=True,
                )
                q_ref, s_ref = sglang_per_token_group_quant_fp8(
                    ref.contiguous().view(T * G, D), _GROUP_SIZE
                )
                out_ref = torch.empty(T, G, R, device=device, dtype=torch.bfloat16)
                deep_gemm.fp8_einsum(
                    "bhr,hdr->bhd",
                    (q_ref.view(T, G, D), s_ref.view(T, G, D // _GROUP_SIZE)),
                    (w, ws),
                    out_ref,
                    recipe=(1, _GROUP_SIZE, _GROUP_SIZE),
                )

                # Capture and replay inside a CUDA graph.
                out = torch.empty_like(out_ref)
                q_warm, s_warm = sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
                    o, freqs, positions, scale_ue8m0=False
                )
                deep_gemm.fp8_einsum(
                    "bhr,hdr->bhd",
                    (q_warm, s_warm),
                    (w, ws),
                    out,
                    recipe=(1, _GROUP_SIZE, _GROUP_SIZE),
                )
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    q_g, s_g = sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
                        o, freqs, positions, scale_ue8m0=False
                    )
                    deep_gemm.fp8_einsum(
                        "bhr,hdr->bhd",
                        (q_g, s_g),
                        (w, ws),
                        out,
                        recipe=(1, _GROUP_SIZE, _GROUP_SIZE),
                    )
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(out, out_ref),
                    f"fp8_einsum graph output differs for T={T}",
                )


if __name__ == "__main__":
    unittest.main()
