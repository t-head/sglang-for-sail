"""GPU-free import / registry / selector tests for ``sglang.kernels`` (RFC #29630)."""

import ast
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import sglang.kernels as K
import sglang.kernels.selector as sel
from sglang.kernels import KernelBackend, PlatformInfo
from sglang.kernels.spec import CapabilityRequirement as Cap
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=16, suite="base-a-test-cpu")

_CPU = PlatformInfo(device_type="cpu")
_SM89 = PlatformInfo(device_type="cuda", cuda_arch_major=8, cuda_arch_minor=9)
_SM89_SAIL = PlatformInfo(
    device_type="cuda", cuda_arch_major=8, cuda_arch_minor=9, is_sail=True
)
_SM90 = PlatformInfo(device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0)
_SM100 = PlatformInfo(device_type="cuda", cuda_arch_major=10, cuda_arch_minor=0)
_HIP = PlatformInfo(device_type="hip")
_MUSA = PlatformInfo(device_type="musa")


@pytest.mark.parametrize(
    "op,target",
    [
        (
            "moe.sigmoid_gate_mul_add_bf16",
            "sglang.kernels.ops.moe.shared_gate_finalize:sigmoid_gate_mul_add_bf16",
        ),
    ],
)
def test_decode_state_and_gate_kernels_are_discoverable(op, target):
    """New callable kernels must remain visible to inventory and selectors."""
    spec = K.select_kernel(op)
    assert spec.target == target
    assert spec.backend is KernelBackend.TRITON
    assert K.capabilities_satisfied(spec.capabilities, _HIP)
    assert K.capabilities_satisfied(
        spec.capabilities,
        PlatformInfo(device_type="cuda", cuda_arch_major=8, cuda_arch_minor=9),
    )
    assert not K.capabilities_satisfied(spec.capabilities, _CPU)
    module, attr = target.split(":")
    assert attr in _module_level_names(module)


@pytest.mark.parametrize(
    "op,backend,target,available_with_40_sms",
    [
        (
            "attention.sparse_qsa_flashattn",
            KernelBackend.AOT,
            "sglang.kernels.ops.attention.qsa_flashattn:sparse_qsa_flashattn",
            True,
        ),
        (
            "attention.qsa_fp8_grouped_mqa_decode",
            KernelBackend.TILELANG,
            (
                "sglang.kernels.ops.attention.qsa_fp8_grouped_mqa:"
                "qsa_fp8_grouped_mqa_decode"
            ),
            True,
        ),
        (
            "gemm.run_gated_hc",
            KernelBackend.TRITON,
            "sglang.kernels.ops.gemm.hc_gated_mega:run_gated_hc",
            False,
        ),
    ],
)
def test_sail_decode_kernel_inventory(op, backend, target, available_with_40_sms):
    devices = [
        PlatformInfo(
            device_type="cuda",
            cuda_arch_major=8,
            cuda_arch_minor=9,
            cuda_device_name=name,
            cuda_sm_count=sms,
        )
        for name, sms in (("ZW PPU", 39), ("ZW PPU", 40), ("NVIDIA", 39))
    ]
    spec = K.select_kernel(op, backend)
    assert spec.target == target
    assert spec.is_available(devices[0])
    assert spec.is_available(devices[1]) is available_with_40_sms
    assert not spec.is_available(devices[2])
    assert not spec.is_available(
        PlatformInfo(
            device_type="cuda",
            cuda_arch_major=8,
            cuda_arch_minor=0,
            cuda_device_name="ZW PPU",
            cuda_sm_count=39,
        )
    )
    assert not spec.is_available(_CPU)
    module, attr = target.split(":")
    assert attr in _module_level_names(module)


@pytest.mark.parametrize(
    "is_sail,device_sm,is_sm90,expected",
    [
        (False, 80, False, False),
        (True, 80, False, False),
        (True, 89, False, True),
        (False, 90, True, True),
    ],
)
def test_qsa_native_fp8_scoring_requires_supported_device(
    is_sail, device_sm, is_sm90, expected
):
    import torch

    from sglang.srt.layers.attention.qsa.mqa import _tilelang_scoring_dtype
    from sglang.srt.runtime_context import override_platform

    fp8 = SimpleNamespace(dtype=torch.float8_e4m3fn)
    bf16 = SimpleNamespace(dtype=torch.bfloat16)
    with override_platform(
        is_sail=is_sail,
        is_cuda=True,
        device_sm=device_sm,
        is_sm90=is_sm90,
        is_sm100=False,
        is_sm120=False,
    ):
        assert _tilelang_scoring_dtype(bf16, bf16) == torch.bfloat16
        if expected:
            assert _tilelang_scoring_dtype(fp8, fp8) == torch.float8_e4m3fn
        else:
            with pytest.raises(ValueError, match="Native FP8 QSA MQA requires"):
                _tilelang_scoring_dtype(fp8, fp8)


def test_ppu_flashmla_sparse_quantized_kernel_is_inventoried():
    for op, target in (
        (
            "attention.flash_mla_sparse_quantized_fwd",
            "sglang.kernels.ops.attention.ppu_flash_mla:flash_mla_sparse_quantized_fwd",
        ),
        (
            "attention.flash_mla_sparse_quantized_decode_fwd",
            "sglang.kernels.ops.attention.ppu_flash_mla:flash_mla_sparse_quantized_decode_fwd",
        ),
    ):
        spec = K.registry.get_backend(op, KernelBackend.FLASHMLA)
        assert spec.target == target
        assert op.split(".", 1)[1] in _module_level_names(
            "sglang.kernels.ops.attention"
        )
        module, attr = spec.target.split(":")
        assert attr in _module_level_names(module)
        assert K.capabilities_satisfied(spec.capabilities, _SM89_SAIL)
        assert not K.capabilities_satisfied(spec.capabilities, _SM89)
        assert not K.capabilities_satisfied(spec.capabilities, _SM90)
        assert not K.capabilities_satisfied(spec.capabilities, _CPU)


@pytest.mark.parametrize(
    "op",
    [
        "attention.sail_uniform_verify_layout",
        "attention.sail_prepare_indexer_rows",
        "attention.sail_repeat_indices",
    ],
)
def test_sail_verify_meta_helpers_require_sail_sm89(op):
    spec = K.registry.get_backend(op, KernelBackend.TRITON)
    fn = op.split(".", 1)[1]
    assert spec.target == f"sglang.kernels.ops.attention.dsv4.sail_verify_meta:{fn}"
    module, name = spec.target.split(":", 1)
    assert name in _module_level_names(module)
    assert spec.is_available(_SM89_SAIL)
    assert spec.is_available(
        PlatformInfo(
            device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0, is_sail=True
        )
    )
    assert not spec.is_available(_SM89)
    assert not spec.is_available(_SM90)
    assert not spec.is_available(
        PlatformInfo(
            device_type="cuda", cuda_arch_major=8, cuda_arch_minor=0, is_sail=True
        )
    )
    assert not spec.is_available(_CPU)
    assert not spec.is_available(_HIP)


def test_compact_paged_swa_indices_requires_sail_mega_attention():
    spec = K.registry.get_backend(
        "attention.compact_paged_swa_indices", KernelBackend.TRITON
    )
    assert (
        spec.target
        == "sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels:compact_paged_swa_indices"
    )
    module, name = spec.target.split(":", 1)
    assert name in _module_level_names(module)
    assert spec.is_available(_SM89_SAIL)
    for platform in (_CPU, _HIP, _SM89, _SM90):
        assert not spec.is_available(platform)
    for major in (8, 9):
        assert not spec.is_available(
            PlatformInfo(
                device_type="cuda",
                cuda_arch_major=major,
                cuda_arch_minor=0,
                is_sail=True,
            )
        )


def test_unknown_op_or_backend_raises():
    with pytest.raises(KeyError):
        K.select_kernel("does_not.exist")
    with pytest.raises(KeyError):
        K.select_kernel("gemm.fp8_scaled_mm", backend=KernelBackend.TRITON)


def test_engram_gate_registers_distinct_triton_and_jit_backends():
    """The SAIL JIT gate must be its own JIT entry, not the TRITON dispatcher."""
    op = "embeddings.fused_engram_gate"
    specs = K.registry.get(op)
    assert {s.backend for s in specs} == {KernelBackend.TRITON, KernelBackend.JIT}
    triton = K.select_kernel(op, backend=KernelBackend.TRITON)
    # Selecting JIT must resolve rather than raise KeyError.
    jit = K.select_kernel(op, backend=KernelBackend.JIT)
    assert (
        triton.target
        == "sglang.kernels.ops.embeddings.engram_gate:fused_engram_gate_triton"
    )
    assert (
        jit.target == "sglang.kernels.ops.embeddings.engram_gate:fused_engram_gate_sail"
    )
    # The auto-routing dispatcher is not itself a registered backend target.
    assert all(not s.target.endswith(":fused_engram_gate") for s in specs)
    # JIT is SAIL SM89+ only; Triton is the unrestricted fallback.
    assert jit.is_available(_SM89_SAIL)
    assert not jit.is_available(_SM89)
    assert not jit.is_available(_SM90)
    assert not jit.is_available(_CPU)
    assert K.capabilities_satisfied(triton.capabilities, _CPU)
    for spec in specs:
        module, attr = spec.target.split(":")
        assert attr in _module_level_names(module)


class TestEngramGateBackendDispatch(CustomTestCase):
    """Each registered backend runs only its own implementation; the public
    dispatcher keeps auto-routing by platform gating. CPU-only via mocked
    launchers (no SAIL device or JIT compilation needed)."""

    T, HC, D = 5, 2, 8

    def _inputs(self):
        import torch

        x = torch.randn(self.T, self.HC, self.D, dtype=torch.bfloat16)
        kv = torch.randn(self.T, (self.HC + 1) * self.D, dtype=torch.bfloat16)
        q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        return x, kv, q_weight, k_weight

    def test_explicit_triton_backend_runs_only_triton(self):
        import torch

        from sglang.kernels.ops.embeddings import engram_gate

        x, kv, qw, kw = self._inputs()
        kernel = MagicMock()
        gate_mod = MagicMock()
        fn = K.select_kernel(
            "embeddings.fused_engram_gate", backend=KernelBackend.TRITON
        ).load()
        # Force SAIL eligibility: if the TRITON entry were the auto-routing
        # dispatcher it would run the JIT kernel here, which is the bug.
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(engram_gate, "_engram_gate_kernel", kernel),
            patch.object(
                engram_gate, "_engram_gate_sail_module", return_value=gate_mod
            ),
            patch.object(engram_gate, "_engram_gate_sail_available", return_value=True),
        ):
            fn(x, kv, qw, kw, 1e-6, 1e-6)
        kernel.__getitem__.assert_called_once()
        gate_mod.gate.assert_not_called()

    def test_explicit_jit_backend_runs_sail_without_keyerror(self):
        import torch

        from sglang.kernels.ops.embeddings import engram_gate

        x, kv, qw, kw = self._inputs()
        kernel = MagicMock()
        gate_mod = MagicMock()
        fn = K.select_kernel(
            "embeddings.fused_engram_gate", backend=KernelBackend.JIT
        ).load()
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(engram_gate, "_engram_gate_kernel", kernel),
            patch.object(
                engram_gate, "_engram_gate_sail_module", return_value=gate_mod
            ),
        ):
            fn(x, kv, qw, kw, 1e-6, 1e-6)
        gate_mod.gate.assert_called_once()
        kernel.__getitem__.assert_not_called()

    def test_default_dispatcher_routes_by_platform_gating(self):
        import torch

        from sglang.kernels.ops.embeddings import engram_gate

        x, kv, qw, kw = self._inputs()
        for sail_available in (True, False):
            with self.subTest(sail_available=sail_available):
                kernel = MagicMock()
                gate_mod = MagicMock()
                with (
                    patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
                    patch.object(engram_gate, "_engram_gate_kernel", kernel),
                    patch.object(
                        engram_gate, "_engram_gate_sail_module", return_value=gate_mod
                    ),
                    patch.object(
                        engram_gate,
                        "_engram_gate_sail_available",
                        return_value=sail_available,
                    ),
                ):
                    engram_gate.fused_engram_gate(x, kv, qw, kw, 1e-6, 1e-6)
                if sail_available:
                    gate_mod.gate.assert_called_once()
                    kernel.__getitem__.assert_not_called()
                else:
                    kernel.__getitem__.assert_called_once()
                    gate_mod.gate.assert_not_called()


def test_engram_post_gate_registers_distinct_jit_and_torch_backends():
    """The SAIL fused post+gate must be its own JIT entry, not the dispatcher."""
    op = "embeddings.fused_engram_post_gate"
    specs = K.registry.get(op)
    assert {s.backend for s in specs} == {KernelBackend.JIT, KernelBackend.TORCH}
    jit = K.select_kernel(op, backend=KernelBackend.JIT)
    torch_fb = K.select_kernel(op, backend=KernelBackend.TORCH)
    assert (
        jit.target
        == "sglang.kernels.ops.embeddings.engram_gate:fused_engram_post_gate_sail"
    )
    assert (
        torch_fb.target
        == "sglang.kernels.ops.embeddings.engram_gate:fused_engram_post_gate_torch"
    )
    # The auto-routing dispatcher is not itself a registered backend target.
    assert all(not s.target.endswith(":fused_engram_post_gate") for s in specs)
    # JIT is SAIL SM89+ only; the torch fallback is CUDA-only (its gate requires
    # CUDA tensors), so it is unavailable on CPU but available on any CUDA device.
    assert jit.is_available(_SM89_SAIL)
    assert not jit.is_available(_SM89)
    assert not jit.is_available(_SM90)
    assert not jit.is_available(_CPU)
    assert not torch_fb.is_available(_CPU)
    assert torch_fb.is_available(_SM89)
    assert torch_fb.is_available(_SM89_SAIL)
    assert torch_fb.is_available(_SM90)
    for spec in specs:
        module, attr = spec.target.split(":")
        assert attr in _module_level_names(module)


class TestEngramPostGateBackendDispatch(CustomTestCase):
    """The JIT entry runs only the SAIL fused kernel, the TORCH entry only the
    eager post + gate fallback, and the dispatcher keeps auto-routing. CPU-only
    via mocked launchers."""

    T, HC, D = 5, 2, 8

    def _inputs(self):
        import torch

        x = torch.randn(self.T, self.HC, self.D, dtype=torch.bfloat16)
        y = torch.randn(self.T, self.D, dtype=torch.bfloat16)
        post_mix = torch.rand(self.T, self.HC, dtype=torch.float32)
        comb = torch.rand(self.T, self.HC, self.HC, dtype=torch.float32)
        kv = torch.randn(self.T, (self.HC + 1) * self.D, dtype=torch.bfloat16)
        q_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        k_weight = torch.ones(self.HC, self.D, dtype=torch.bfloat16)
        return x, y, post_mix, comb, kv, q_weight, k_weight

    def test_explicit_jit_backend_runs_sail_without_keyerror(self):
        import torch

        from sglang.kernels.ops.embeddings import engram_gate

        x, y, post_mix, comb, kv, qw, kw = self._inputs()
        post_mod = MagicMock()
        gate = MagicMock(side_effect=AssertionError("JIT must not run the fallback"))
        fn = K.select_kernel(
            "embeddings.fused_engram_post_gate", backend=KernelBackend.JIT
        ).load()
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(
                engram_gate, "_engram_post_gate_sail_module", return_value=post_mod
            ),
            patch.object(engram_gate, "fused_engram_gate", gate),
        ):
            fn(x, y, None, post_mix, comb, kv, qw, kw, 1e-6, 1e-6)
        post_mod.post_gate.assert_called_once()
        gate.assert_not_called()

    def test_explicit_torch_backend_runs_only_fallback(self):
        import torch

        from sglang.kernels.ops.embeddings import engram_gate

        x, y, post_mix, comb, kv, qw, kw = self._inputs()
        # Independent eager post + gate reference, computed before any stubs.
        t, hc, d = x.shape
        acc = post_mix.unsqueeze(-1) * y.float().unsqueeze(1)
        for j in range(hc):
            acc.addcmul_(comb[:, j, :].unsqueeze(-1), x[:, j, :].float().unsqueeze(1))
        residual = acc.to(torch.bfloat16).float()
        key, value = kv.split([hc * d, d], dim=-1)
        key = key.float().view(t, hc, d)
        weight = qw.float() * kw.float()
        rstd = torch.rsqrt(residual.square().mean(-1) + 1e-6) * torch.rsqrt(
            key.square().mean(-1) + 1e-6
        )
        dot = (residual * weight * key).sum(-1) * rstd * (float(d) ** -0.5)
        gate_val = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        expected = (residual + gate_val.unsqueeze(-1) * value.float().unsqueeze(-2)).to(
            torch.bfloat16
        )

        def forbid(name):
            return MagicMock(side_effect=AssertionError(f"TORCH must not run {name}"))

        triton_kernel = MagicMock()
        triton_kernel.__getitem__.side_effect = AssertionError(
            "TORCH must not run the Triton gate"
        )
        fn = K.select_kernel(
            "embeddings.fused_engram_post_gate", backend=KernelBackend.TORCH
        ).load()
        # Force SAIL eligibility: the TORCH entry must stay pure torch even
        # when the JIT fast path and the Triton gate are both reachable.
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(
                engram_gate,
                "_engram_post_gate_sail_module",
                forbid("the SAIL post+gate JIT"),
            ),
            patch.object(
                engram_gate, "_engram_gate_sail_module", forbid("the SAIL gate JIT")
            ),
            patch.object(engram_gate, "_engram_gate_kernel", triton_kernel),
            patch.object(
                engram_gate, "fused_engram_gate", forbid("the gate dispatcher")
            ),
            patch.object(
                engram_gate, "fused_engram_gate_triton", forbid("the Triton gate entry")
            ),
            patch.object(
                engram_gate, "fused_engram_gate_sail", forbid("the SAIL gate entry")
            ),
            patch.object(engram_gate, "engram_post_gate_available", return_value=True),
        ):
            out = fn(x, y, None, post_mix, comb, kv, qw, kw, 1e-6, 1e-6)
        torch.testing.assert_close(out, expected)

    def test_default_dispatcher_routes_by_platform_gating(self):
        import torch

        from sglang.kernels.ops.embeddings import engram_gate

        x, y, post_mix, comb, kv, qw, kw = self._inputs()
        for sail_available in (True, False):
            with self.subTest(sail_available=sail_available):
                post_mod = MagicMock()
                gate = MagicMock(return_value=torch.empty_like(x))
                with (
                    patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
                    patch.object(
                        engram_gate,
                        "_engram_post_gate_sail_module",
                        return_value=post_mod,
                    ),
                    patch.object(engram_gate, "fused_engram_gate", gate),
                    patch.object(
                        engram_gate,
                        "engram_post_gate_available",
                        return_value=sail_available,
                    ),
                ):
                    engram_gate.fused_engram_post_gate(
                        x, y, None, post_mix, comb, kv, qw, kw, 1e-6, 1e-6
                    )
                if sail_available:
                    post_mod.post_gate.assert_called_once()
                    gate.assert_not_called()
                else:
                    gate.assert_called_once()
                    post_mod.post_gate.assert_not_called()


@pytest.mark.parametrize(
    "req, plat, ok",
    [
        (Cap.CUDA, _CPU, False),
        (Cap.CUDA, _SM90, True),
        (Cap.CUDA, _HIP, False),
        (Cap.HIP, _HIP, True),
        (Cap.MUSA, _MUSA, True),
        (Cap.MUSA, _CPU, False),
        (Cap.MUSA, _SM90, False),
        (Cap.MUSA, _HIP, False),
        (Cap.CUDA, _MUSA, False),
        (Cap.HIP, _MUSA, False),
        (Cap.cuda(min_sm=(10, 0)), _SM90, False),
        (Cap.cuda(min_sm=(10, 0)), _SM100, True),
        (Cap.cuda(max_sm=(9, 0)), _SM100, False),
    ],
)
def test_capability_is_satisfied_by(req, plat, ok):
    assert req.is_satisfied_by(plat) is ok


@pytest.mark.parametrize(
    "musa_version, cuda_available, musa_available, expected_device",
    [
        ("4.0", True, None, "musa"),
        (None, True, None, "cuda"),
        ("4.0", False, None, "cpu"),
        ("4.0", False, True, "musa"),
    ],
)
def test_platform_detection_distinguishes_musa_cuda_alias(
    monkeypatch, musa_version, cuda_available, musa_available, expected_device
):
    """Native MUSA remains eligible before the CUDA compatibility alias is ready."""
    torch = SimpleNamespace(
        version=SimpleNamespace(hip=None, musa=musa_version),
        cuda=SimpleNamespace(
            is_available=lambda: cuda_available,
            get_device_capability=lambda: (9, 0),
        ),
    )
    if musa_available is not None:
        torch.musa = SimpleNamespace(is_available=lambda: musa_available)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert PlatformInfo.detect(use_cache=False).device_type == expected_device


def test_capabilities_or_semantics():
    both = {Cap.CUDA, Cap.HIP}
    assert K.capabilities_satisfied(both, _SM90)
    assert K.capabilities_satisfied(both, _HIP)
    assert not K.capabilities_satisfied(both, _CPU)
    assert K.capabilities_satisfied((), _CPU)  # empty = unrestricted


def test_import_stays_metadata_only():
    # Importing the namespace must not pull in the AOT backend (sgl_kernel) or
    # the JIT compilation infra (sglang.kernels.jit), which import torch / nvcc.
    code = (
        "import sys, sglang.kernels.ops; "
        "print('DIRTY' if any(m in sys.modules for m in "
        "('sgl_kernel', 'cutlass', 'flydsl', 'aiter', "
        "'sglang.kernels.ops.gemm.kimi_k3', "
        "'sglang.kernels.ops.activation.softcap', "
        "'sglang.kernels.ops.activation.kimi_k3_situ_and_mul', "
        "'sglang.kernels.ops.quantization.sail_mxfp4', "
        "'sglang.kernels.ops.attention.dllm_kv_pack', "
        "'sglang.kernels.ops.attention.flash_attention_v4', "
        "'sglang.kernels.ops.attention.dsv4.cute_sparse_mla_h16', "
        "'sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels', "
        "'sglang.kernels.ops.attention.gemma_qkv_norm_rope', "
        "'sglang.kernels.ops.layernorm.rmsnorm_fanout', "
        "'sglang.kernels.ops.speculative.row_argmax')) or any("
        "m.startswith('sglang.kernels.jit') for m in sys.modules) else 'CLEAN')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "CLEAN" in r.stdout


def test_minicpm_sala_package_exports_the_function_after_its_submodule():
    """Importing get_block_table from the minicpm_sala package must give the function
    even when the same-named submodule was imported first."""
    code = (
        "import sglang.kernels.ops.attention.minicpm_sala.get_block_table; "
        "from sglang.kernels.ops.attention.minicpm_sala import get_block_table; "
        "print(type(get_block_table).__name__)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "function"


def test_expert_copy_is_a_lazy_cuda_communication_kernel():
    spec = K.select_kernel("communication.enqueue_expert_copies")
    assert spec.backend is KernelBackend.JIT
    assert (
        spec.target
        == "sglang.kernels.ops.communication.expert_copy:enqueue_expert_copies"
    )
    assert K.capabilities_satisfied(spec.capabilities, _SM90)
    assert not K.capabilities_satisfied(spec.capabilities, _CPU)
    module, attr = spec.target.split(":")
    assert attr in _module_level_names(module)


def _readme() -> str:
    return (Path(K.__file__).resolve().parent / "README.md").read_text()


def test_readme_operator_groups_match_registry():
    """The README group list is the documented contract for ``ops._GROUPS``."""
    paragraph = _readme().split("Operator groups", 1)[1].split("\n\n", 1)[0]
    documented = re.findall(r"`([a-z_0-9]+)`", paragraph)
    assert len(documented) == len(set(documented)), documented
    assert set(documented) == set(K.ops.__all__) == set(K.ops._GROUPS)


def test_readme_layout_lists_every_top_level_directory():
    """A new directory directly under ``kernels/`` must be documented first."""
    layout = _readme().split("## Layout", 1)[1].split("```", 2)[1]
    documented = set(re.findall(r"^  ([a-z_0-9]+)/", layout, re.MULTILINE))
    root = Path(K.__file__).resolve().parent
    actual = {p.name for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert documented == actual


def test_operator_and_test_groups_agree():
    """A new root-level model bundle must not bypass logical op grouping."""
    root = Path(K.__file__).resolve().parents[3]
    ops = root / "python/sglang/kernels/ops"
    groups = set(K.ops.__all__)
    assert {p.name for p in ops.glob("*.py")} == {"__init__.py"}
    assert {p.name for p in ops.iterdir() if (p / "__init__.py").is_file()} == groups
    for kind in ("ops", "benchmark"):
        tests = root / "test/registered/kernels" / kind
        actual = {p.relative_to(tests).parts[0] for p in tests.rglob("*.py")}
        assert actual <= groups, actual - groups


def test_backend_directories_register_their_backend():
    """Kernels in a backend directory are listed by backend, so the two must agree."""
    directory_backends = {
        "sglang.kernels.kda_kernels.": KernelBackend.KDA,
        "sglang.kernels.cake_kernels.": KernelBackend.CAKE,
        "sglang.kernels.plugin_kernels.": KernelBackend.PLUGIN,
    }
    for spec in K.registry.all_specs():
        expected = next(
            (b for p, b in directory_backends.items() if spec.target.startswith(p)),
            None,
        )
        if expected is not None or spec.backend in directory_backends.values():
            assert spec.backend is expected, spec


def test_tlx_kernels_register_the_tlx_backend():
    """TLX kernels need facebookexperimental/triton or uTLX, so they must not take an op's ``TRITON`` slot."""
    for spec in K.registry.all_specs():
        is_tlx = "tlx" in re.split(r"[.:_]", spec.target)
        assert (spec.backend is KernelBackend.TLX) == is_tlx, spec


def _module_file(module: str) -> Path | None:
    kernels = Path(K.__file__).resolve().parent
    package, *_ = module.split(".")
    # sgl_kernel resolves to the in-tree AOT package so the check needs no GPU build.
    root = kernels / "aot/python" if package == "sgl_kernel" else kernels.parents[1]
    path = root.joinpath(*module.split("."))
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _module_level_names(module: str) -> dict[str, ast.AST]:
    """Names a module binds at top level, including under if/try and via `import *`."""
    names = {}
    pending = list(ast.parse(_module_file(module).read_text()).body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        names[name.id] = node
        elif isinstance(node, ast.ImportFrom) and node.names[0].name == "*":
            names.update(_module_level_names(node.module))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names[(alias.asname or alias.name).split(".")[0]] = node
        elif isinstance(node, (ast.If, ast.Try)):
            pending += node.body + node.orelse
            if isinstance(node, ast.Try):
                pending += node.finalbody
                pending += [stmt for handler in node.handlers for stmt in handler.body]
    return names


def test_inventory_targets_resolve():
    """A lazy target whose module or attribute is gone otherwise breaks only on first call."""
    for spec in K.registry.all_specs():
        module, attr = spec.target.split(":", 1)
        owner, *members = attr.split(".")
        assert _module_file(module) is not None, spec
        if _module_file(f"{module}.{owner}") is not None:
            continue
        names = _module_level_names(module)
        assert owner in names, spec
        if members and isinstance(names[owner], ast.ClassDef):
            methods = {
                node.name
                for node in names[owner].body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            assert members[0] in methods, spec


def test_reclassified_public_entry_points_are_inventoried():
    """Public compute functions in these formerly unregistered modules need metadata."""
    root = Path(K.__file__).resolve().parent / "ops"
    targets = {spec.target for spec in K.registry.all_specs()}
    modules = (
        "attention.dllm_kv_pack",
        "attention.gemma_qkv_norm_rope",
        "attention.minicpm_sala.get_block_table",
        "attention.fast_topk",
        "attention.dsa.kpool_topk_transform",
        "attention.dsa.indexer_k",
        "attention.dsv4.wo_a",
        "attention.dsv4.cute_sparse_mla_h16",
        "attention.helion.kda_replayssm",
        "attention.helion.kda_verify",
        "attention.minimax_sparse.common.index",
        "attention.minimax_sparse.decode.indexer_cp",
        "attention.minimax_sparse.decode.topk_sparse",
        "attention.minimax_sparse.prefill.gluon_prefill",
        "attention.minimax_sparse.prefill.topk_sparse",
        "embeddings.qwen4_ngram",
        "elementwise.qwen4_gate",
        "elementwise.row_scale",
        "elementwise.hc_combine_decode",
        "mamba.qwen4_short_conv",
        "mamba.lfm_short_conv",
        "mamba.kda_prefill_track",
        "gemm.dsv4_wo_a",
        "gemm.inkling_rel_proj",
        "gemm.hopper_bf16_gemv",
        "gemm.sm120_fp8_gemv",
        "gemm.fp8_blockwise_gemm",
        "gemm.gptq_marlin",
        "layernorm.rmsnorm_fanout",
        "layernorm.grouped_gemma_rmsnorm",
        "moe.dsv4",
        "activation.silu_and_mul_clamp",
        "activation.kimi_k3_situ_and_mul",
        "quantization.sail_mxfp4",
        "moe.gemma4_routing",
        "moe.shared_expert_gate",
        "memory.adler32",
        "memory.row_compact",
        "kv_canary.plan.api",
        "kv_canary.write",
        "kv_canary.verify",
        "kv_canary.scatter_req_token_ids",
        "mm.process.resize",
        "speculative.row_argmax",
        "speculative.domino_rollout_fused",
        "sampling.topk",
    )
    for module in modules:
        tree = ast.parse(
            root.joinpath(*module.split(".")).with_suffix(".py").read_text()
        )
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name.startswith(("_", "can_", "is_", "use_")) or node.name in (
                "make_name",
                "max_width",
            ):
                continue
            assert f"sglang.kernels.ops.{module}:{node.name}" in targets


@pytest.mark.parametrize(
    "sm, expected",
    [
        ((9, 0), False),
        ((10, 0), True),
        ((10, 3), True),
        ((10, 7), True),
        ((12, 0), False),
    ],
)
def test_fp8_fused_a_gemm_registered_architecture_boundaries(sm, expected):
    spec = K.registry.get_backend("gemm.dsv3_fused_a_gemm_fp8", KernelBackend.JIT)
    platform = PlatformInfo(
        device_type="cuda", cuda_arch_major=sm[0], cuda_arch_minor=sm[1]
    )
    assert K.capabilities_satisfied(spec.capabilities, platform) is expected
    assert not K.capabilities_satisfied(spec.capabilities, _CPU)


def test_wo_a_bf16_bmm_sail_requires_sm80():
    spec = K.registry.get_backend("gemm.wo_a_bf16_bmm_bf16_sail", KernelBackend.TRITON)
    assert spec.capabilities == frozenset({Cap.cuda(min_sm=(8, 0))})
    for sm, expected in (
        ((7, 5), False),
        ((8, 0), True),
        ((8, 9), True),
        ((9, 0), True),
    ):
        platform = PlatformInfo(
            device_type="cuda", cuda_arch_major=sm[0], cuda_arch_minor=sm[1]
        )
        assert K.capabilities_satisfied(spec.capabilities, platform) is expected
    assert not K.capabilities_satisfied(spec.capabilities, _CPU)


def test_convrot_int8_specs_match_wrapper_capabilities():
    """The gemm group cannot import the wrapper, so this pins its three registry
    entries to the wrapper's SUPPORTED_CAPABILITIES table."""
    from sglang.kernels.ops.gemm import convrot_int8

    expected = frozenset(
        Cap.cuda(min_sm=sm, max_sm=sm) for sm in convrot_int8.SUPPORTED_CAPABILITIES
    )
    for op in (
        "gemm.convrot_rotate_quantize_activation",
        "gemm.convrot_int8_fused_linear",
        "gemm.convrot_int8_linear_prequant",
    ):
        spec = K.registry.get_backend(op, KernelBackend.JIT)
        assert spec.capabilities == expected, op


def test_deep_select_spec_matches_wrapper_architectures():
    """The group cannot import the wrapper, so this is the only link between the two SM lists."""
    from sglang.kernels.ops.attention import deep_select

    spec = K.registry.get_backend("attention.deep_select_topk", KernelBackend.JIT)
    assert spec.capabilities == frozenset(
        Cap.cuda(min_sm=sm, max_sm=sm) for sm in deep_select.SUPPORTED_CUDA_ARCHS
    )


@pytest.mark.parametrize("warm_cache", [False, True])
def test_kernel_resolution_torch_compile_fullgraph(monkeypatch, tmp_path, warm_cache):
    import torch

    from sglang.kernels.ops.quantization import sgl_per_token_quant_fp8

    # Exercise the production wrapper and lazy import with a CPU implementation
    # of its in-place ABI. No PPU or sgl_kernel wheel is needed for this test.
    module_name = "_sglang_test_compile_quant_kernel"
    (tmp_path / f"{module_name}.py").write_text(
        "def quantize(x, output_q, output_s):\n"
        "    output_q.copy_(x * 2)\n"
        "    output_s.fill_(3)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    registry = K.KernelRegistry()
    registry.register(
        K.KernelSpec(
            op="quantization.sgl_per_token_quant_fp8",
            backend=KernelBackend.JIT,
            target=f"{module_name}:quantize",
        )
    )
    monkeypatch.setattr(sel, "registry", registry)
    sel.clear_cache()
    torch._dynamo.reset()
    try:
        if warm_cache:
            sel.get_kernel("quantization.sgl_per_token_quant_fp8", KernelBackend.JIT)
        else:
            assert module_name not in sys.modules

        def quantize(x):
            output_q = torch.empty_like(x)
            output_s = x.new_empty((x.shape[0], 1))
            sgl_per_token_quant_fp8(x, output_q, output_s)
            return output_q, output_s

        compiled = torch.compile(quantize, backend="aot_eager", fullgraph=True)
        for rows in (3, 3, 7):
            x = torch.randn(rows, 16)
            output_q, output_s = compiled(x)
            torch.testing.assert_close(output_q, x * 2)
            torch.testing.assert_close(output_s, x.new_full((rows, 1), 3))
        assert module_name in sys.modules
    finally:
        torch._dynamo.reset()
        sel.clear_cache()
        sys.modules.pop(module_name, None)


def test_kernel_cache_preserves_backend_and_clears(monkeypatch):
    registry = K.KernelRegistry()
    for backend, target in (
        (KernelBackend.AOT, "operator:neg"),
        (KernelBackend.TORCH, "operator:pos"),
    ):
        registry.register(K.KernelSpec(op="test.sign", backend=backend, target=target))
    monkeypatch.setattr(sel, "registry", registry)
    original_select = sel.select_kernel
    selections = []

    def select(op, backend=None):
        selections.append((op, backend))
        return original_select(op, backend)

    monkeypatch.setattr(sel, "select_kernel", select)
    sel.clear_cache()
    try:
        for _ in range(2):
            assert sel.get_kernel("test.sign", KernelBackend.AOT)(2) == -2
            assert sel.get_kernel("test.sign", KernelBackend.TORCH)(2) == 2
        assert len(selections) == 2
        sel.clear_cache()
        assert sel.get_kernel("test.sign", KernelBackend.AOT)(2) == -2
        assert len(selections) == 3
    finally:
        sel.clear_cache()


@pytest.mark.parametrize("warm_cache", [False, True])
@pytest.mark.parametrize("pause_before_resolve", [False, True])
def test_kernel_cache_clear_during_lookup(
    monkeypatch, warm_cache, pause_before_resolve
):
    import operator
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    registry = K.KernelRegistry()
    registry.register(
        K.KernelSpec(
            op="test.concurrent_neg",
            backend=KernelBackend.AOT,
            target="operator:neg",
        )
    )
    monkeypatch.setattr(sel, "registry", registry)
    original_select = sel.select_kernel
    selections = []

    def select(op, backend=None):
        selections.append((op, backend))
        return original_select(op, backend)

    monkeypatch.setattr(sel, "select_kernel", select)
    sel.clear_cache()
    try:
        if warm_cache:
            sel.get_kernel("test.concurrent_neg", KernelBackend.AOT)

        original_resolve = sel._resolve
        paused = Event()
        resume = Event()

        def pause():
            paused.set()
            assert resume.wait(timeout=10), "cache-clear thread did not resume lookup"

        def resolve(*args):
            if pause_before_resolve:
                pause()
            original_resolve(*args)
            if not pause_before_resolve:
                pause()

        monkeypatch.setattr(sel, "_resolve", resolve)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                sel.get_kernel, "test.concurrent_neg", KernelBackend.AOT
            )
            try:
                assert paused.wait(timeout=10), "lookup did not reach the pause point"
                sel.clear_cache()
            finally:
                resume.set()
            assert pending.result(timeout=10) is operator.neg

        monkeypatch.setattr(sel, "_resolve", original_resolve)
        # The in-flight lookup must not populate the new cache after a clear.
        # A fresh lookup resolves once, and subsequent lookups reuse it.
        for _ in range(2):
            assert (
                sel.get_kernel("test.concurrent_neg", KernelBackend.AOT) is operator.neg
            )
        assert len(selections) == 2
    finally:
        sel.clear_cache()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
