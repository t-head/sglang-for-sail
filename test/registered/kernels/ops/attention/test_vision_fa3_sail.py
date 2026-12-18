"""SAIL vision FA3 dispatch, optional dependency, and numerical regressions."""

import itertools
import os
import site
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import sglang
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")


def _reference(q, k, v, lengths, window_size=(-1, -1), sinks=None):
    """Compute noncausal attention independently for each sequence in FP32."""
    outputs = []
    start = 0
    for length in lengths:
        end = start + length
        query, key, value = [x[start:end].transpose(0, 1).float() for x in (q, k, v)]
        groups = query.shape[0] // key.shape[0]
        key = key.repeat_interleave(groups, dim=0)
        value = value.repeat_interleave(groups, dim=0)
        scores = (query @ key.transpose(-1, -2)) * q.shape[-1] ** -0.5
        if window_size != (-1, -1):
            positions = torch.arange(length, device=q.device)
            allowed = (positions[None, :] >= positions[:, None] - window_size[0]) & (
                positions[None, :] <= positions[:, None] + window_size[1]
            )
            scores.masked_fill_(~allowed, -torch.inf)
        if sinks is not None:
            # Sink logits enter the softmax denominator but contribute no values.
            sink_scores = sinks.float()[:, None, None].expand(-1, length, 1)
            scores = torch.cat((scores, sink_scores), dim=-1)
        probabilities = scores.softmax(dim=-1)[..., :length]
        outputs.append((probabilities @ value).transpose(0, 1))
        start = end
    return torch.cat(outputs)


@unittest.skipUnless(is_sail(), "Requires a SAIL PPU")
class TestVisionFA3Sail(CustomTestCase):
    def test_optional_dependency_isolation(self):
        """Load optional vendor dependencies only when SAIL FA3 is called."""
        # A fresh interpreter prevents prior tests from hiding eager imports.
        code = textwrap.dedent(
            """
            import builtins
            import sys
            import types
            from unittest.mock import patch
            import torch

            wrapper = "sglang.srt.hardware_backend.sail.attention.flash_attention"
            optional = (wrapper, "flash_attn_interface", "flash_attn_3", "sgl_fa3")
            original_import = builtins.__import__

            def guarded_import(name, *args, **kwargs):
                if any(name == p or name.startswith(p + ".") for p in optional):
                    raise ImportError("blocked_optional_fa3: " + name)
                return original_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=guarded_import):
                from sglang.srt.layers.attention import vision
                assert not any(name in sys.modules for name in optional)
                q, k, v = [
                    torch.randn(32, 4, 64, device="cuda", dtype=torch.bfloat16)
                    for _ in range(3)
                ]
                cu = torch.tensor([0, 32], device="cuda", dtype=torch.int32)
                metadata = vision.VisionAttentionMetadata(cu, cu[1:] - cu[:-1], 32)
                kwargs = dict(
                    bsz=1, seq_len=32, forward_metadata=metadata,
                    softmax_scale=64 ** -0.5,
                )
                out = vision.VisionTritonAttention()(q, k, v, cu, **kwargs)
                assert out.shape == q.shape and bool(out.isfinite().all())

                fa3 = vision.VisionFlash3Attention()
                assert wrapper not in sys.modules
                try:
                    fa3(q, k, v, cu, **kwargs)
                except ImportError as exc:
                    assert str(exc) == f"blocked_optional_fa3: {wrapper}", str(exc)
                else:
                    raise AssertionError("FA3 must resolve its optional dependency")

                marker = object()
                with patch.object(vision, "is_sail", return_value=False), patch.object(
                    vision, "flash_attn_varlen_func", return_value=marker
                ) as generic:
                    assert vision.flash_attn_func("q", "k", "v", ver=3) is marker
                    generic.assert_called_once_with("q", "k", "v")

                fake = types.ModuleType("sglang.kernels.ops.attention.flash_attention_v4")
                fake.flash_attn_varlen_func = lambda *args, **kwargs: marker
                with patch.dict(sys.modules, {fake.__name__: fake}), patch.object(
                    vision, "is_sail", side_effect=AssertionError("FA4 resolved SAIL FA3")
                ):
                    assert vision.flash_attn_func("q", "k", "v", ver=4) is marker
            print("optional_dependency_isolation: PASS")
            """
        )
        env = os.environ.copy()
        package_root = Path(sglang.__file__).resolve().parent.parent
        installed_roots = {
            Path(path).resolve()
            for path in (*site.getsitepackages(), site.getusersitepackages())
        }
        # Keep stdlib ahead of installed backports; only promote source checkouts.
        if package_root not in installed_roots:
            env["PYTHONPATH"] = (
                str(package_root) + os.pathsep + env.get("PYTHONPATH", "")
            )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("optional_dependency_isolation: PASS", result.stdout)

    @torch.inference_mode()
    def test_varlen_numerics(self):
        """Check both backends against FP32 attention across dtypes and QKV layouts."""
        from sglang.srt.layers.attention.vision import (
            VisionAttentionMetadata,
            VisionFlash3Attention,
            VisionTritonAttention,
        )

        torch.manual_seed(42)
        cases = itertools.product(
            (torch.bfloat16, torch.float16),
            (64, 72, 128, 256),
            ((32, 63), (128, 256)),
            (False, True),
        )
        for dtype, head_dim, lengths, strided in cases:
            with self.subTest(
                dtype=dtype, head_dim=head_dim, lengths=lengths, strided=strided
            ):
                heads = 16 if head_dim == 72 else 4
                packed = torch.randn(
                    sum(lengths), 3, heads, head_dim, device="cuda", dtype=dtype
                )
                q, k, v = packed.unbind(1)
                if not strided:
                    q, k, v = [x.contiguous() for x in (q, k, v)]
                cu = torch.tensor(
                    [0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32
                )
                metadata = VisionAttentionMetadata(cu, cu[1:] - cu[:-1], max(lengths))
                reference = _reference(q, k, v, lengths)
                tolerance = 0.02 if dtype == torch.bfloat16 else 0.002
                for backend in (VisionTritonAttention(), VisionFlash3Attention()):
                    with self.subTest(backend=type(backend).__name__):
                        out = backend(
                            q,
                            k,
                            v,
                            cu,
                            bsz=1,
                            seq_len=sum(lengths),
                            forward_metadata=metadata,
                            softmax_scale=head_dim**-0.5,
                        )
                        torch.testing.assert_close(
                            out.float(), reference, atol=tolerance, rtol=tolerance
                        )

    @torch.inference_mode()
    def test_gqa_window_and_sinks(self):
        """Check GQA numerics and window/sink forwarding through the SAIL wrapper."""
        from sglang.srt.hardware_backend.sail.attention import flash_attention
        from sglang.srt.layers.attention.vision import (
            VisionAttentionMetadata,
            VisionFlash3Attention,
        )

        torch.manual_seed(42)
        lengths = (17, 31)
        q = torch.randn(sum(lengths), 32, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(sum(lengths), 8, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        cu = torch.tensor(
            [0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32
        )
        metadata = VisionAttentionMetadata(cu, cu[1:] - cu[:-1], max(lengths))
        sink_logits = torch.linspace(-1, 2, 32, device="cuda", dtype=torch.bfloat16)
        backend = VisionFlash3Attention()

        for window, sinks in (
            ((-1, -1), None),
            ((4, 4), None),
            ((4, 4), sink_logits),
        ):
            with (
                self.subTest(window=window, sinks=sinks is not None),
                patch.object(
                    flash_attention,
                    "_fa_varlen_func",
                    wraps=flash_attention._fa_varlen_func,
                ) as vendor,
            ):
                out = backend(
                    q,
                    k,
                    v,
                    cu,
                    bsz=1,
                    seq_len=sum(lengths),
                    forward_metadata=metadata,
                    softmax_scale=64**-0.5,
                    window_size=window,
                    s_aux=sinks,
                )
                vendor.assert_called_once()
                self.assertEqual(vendor.call_args.kwargs["window_size"], window)
                self.assertIs(vendor.call_args.kwargs["s_aux"], sinks)
                torch.testing.assert_close(
                    out.float(),
                    _reference(q, k, v, lengths, window_size=window, sinks=sinks),
                    atol=0.02,
                    rtol=0.02,
                )

    @torch.inference_mode()
    def test_cuda_graph_replay(self):
        """Replay must use the updated query tensor after graph capture."""
        from sglang.srt.layers.attention.vision import (
            VisionAttentionMetadata,
            VisionFlash3Attention,
        )

        torch.manual_seed(42)
        packed = torch.randn(192, 3, 16, 72, device="cuda", dtype=torch.bfloat16)
        q, k, v = packed.unbind(1)
        cu = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
        metadata = VisionAttentionMetadata(cu, cu[1:] - cu[:-1], 128)
        backend = VisionFlash3Attention()

        def call():
            return backend(
                q,
                k,
                v,
                cu,
                bsz=1,
                seq_len=192,
                forward_metadata=metadata,
                softmax_scale=72**-0.5,
            )

        call()  # Resolve the lazy dependency and warm up before capture.
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = call()
        q.add_(0.1)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            captured.float(), _reference(q, k, v, (64, 128)), atol=0.02, rtol=0.02
        )


if __name__ == "__main__":
    unittest.main()
