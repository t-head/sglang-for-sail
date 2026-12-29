"""CPU regression coverage for padded linear-attention inputs and outputs."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.radix_linear_attention as radix_linear_attention
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _FakeAttentionBackend:
    def forward(
        self,
        *,
        layer,
        forward_batch,
        mixed_qkv,
        a,
        b,
        linear_attn_output=None,
    ):
        del layer
        torch.testing.assert_close(forward_batch.out_cache_loc, torch.arange(3))
        assert mixed_qkv.shape[0] == 3
        assert a.shape[0] == 3
        assert b.shape[0] == 3
        if linear_attn_output is None:
            return torch.full((1, 3, 2, 4), 5.0)
        linear_attn_output.fill_(5.0)
        return linear_attn_output


class _FailingAttentionBackend:
    def forward(self, **kwargs):
        del kwargs
        raise RuntimeError("backend failure")


class _ExtendMode:
    def is_extend(self):
        return True

    def is_target_verify(self):
        return False


class _TargetVerifyMode:
    def is_extend(self):
        return True

    def is_target_verify(self):
        return True


class _PhysicalAttentionBackend:
    def forward(self, *, layer, forward_batch, mixed_qkv, a, b):
        del layer, forward_batch
        assert mixed_qkv.shape[0] == 5
        assert a.shape[0] == 5
        assert b.shape[0] == 5
        return torch.full((1, 5, 2, 4), 9.0)


class TestRadixLinearAttentionPadding(CustomTestCase):
    def test_graph_dispatch_distinguishes_prefill_decode_and_verify(self):
        layer = radix_linear_attention.RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        for mode, extend, verify in (
            ("prefill", True, False),
            ("decode", False, False),
            ("verify", True, True),
        ):
            for breakable, full in ((False, False), (True, False), (False, True)):
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(
                        is_extend=lambda: extend,
                        is_target_verify=lambda: verify,
                        is_extend_without_speculative=lambda: extend and not verify,
                    ),
                    global_num_token_non_padded_cpu=3,
                    out_cache_loc=torch.arange(3),
                )
                with (
                    self.subTest(mode=mode, breakable=breakable, full=full),
                    prefill_graph_scope(full_graph=full),
                    patch.object(
                        radix_linear_attention,
                        "is_in_breakable_cuda_graph",
                        return_value=breakable,
                    ),
                    patch.object(
                        radix_linear_attention,
                        "is_in_full_prefill_graph",
                        return_value=full,
                    ),
                    patch.object(
                        radix_linear_attention,
                        "get_attn_backend",
                        return_value=_FakeAttentionBackend(),
                    ),
                    patch.object(
                        radix_linear_attention,
                        "_linear_extend_in_graph",
                        return_value=False,
                    ),
                    patch.object(layer, "_eager_linear_attention") as eager,
                ):
                    layer.forward(
                        batch, torch.zeros(3, 8), torch.zeros(3, 2), torch.zeros(3, 2)
                    )
                    self.assertEqual(
                        eager.called, extend and (full or (breakable and not verify))
                    )

    def test_decode_bcg_without_prefill_scope_uses_backend(self):

        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DLLM_EXTEND,
        ):
            batch = SimpleNamespace(
                forward_mode=mode,
                global_num_token_non_padded_cpu=3,
                out_cache_loc=torch.arange(3),
            )
            with (
                self.subTest(mode=mode),
                patch.object(
                    radix_linear_attention,
                    "is_in_breakable_cuda_graph",
                    return_value=True,
                ),
                patch.object(
                    radix_linear_attention,
                    "get_attn_backend",
                    return_value=_FakeAttentionBackend(),
                ),
                patch.object(layer, "_eager_linear_attention") as eager,
            ):
                out = layer(
                    batch, torch.zeros(3, 8), torch.zeros(3, 2), torch.zeros(3, 2)
                )
                eager.assert_not_called()
                torch.testing.assert_close(out, torch.full((1, 3, 2, 4), 5.0))

    def test_linear_extend_in_graph_does_not_create_an_eager_break(self):
        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_extend=lambda: True,
                is_extend_without_speculative=lambda: True,
            ),
            global_num_token_non_padded_cpu=3,
            out_cache_loc=torch.arange(3),
        )
        with (
            prefill_graph_scope(full_graph=False),
            patch.object(
                radix_linear_attention, "is_in_breakable_cuda_graph", return_value=True
            ),
            patch.object(
                radix_linear_attention, "_linear_extend_in_graph", return_value=True
            ),
            patch.object(
                radix_linear_attention,
                "get_attn_backend",
                return_value=_FakeAttentionBackend(),
            ),
            patch.object(layer, "_eager_linear_attention") as eager,
        ):
            out = layer(batch, torch.zeros(3, 8), torch.zeros(3, 2), torch.zeros(3, 2))
        eager.assert_not_called()
        torch.testing.assert_close(out, torch.full((1, 3, 2, 4), 5.0))

    def test_eager_padded_input_is_sliced_and_output_shape_is_restored(self):
        layer = radix_linear_attention.RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        original_out_cache_loc = torch.arange(5)
        forward_batch = SimpleNamespace(
            forward_mode=_ExtendMode(),
            global_num_token_non_padded_cpu=3,
            out_cache_loc=original_out_cache_loc,
        )

        with (
            patch.object(
                radix_linear_attention,
                "is_in_full_prefill_graph",
                return_value=False,
            ),
            patch.object(
                radix_linear_attention,
                "get_attn_backend",
                return_value=_FakeAttentionBackend(),
            ),
        ):
            output = layer.forward(
                forward_batch=forward_batch,
                mixed_qkv=torch.zeros((5, 8)),
                a=torch.zeros((5, 2)),
                b=torch.zeros((5, 2)),
            )

        torch.testing.assert_close(output[:, :3], torch.full((1, 3, 2, 4), 5.0))
        torch.testing.assert_close(output[:, 3:], torch.zeros((1, 2, 2, 4)))
        self.assertIs(forward_batch.out_cache_loc, original_out_cache_loc)

    def test_target_verify_keeps_physical_rows_matching_its_metadata(self):
        layer = radix_linear_attention.RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        original_out_cache_loc = torch.arange(5)
        forward_batch = SimpleNamespace(
            forward_mode=_TargetVerifyMode(),
            global_num_token_non_padded_cpu=3,
            out_cache_loc=original_out_cache_loc,
        )

        with (
            patch.object(
                radix_linear_attention,
                "is_in_full_prefill_graph",
                return_value=False,
            ),
            patch.object(
                radix_linear_attention,
                "get_attn_backend",
                return_value=_PhysicalAttentionBackend(),
            ),
        ):
            output = layer.forward(
                forward_batch=forward_batch,
                mixed_qkv=torch.zeros((5, 8)),
                a=torch.zeros((5, 2)),
                b=torch.zeros((5, 2)),
            )

        torch.testing.assert_close(output, torch.full((1, 5, 2, 4), 9.0))
        self.assertIs(forward_batch.out_cache_loc, original_out_cache_loc)

    def test_eager_backend_failure_restores_out_cache_loc(self):
        layer = radix_linear_attention.RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        original_out_cache_loc = torch.arange(5)
        forward_batch = SimpleNamespace(
            forward_mode=_ExtendMode(),
            global_num_token_non_padded_cpu=3,
            out_cache_loc=original_out_cache_loc,
        )

        with (
            patch.object(
                radix_linear_attention,
                "is_in_full_prefill_graph",
                return_value=False,
            ),
            patch.object(
                radix_linear_attention,
                "get_attn_backend",
                return_value=_FailingAttentionBackend(),
            ),
            self.assertRaisesRegex(RuntimeError, "backend failure"),
        ):
            layer.forward(
                forward_batch=forward_batch,
                mixed_qkv=torch.zeros((5, 8)),
                a=torch.zeros((5, 2)),
                b=torch.zeros((5, 2)),
            )

        self.assertIs(forward_batch.out_cache_loc, original_out_cache_loc)

    def test_norm_ownership_and_strided_z_for_real_prefix(self):
        from sglang.srt.layers.attention.linear import gdn_backend

        class Norm:
            weight = torch.ones(4)
            eps = 1e-6
            norm_before_gate = True
            activation = "sigmoid"
            group_size = None
            bias = None

            def __init__(self):
                self.calls = 0

            def __call__(self, x, z):
                self.calls += 1
                return x + z.reshape_as(x)

        class Backend:
            def __init__(self, fused):
                self.fused = fused
                self.calls = 0

            def can_fuse_chunk_output_norm(self, layer, batch, x, a, b, output_norm):
                z, _, _ = output_norm
                self.assert_prefix(x, a, b, z)
                return self.fused

            @staticmethod
            def assert_prefix(x, a, b, z):
                assert x.shape[0] == a.shape[0] == b.shape[0] == z.shape[0] == 3
                assert z.stride(0) == 12

            def forward(self, *, mixed_qkv, a, b, linear_attn_output, **kwargs):
                self.calls += 1
                raw = torch.full_like(linear_attn_output, 5.0)
                if "output_norm" in kwargs:
                    z, _, _ = kwargs["output_norm"]
                    self.assert_prefix(mixed_qkv, a, b, z)
                    raw = raw + z.unsqueeze(0)
                return raw

        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        for fused in (False, True):
            for physical, real_count in ((3, None), (5, 3)):
                backend, norm = Backend(fused), Norm()
                original = torch.arange(physical)
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    global_num_token_non_padded_cpu=real_count,
                    out_cache_loc=original,
                )
                z = torch.ones(physical, 3, 4)[:, 1:]
                with (
                    self.subTest(fused=fused, physical=physical),
                    patch.object(gdn_backend, "GDNAttnBackend", Backend),
                    patch.object(
                        radix_linear_attention, "get_attn_backend", return_value=backend
                    ),
                ):
                    output = layer(
                        batch,
                        torch.zeros(physical, 8),
                        torch.zeros(physical, 2),
                        torch.zeros(physical, 2),
                        output_norm=(z, norm),
                    )
                torch.testing.assert_close(output[:, :3], torch.full((1, 3, 2, 4), 6.0))
                torch.testing.assert_close(
                    output[:, 3:], torch.zeros(1, physical - 3, 2, 4)
                )
                self.assertEqual(norm.calls, int(not fused))
                self.assertEqual(backend.calls, 1)
                self.assertIs(batch.out_cache_loc, original)

    def test_bcg_eager_callback_rechecks_live_norm_eligibility(self):
        from sglang.srt.layers.attention.linear import gdn_backend

        class Norm:
            weight = torch.ones(4)
            eps = 1e-6
            norm_before_gate = True
            activation = "sigmoid"
            group_size = None
            bias = None

            def __init__(self):
                self.calls = 0

            def __call__(self, x, z):
                self.calls += 1
                return x + z.reshape_as(x)

        class Backend:
            fused = True
            updates = 0

            def can_fuse_chunk_output_norm(self, layer, batch, x, a, b, norm_args):
                assert x.shape[0] == batch.global_num_token_non_padded_cpu
                return self.fused

            def forward(self, *, mixed_qkv, linear_attn_output, **kwargs):
                self.updates += 1
                raw = torch.full_like(linear_attn_output, 5.0)
                if "output_norm" in kwargs:
                    raw += kwargs["output_norm"][0].unsqueeze(0)
                return raw

        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        backend, norm = Backend(), Norm()
        z = torch.ones(5, 3, 4)[:, 1:]
        output = torch.full((1, 5, 2, 4), float("nan"))
        for real, fused, norm_calls, updates in (
            (3, True, 0, 1),
            (1, False, 1, 2),
            (0, True, 1, 2),
            (3, True, 1, 3),
        ):
            backend.fused = fused
            original = torch.arange(5)
            batch = SimpleNamespace(
                global_num_token_non_padded_cpu=real, out_cache_loc=original
            )
            with (
                self.subTest(real=real, fused=fused),
                patch.object(gdn_backend, "GDNAttnBackend", Backend),
                patch.object(
                    radix_linear_attention, "get_attn_backend", return_value=backend
                ),
                patch.object(
                    radix_linear_attention, "get_forward_batch", return_value=batch
                ),
            ):
                layer._eager_linear_attention(
                    torch.zeros(5, 8),
                    torch.zeros(5, 2),
                    torch.zeros(5, 2),
                    output,
                    (z, norm),
                )
            torch.testing.assert_close(
                output[:, :real], torch.full((1, real, 2, 4), 6.0)
            )
            torch.testing.assert_close(output[:, real:], torch.zeros(1, 5 - real, 2, 4))
            self.assertEqual(norm.calls, norm_calls)
            self.assertEqual(backend.updates, updates)
            self.assertIs(batch.out_cache_loc, original)

    def test_fully_masked_norm_request_does_not_call_backend_or_norm(self):
        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            global_num_token_non_padded_cpu=0,
            out_cache_loc=torch.arange(5),
        )

        def norm(*args):
            self.fail("An empty batch must not run normalization")

        with patch.object(
            radix_linear_attention,
            "get_attn_backend",
            side_effect=AssertionError("An empty batch must not run the backend"),
        ):
            output = layer(
                batch,
                torch.zeros(5, 8),
                torch.zeros(5, 2),
                torch.zeros(5, 2),
                output_norm=(torch.zeros(5, 2, 4), norm),
            )
        torch.testing.assert_close(output, torch.zeros(1, 5, 2, 4))

    def test_norm_owned_backend_failure_is_not_retried(self):
        from unittest.mock import Mock

        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        original = torch.arange(5)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            global_num_token_non_padded_cpu=3,
            out_cache_loc=original,
        )
        norm = Mock(weight=torch.ones(4), eps=1e-6)
        backend = _FailingAttentionBackend()
        with (
            patch.object(backend, "forward", wraps=backend.forward) as forward,
            patch.object(
                radix_linear_attention, "get_attn_backend", return_value=backend
            ),
            self.assertRaisesRegex(RuntimeError, "backend failure"),
        ):
            layer(
                batch,
                torch.zeros(5, 8),
                torch.zeros(5, 2),
                torch.zeros(5, 2),
                output_norm=(torch.zeros(5, 2, 4), norm),
            )
        self.assertEqual(forward.call_count, 1)
        norm.assert_not_called()
        self.assertIs(batch.out_cache_loc, original)

    def test_padded_output_tail_is_initialized(self):
        for padded_num_tokens in (3, 5):
            with self.subTest(padded_num_tokens=padded_num_tokens):
                original_out_cache_loc = torch.arange(padded_num_tokens)
                forward_batch = SimpleNamespace(
                    global_num_token_non_padded_cpu=3,
                    out_cache_loc=original_out_cache_loc,
                )
                context = SimpleNamespace(
                    forward_batch=forward_batch,
                    attention_layers=[object()],
                )
                output = torch.full((1, padded_num_tokens, 2, 4), float("nan"))

                with (
                    patch.object(
                        radix_linear_attention,
                        "is_in_full_prefill_graph",
                        return_value=True,
                    ),
                    patch.object(
                        radix_linear_attention,
                        "get_attn_backend",
                        return_value=_FakeAttentionBackend(),
                    ),
                ):
                    radix_linear_attention._linear_attention_with_output_impl(
                        mixed_qkv=torch.zeros((padded_num_tokens, 8)),
                        a=torch.zeros((padded_num_tokens, 2)),
                        b=torch.zeros((padded_num_tokens, 2)),
                        output=output,
                        attention_layer=context.attention_layers[0],
                        forward_batch=forward_batch,
                    )

                torch.testing.assert_close(output[:, :3], torch.full((1, 3, 2, 4), 5.0))
                torch.testing.assert_close(
                    output[:, 3:],
                    torch.zeros((1, padded_num_tokens - 3, 2, 4)),
                )
                self.assertIs(forward_batch.out_cache_loc, original_out_cache_loc)


if __name__ == "__main__":
    import unittest

    unittest.main()
