"""CPU unit tests for decoupled vectorized row-index fill in ep_scatter."""

import ast
import inspect
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.kernels.ops.moe import ep_moe_kernels
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestEpScatterSailFill(CustomTestCase):
    def _make_sail_inputs(self, num_experts=16, num_tokens=4, topk=8, total_rows=32):
        return dict(
            recv_x=torch.empty((num_tokens, 256), dtype=torch.bfloat16),
            recv_topk=torch.zeros((num_tokens, topk), dtype=torch.int32),
            num_recv_tokens_per_expert=torch.zeros((num_experts,), dtype=torch.int32),
            expert_start_loc=torch.empty((num_experts,), dtype=torch.int32),
            output_tensor=torch.empty((total_rows, 256), dtype=torch.bfloat16),
            m_indices=torch.empty((total_rows,), dtype=torch.int32),
            output_index=torch.empty((num_tokens, topk), dtype=torch.int32),
            recv_x_scale=None,
            output_tensor_scale=None,
        )

    def test_decouples_block_e_and_fill_block_m(self):
        for block_e, total_rows in ((1, 37), (64, 64), (128, 128)):
            with self.subTest(block_e=block_e, total_rows=total_rows):
                k1_launch, k2_launch = Mock(), Mock()
                k1, k2 = MagicMock(), MagicMock()
                k1.__getitem__ = Mock(return_value=k1_launch)
                k2.__getitem__ = Mock(return_value=k2_launch)
                inputs = self._make_sail_inputs(total_rows=total_rows)
                with (
                    patch.object(ep_moe_kernels, "_fwd_kernel_ep_scatter_1_sail", k1),
                    patch.object(
                        ep_moe_kernels, "_fwd_kernel_ep_scatter_2_optimal_sail", k2
                    ),
                ):
                    ep_moe_kernels.ep_scatter_sail(**inputs, BLOCK_E=block_e)

                k1.__getitem__.assert_called_once_with((16,))
                k1_launch.assert_called_once()
                kw = k1_launch.call_args.kwargs
                self.assertEqual(kw["BLOCK_E"], block_e)
                self.assertEqual(kw["FILL_BLOCK_M"], 128)
                self.assertEqual(kw["num_warps"], 4)
                # Default num_valid_tokens_per_expert falls back to recv counts.
                self.assertIs(
                    k1_launch.call_args.args[1], inputs["num_recv_tokens_per_expert"]
                )
                k2_launch.assert_called_once()
                self.assertEqual(k2_launch.call_args.kwargs["num_warps"], 8)

    def test_ep_scatter_preserves_k2_warps_and_vectorizes_k1(self):
        num_experts, num_tokens, topk, total_rows = 16, 4, 8, 128
        k1_launch, k2_launch = Mock(), Mock()
        k1, k2 = MagicMock(), MagicMock()
        k1.__getitem__ = Mock(return_value=k1_launch)
        k2.__getitem__ = Mock(return_value=k2_launch)
        counts = torch.zeros((num_experts,), dtype=torch.int32)
        with (
            patch.object(ep_moe_kernels, "_fwd_kernel_ep_scatter_1", k1),
            patch.object(ep_moe_kernels, "_fwd_kernel_ep_scatter_2", k2),
        ):
            ep_moe_kernels.ep_scatter(
                recv_x=torch.empty((num_tokens, 256), dtype=torch.bfloat16),
                recv_x_scale=None,
                recv_topk=torch.zeros((num_tokens, topk), dtype=torch.int32),
                num_recv_tokens_per_expert=counts,
                num_valid_tokens_per_expert=counts,
                expert_start_loc=torch.empty((num_experts,), dtype=torch.int32),
                output_tensor=torch.empty((total_rows, 256), dtype=torch.bfloat16),
                output_tensor_scale=None,
                m_indices=torch.empty((total_rows,), dtype=torch.int32),
                output_index=torch.empty((num_tokens, topk), dtype=torch.int32),
                expert_alignment=128,
            )

        self.assertEqual(k1_launch.call_args.kwargs["FILL_BLOCK_M"], 128)
        self.assertEqual(k1_launch.call_args.kwargs["num_warps"], 4)
        self.assertEqual(k2_launch.call_args.kwargs["num_warps"], 8)

    def test_alignment_guard_and_backward_compatible_signature(self):
        sig = inspect.signature(ep_moe_kernels.ep_scatter_sail)
        self.assertEqual(
            list(sig.parameters.keys()),
            [
                "recv_x",
                "recv_topk",
                "num_recv_tokens_per_expert",
                "expert_start_loc",
                "output_tensor",
                "m_indices",
                "output_index",
                "recv_x_scale",
                "output_tensor_scale",
                "BLOCK_E",
                "BLOCK_D",
                "is_block_wise",
                "num_valid_tokens_per_expert",
            ],
        )
        self.assertEqual(sig.parameters["BLOCK_E"].default, 128)

        k1 = MagicMock()
        k1.__getitem__ = Mock(return_value=Mock())
        with patch.object(ep_moe_kernels, "_fwd_kernel_ep_scatter_1_sail", k1):
            with self.assertRaises(AssertionError):
                ep_moe_kernels.ep_scatter_sail(
                    **self._make_sail_inputs(total_rows=130), BLOCK_E=128
                )
        k1.__getitem__.assert_not_called()

    def test_kernel_contract_uses_fill_block_m_and_tail_mask(self):
        for kernel_name in (
            "_fwd_kernel_ep_scatter_1",
            "_fwd_kernel_ep_scatter_1_sail",
        ):
            with self.subTest(kernel=kernel_name):
                kernel_obj = getattr(ep_moe_kernels, kernel_name)
                tree = ast.parse(kernel_obj.src)
                k1_node = tree.body[0]
                self.assertIsInstance(k1_node, ast.FunctionDef)
                self.assertEqual(k1_node.name, kernel_name)
                arg_names = [arg.arg for arg in k1_node.args.args]
                self.assertIn("BLOCK_E", arg_names)
                self.assertIn("FILL_BLOCK_M", arg_names)
                default_map = dict(
                    zip(arg_names[-len(k1_node.args.defaults) :], k1_node.args.defaults)
                )
                self.assertIsInstance(default_map["FILL_BLOCK_M"], ast.Constant)
                self.assertEqual(default_map["FILL_BLOCK_M"].value, 128)

                # Ensure arange and loop step use FILL_BLOCK_M (not BLOCK_E)
                # and mask stores.
                arange_calls = [
                    node
                    for node in ast.walk(k1_node)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "arange"
                ]
                arange_widths = [
                    arg.id
                    for call in arange_calls
                    for arg in call.args
                    if isinstance(arg, ast.Name)
                ]
                self.assertNotIn("BLOCK_E", arange_widths)
                self.assertIn("FILL_BLOCK_M", arange_widths)

                for_nodes = [
                    node for node in ast.walk(k1_node) if isinstance(node, ast.For)
                ]
                self.assertEqual(len(for_nodes), 1)
                range_iter = for_nodes[0].iter
                self.assertIsInstance(range_iter, ast.Call)
                self.assertEqual(ast.unparse(range_iter.func), "tl.range")
                self.assertGreaterEqual(len(range_iter.args), 3)
                self.assertEqual(ast.unparse(range_iter.args[2]), "FILL_BLOCK_M")
                loop_store_calls = [
                    node
                    for node in ast.walk(for_nodes[0])
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "store"
                ]
                self.assertEqual(len(loop_store_calls), 1)
                mask_kw = next(
                    kw.value for kw in loop_store_calls[0].keywords if kw.arg == "mask"
                )
                self.assertEqual(
                    ast.unparse(mask_kw), "offsets < cur_expert_padded_token_num"
                )
                self.assertEqual(
                    ast.unparse(loop_store_calls[0].args[1]),
                    "tl.where(offsets < cur_expert_valid_token_num, cur_expert, -1)",
                )


if __name__ == "__main__":
    unittest.main()
