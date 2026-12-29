# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSailGDNVerify(unittest.TestCase):
    def test_lossless_tuples_use_triton(self):
        from sglang.kernels.ops.attention.linear import (
            fused_sigmoid_gating_recurrent as op,
        )

        # Exercise dispatch without launching a kernel. An FP32 pool otherwise
        # qualifies for PLA even if the caller requests lossless tuple writes.
        q = torch.empty(1, 3, 2, 128, dtype=torch.bfloat16)
        gate = torch.empty(3, 2, dtype=q.dtype)
        args = dict(
            A_log=torch.empty(2),
            a=gate,
            dt_bias=torch.empty(2),
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=q,
            v=q,
            b=gate,
            initial_state_source=torch.empty(1, 2, 128, 128),
            initial_state_indices=torch.zeros(1, dtype=torch.int32),
            cu_seqlens=torch.tensor([0, 3], dtype=torch.int32),
            disable_state_update=True,
            intermediate_state_indices=torch.zeros(1, dtype=torch.int32),
            cache_steps=3,
        )
        buffers = dict(
            u_states_buffer=torch.empty(1, 3, 2, 128),
            k_states_buffer=torch.empty(1, 3, 2, 128),
            g_states_buffer=torch.empty(1, 3, 2),
        )
        # CPU CI has no PLA installation. Stub the lazy import used by dispatch.
        decode = ModuleType("pla.decode")
        pla = Mock()
        decode.fused_sigmoid_gating_delta_rule_forward_k_last = pla
        with (
            patch.object(op, "is_sail", return_value=True),
            patch.object(op, "is_arch_support_pdl", return_value=False),
            patch.object(op.envs.SGLANG_SAIL_PLA_CUDA, "get", return_value=True),
            patch.dict(sys.modules, {"pla.decode": decode}),
            patch.object(op, "fused_sigmoid_gating_delta_rule_update_kernel") as kernel,
        ):
            op.fused_sigmoid_gating_delta_rule_update(**args, **buffers)
            pla.assert_not_called()
            launch = kernel.__getitem__.return_value
            launch.assert_called_once()
            self.assertTrue(launch.call_args.kwargs["CACHE_U_TUPLES"])
            for key, tensor in buffers.items():
                self.assertIs(launch.call_args.kwargs[key], tensor)

            op.fused_sigmoid_gating_delta_rule_update(
                **args, intermediate_states_buffer=torch.empty(1, 3, 2, 128, 128)
            )
            pla.assert_called_once()
            launch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
