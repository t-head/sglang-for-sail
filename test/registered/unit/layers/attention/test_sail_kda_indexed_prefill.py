import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.sail.attention import kda_flashkda
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class TestSailKdaIndexedPrefill(CustomTestCase):
    def test_sail_convolutions_reuse_the_batch_prefix_mask(self):
        from sglang.srt.hardware_backend.sail.attention.kda_backend import (
            SailKDAAttnBackend,
        )
        from sglang.srt.layers.attention.linear import kda_backend
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
        from sglang.srt.model_executor.forward_mode import ForwardMode

        indices = torch.tensor([1, 2], dtype=torch.int32)
        backend = object.__new__(SailKDAAttnBackend)
        backend.kernel_dispatcher = SimpleNamespace(
            prefill_backend=SimpleNamespace(is_flashinfer=lambda: False)
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens=torch.tensor([0, 5]),
            extend_seq_lens_cpu=[1, 1],
        )
        layer = SimpleNamespace(q_dim=2, k_dim=2, v_dim=2, conv_weights=None, bias=None)
        mixed_qkv = torch.zeros((2, 6))

        def init(owner, _batch):
            owner.forward_metadata = ForwardMetadata(
                mamba_cache_indices=indices,
                query_start_loc=torch.tensor([0, 1, 2]),
            )

        seen = []

        def conv(x, *_args, has_initial_state, **_kwargs):
            seen.append(has_initial_state)
            return x

        with (
            patch.object(kda_backend.KDAAttnBackend, "init_forward_metadata", init),
            patch.object(kda_backend, "causal_conv1d_fn", side_effect=conv),
        ):
            backend.init_forward_metadata(batch)
            backend._convolve_prefill(layer, batch, mixed_qkv, None, indices)
            backend._convolve_prefill(layer, batch, mixed_qkv, None, indices)
            self.assertIs(seen[0], seen[1])
            self.assertEqual(seen[0].tolist(), [False, True])

            batch.extend_prefix_lens = torch.tensor([7, 0])
            backend.init_forward_metadata(batch)
            backend._convolve_prefill(layer, batch, mixed_qkv, None, indices)
            self.assertIsNot(seen[2], seen[0])
            self.assertEqual(seen[2].tolist(), [True, False])

    def test_prefill_reuses_host_offsets_for_indexed_and_compact_state(self):
        query = torch.ones((1, 5, 1, 2), dtype=torch.bfloat16)
        offsets = torch.tensor([0, 3, 5], dtype=torch.int32)
        slots = torch.tensor([1, 3], dtype=torch.int32)

        def new_metadata():
            return SimpleNamespace(
                pla_prefill_host_offsets=None, pla_prefill_indexed_state_eligible=None
            )

        metadata = new_metadata()
        pool = torch.zeros((4, 1, 2, 2))
        kernel = kda_flashkda.SailFlashKDAKernel()
        launches = []

        def prefill(**kwargs):
            launches.append(kwargs)
            kwargs["out"].copy_(kwargs["v"])
            if "state_pool" in kwargs:
                self.assertIs(kwargs["state_pool"], pool)
                kwargs["state_pool"][kwargs["state_indices"]] += 1
            else:
                kwargs["final_state"].copy_(kwargs["initial_state"] + 1)

        def extend(
            req_slots, seq_lens=(3, 2), forward_metadata=metadata, state_pool=pool
        ):
            return kernel.extend(
                query,
                query,
                query,
                query,
                torch.zeros((1, 5, 1)),
                ssm_states=state_pool,
                cache_indices=slots,
                query_start_loc=offsets,
                A_log=torch.zeros(1),
                lower_bound=-5.0,
                beta_is_raw=True,
                extend_seq_lens_cpu=seq_lens,
                req_pool_indices_cpu=req_slots,
                forward_metadata=forward_metadata,
            )

        with (
            patch.object(kda_flashkda.sail_kda, "pla_enabled", return_value=True),
            patch.object(
                kda_flashkda.sail_kda,
                "supports_prefill_host_offsets",
                return_value=True,
            ) as supports_host_offsets,
            patch.object(
                kda_flashkda.sail_kda, "supports_indexed_prefill", return_value=True
            ) as supports_indexed,
            patch.object(kda_flashkda.sail_kda, "prefill", side_effect=prefill),
        ):
            torch.testing.assert_close(extend(slots), query)
            torch.testing.assert_close(extend(slots, seq_lens=None), query)
            self.assertEqual(launches[0]["raw_cu_seqlens"], (0, 3, 5))
            self.assertIs(launches[0]["raw_cu_seqlens"], launches[1]["raw_cu_seqlens"])
            duplicate = new_metadata()
            extend(torch.tensor([1, 1]), forward_metadata=duplicate)
            self.assertIn("initial_state", launches[-1])
            self.assertEqual(launches[-1]["raw_cu_seqlens"], (0, 3, 5))
            self.assertFalse(duplicate.pla_prefill_indexed_state_eligible)

            # Strided pools use compact state with the same host plan across layers.
            backing = torch.zeros((4, 2, 1, 2, 2))
            strided_pool = backing[:, 0]
            compact = new_metadata()
            for seq_lens in ((3, 2), None):
                output = extend(
                    slots, seq_lens, forward_metadata=compact, state_pool=strided_pool
                )
                torch.testing.assert_close(output, query)
                self.assertIn("initial_state", launches[-1])
                self.assertEqual(launches[-1]["raw_cu_seqlens"], (0, 3, 5))
                self.assertIs(launches[-1]["cu_seqlens"], offsets)
            self.assertIs(
                launches[-2]["raw_cu_seqlens"], launches[-1]["raw_cu_seqlens"]
            )
            self.assertEqual(strided_pool[:, 0, 0, 0].tolist(), [0.0, 2.0, 0.0, 2.0])
            self.assertEqual(torch.count_nonzero(backing[:, 1]).item(), 0)

            supports_indexed.return_value = False
            extend(slots)
            self.assertIn("initial_state", launches[-1])
            self.assertEqual(launches[-1]["raw_cu_seqlens"], (0, 3, 5))

            with patch.object(
                kda_flashkda, "is_in_breakable_cuda_graph", return_value=True
            ):
                extend(slots, state_pool=strided_pool)
                self.assertNotIn("raw_cu_seqlens", launches[-1])

            supports_host_offsets.return_value = False
            extend(slots, state_pool=strided_pool)
            self.assertNotIn("raw_cu_seqlens", launches[-1])
            self.assertEqual(launches[-1]["cu_seqlens"].dtype, torch.int64)

        self.assertEqual(pool[:, 0, 0, 0].tolist(), [0.0, 4.0, 0.0, 4.0])
        self.assertEqual(strided_pool[:, 0, 0, 0].tolist(), [0.0, 4.0, 0.0, 4.0])


if __name__ == "__main__":
    unittest.main()
