import json
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe.physical_routing_simulation import simulate_physical_routing
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=15, suite="extra-test-1-gpu-ppu")


def expected(rows, k, physical, ep, shard, shards, layer, valid):
    row = torch.arange(rows, dtype=torch.int64)[:, None]
    col = torch.arange(k, dtype=torch.int64)[None, :]
    deal = (row * shards + shard) * k + col + layer
    result = (deal % ep) * (physical // ep) + (deal // ep) % (physical // ep)
    return torch.where(row < valid, result, -1)


@unittest.skipUnless(is_sail(), "requires PPU")
class PhysicalRoutingTests(CustomTestCase):
    def test_full_batch_balance_all_shards(self):
        summaries = []
        for physical, k in ((416, 6), (128, 3)):
            for rows in (1, 8, 24, 32, 256):
                outputs = []
                for shard in range(32):
                    ids = torch.empty((rows, k), device="cuda", dtype=torch.int32)
                    weights = torch.empty_like(ids, dtype=torch.float32)
                    simulate_physical_routing(
                        ids,
                        weights,
                        physical,
                        num_ranks=32,
                        token_shard_rank=shard,
                        num_token_shards=32,
                        layer_id=19,
                    )
                    got = ids.cpu().long()
                    self.assertTrue(
                        torch.equal(
                            got, expected(rows, k, physical, 32, shard, 32, 19, rows)
                        )
                    )
                    self.assertTrue(torch.all(got.sort(dim=1).values.diff(dim=1) != 0))
                    torch.testing.assert_close(
                        weights.cpu(), torch.full((rows, k), 1 / k)
                    )
                    outputs.append(got.flatten())
                counts = torch.bincount(torch.cat(outputs), minlength=physical)
                ranks = counts.reshape(32, -1).sum(1)
                self.assertLessEqual(int(counts.max() - counts.min()), 1)
                self.assertEqual(int(ranks.max() - ranks.min()), 0)
                summaries.append(
                    dict(
                        physical=physical,
                        rows=rows,
                        topk=k,
                        expert_min=int(counts.min()),
                        expert_max=int(counts.max()),
                        tokens_per_ep_rank=int(ranks[0]),
                    )
                )
        print("BALANCE_COUNTS " + json.dumps(summaries), flush=True)

    def test_graph_replay_current_bound_and_strided_outputs(self):
        for dtype in (torch.int32, torch.int64):
            ids_store = torch.empty((32, 12), device="cuda", dtype=dtype)
            weights_store = torch.empty((32, 12), device="cuda")
            ids, weights = ids_store[:, ::2], weights_store[:, ::2]
            valid = torch.tensor([32], device="cuda", dtype=torch.int32)

            def run():
                simulate_physical_routing(
                    ids,
                    weights,
                    416,
                    num_ranks=32,
                    token_shard_rank=7,
                    num_token_shards=32,
                    layer_id=35,
                    num_token_non_padded=valid,
                    weight_scale=2.5,
                )

            for _ in range(3):
                run()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            for n in (0, 1, 5, 24, 32, 8, 32):
                valid.fill_(n)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(
                        ids.cpu().long(), expected(32, 6, 416, 32, 7, 32, 35, n)
                    )
                )
                ref = torch.zeros((32, 6))
                ref[:n] = 2.5 / 6
                torch.testing.assert_close(weights.cpu(), ref)

    def test_packed_and_fallback_replay_preserve_ids_and_scale_bits(self):
        for ep, physical, rows, k in (
            (32, 96, 24, 3),
            (32, 416, 32, 6),
            (64, 128, 24, 3),
            (64, 448, 32, 6),
            (64, 448, 33, 6),
        ):
            with self.subTest(ep=ep, rows=rows, k=k):
                ids = torch.empty((rows, k), device="cuda", dtype=torch.int64)
                weights = torch.empty_like(ids, dtype=torch.float32)
                bound = torch.tensor(rows, device="cuda", dtype=torch.int32)
                kwargs = dict(
                    num_ranks=ep,
                    token_shard_rank=ep - 1,
                    num_token_shards=ep,
                    layer_id=39,
                    num_token_non_padded=bound,
                    weight_scale=1.0,
                    post_weight_scale=1.7,
                )
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    simulate_physical_routing(ids, weights, physical, **kwargs)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        simulate_physical_routing(ids, weights, physical, **kwargs)
                for valid in (rows, 1, rows - 1, 0, rows):
                    bound.fill_(valid)
                    graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        ids.cpu(),
                        expected(rows, k, physical, ep, ep - 1, ep, 39, valid),
                    )
                    reference = torch.zeros((rows, k))
                    reference[:valid] = 1.0 / k
                    reference.mul_(1.7)
                    self.assertTrue(
                        torch.equal(
                            weights.cpu().view(torch.int32), reference.view(torch.int32)
                        )
                    )

    def test_invalid_shapes_and_empty(self):
        ids = torch.empty((0, 6), device="cuda", dtype=torch.int32)
        w = torch.empty_like(ids, dtype=torch.float32)
        simulate_physical_routing(
            ids, w, 416, num_ranks=32, token_shard_rank=0, num_token_shards=32
        )
        for physical, ep in ((415, 32), (0, 32), (416, 0)):
            with self.assertRaises(ValueError):
                simulate_physical_routing(
                    ids,
                    w,
                    physical,
                    num_ranks=ep,
                    token_shard_rank=0,
                    num_token_shards=32,
                )

    def test_select_does_not_remap_physical_ids(self):
        import sglang.srt.layers.moe.topk as topk

        bound = torch.tensor([8], device="cuda", dtype=torch.int32)
        ids = torch.zeros((8, 6), device="cuda", dtype=torch.int32)
        weights = torch.ones((8, 6), device="cuda")
        recorded_ids = []
        recorder = SimpleNamespace(
            get_current_pass_count_buffer=lambda: None,
            on_select_experts=lambda *, topk_ids: recorded_ids.append(topk_ids.clone()),
        )

        config = topk.TopKConfig(
            top_k=6, custom_routing_function=lambda **kw: (weights, ids)
        )
        parallel = SimpleNamespace(
            attn_dp_rank=31,
            attn_dp_size=32,
            attn_tp_size=1,
            attn_tp_rank=0,
            moe_ep_size=32,
            moe_ep_rank=31,
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(topk, "get_parallel", return_value=parallel)
            )
            stack.enter_context(
                patch.object(
                    topk,
                    "get_forward",
                    return_value=SimpleNamespace(
                        attn_tp_sequence_sharded=False, attn_input_scattered=False
                    ),
                )
            )
            stack.enter_context(
                patch.object(
                    topk,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(moe_a2a_backend="megamoe")
                    ),
                )
            )
            stack.enter_context(
                patch.object(
                    topk, "is_moe_input_scattered_across_dp_ranks", return_value=True
                )
            )
            stack.enter_context(
                patch.object(
                    topk,
                    "get_global_expert_distribution_recorder",
                    return_value=recorder,
                )
            )
            for name, value in [
                ("SGLANG_SIMULATE_PHYSICAL_EXPERTS", True),
                ("SGLANG_SIMULATE_UNIFORM_EXPERTS", False),
                ("SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS", False),
            ]:
                stack.enter_context(getattr(topk.envs, name).override(value))
            result = topk.select_experts(
                torch.empty((8, 1), device="cuda"),
                torch.empty((8, 384), device="cuda"),
                config,
                layer_id=35,
                num_token_non_padded=bound,
                expert_location_dispatch_info=SimpleNamespace(
                    ep_dispatch_algorithm="dynamic", num_physical_experts=416
                ),
            )
        self.assertEqual(len(recorded_ids), 1)
        self.assertTrue(
            torch.equal(
                result.topk_ids.cpu().long(), expected(8, 6, 416, 32, 31, 32, 35, 8)
            )
        )
        torch.testing.assert_close(recorded_ids[0], result.topk_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
