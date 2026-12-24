"""Cost-aware placement, routing and compatibility with the CPU planner."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import argparse
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from sglang.srt.eplb import eplb_algorithms as algorithms
from sglang.srt.eplb.eplb_algorithms import cost_aware
from sglang.srt.eplb.eplb_cpu_worker import (
    CPUPlanner,
    PlannerConfig,
    allocate_upload_buffers,
    compute_plan,
    decode_layer_plan,
)
from sglang.srt.eplb.expert_location import (
    _compute_logical_to_rank_dispatch_physical_map_python as dispatch,
)
from sglang.test.test_utils import CustomTestCase


def plan(history, ranks, width, nodes=1, **kwargs):
    return algorithms.rebalance_experts(
        tokens_per_expert=history,
        num_physical_experts=ranks * width,
        num_local_physical_experts=width,
        num_groups=None,
        num_nodes=nodes,
        algorithm=algorithms.compute_algorithm("cost-aware", None, nodes),
        **kwargs,
    )


class TestCostAware(CustomTestCase):
    def test_opt_in(self):
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        flags = ["--model-path", "unused", "--enable-eplb"]
        self.assertEqual(parser.parse_args(flags).eplb_algorithm, "auto")
        args = parser.parse_args(flags + ["--eplb-algorithm", "cost-aware"])
        self.assertEqual(args.eplb_algorithm, "cost-aware")
        self.assertFalse(args.enable_eplb_async)
        for name, expected in [
            ("cost-aware", algorithms.EplbAlgorithm.cost_aware),
            ("deepseek", algorithms.EplbAlgorithm.deepseek),
            ("auto", algorithms.EplbAlgorithm.deepseek_hierarchical),
        ]:
            self.assertEqual(algorithms.compute_algorithm(name, 2, 2), expected)
        self.assertEqual(
            algorithms.compute_algorithm("auto", None, 2),
            algorithms.EplbAlgorithm.deepseek,
        )

    def test_peak_uses_each_step_instead_of_averaging_traffic_first(self):
        # Both ranks get the same total, but each takes all traffic in one step.
        history = torch.tensor([[[0, 10]], [[20, 0]]])
        layout = torch.arange(2).view(1, 2, 1).numpy()
        work = cost_aware._slot_work(
            history.permute(1, 2, 0).numpy(), layout, 1, True, True
        )
        self.assertEqual(work[0, :, 0].tolist(), [[0, 40], [20, 0]])
        traffic = history.sum(2).T.numpy()
        peak = cost_aware._peak(work.sum(2), traffic)
        self.assertEqual(peak.tolist(), [2 * cost_aware._SCALE])

    def test_static_traffic_uses_serving_routes(self):
        # Two owners on one node, one on the other. Static routing is
        # asymmetric even though each logical expert has uniform demand.
        layout = torch.tensor([[0, 1, 0, 2, 0, 3, 4, 5]]).view(1, 4, 2).numpy()
        history = torch.full((1, 6, 1), 120, dtype=torch.long).numpy()
        _, logical, _ = cost_aware._maps(layout, 6)
        routes = dispatch(logical, 4, 8, None, num_nodes=2, prefer_same_node=True)
        for rank in range(4):
            self.assertTrue(
                torch.equal(
                    routes[..., rank],
                    dispatch(logical, 4, 8, rank, num_nodes=2, prefer_same_node=True),
                )
            )
        static = cost_aware._slot_work(history, layout, 2, True, True)
        dynamic = cost_aware._slot_work(history, layout, 2, False, True)
        self.assertEqual(static[0, :3, 0, 0].tolist(), [120, 120, 240])
        self.assertEqual(dynamic[0, :3, 0, 0].tolist(), [160, 160, 160])

    def test_move_only_if_repaid_and_retain_exact_slots(self):
        h = torch.tensor([[[120, 100, 90, 10], [0, 0, 0, 0]]])
        old = torch.arange(4).repeat(2, 1)
        keep = plan(h, 2, 2, old_map=old, rebalance_interval=1)[0]
        move = plan(h, 2, 2, old_map=old, rebalance_interval=128)[0]
        self.assertTrue(torch.equal(keep, old))
        self.assertTrue(torch.equal(move[1], old[1]))
        self.assertEqual((move[0] != old[0]).sum().item(), 2)
        self.assertLess(h[0, 0, move[0]].reshape(2, 2).sum(1).max().item(), 220)
        self.assertTrue(torch.equal(old, torch.arange(4).repeat(2, 1)))

    def test_cpu_worker_and_sync_agree_at_equal_token_load(self):
        from sglang.srt.eplb import expert_location as location
        from sglang.srt.runtime_context import get_context

        # Both ranks receive 195 tokens. Different per-expert shapes alone
        # should not trigger any migration.
        h = torch.tensor([[65, 65, 65, 64, 64, 67]])
        old = torch.arange(6).view(1, 6)
        cfg = PlannerConfig(
            6, 2, None, 1, 0, "cost-aware", True, True, rebalance_interval=128
        )
        with (
            get_context().override_server_args(
                device="cpu",
                nnodes=1,
                ep_size=2,
                tp_size=2,
                enable_eplb=True,
                eplb_algorithm="cost-aware",
                ep_dispatch_algorithm="static",
                eplb_rebalance_num_iterations=128,
                ep_num_redundant_experts=0,
            ),
            patch.object(
                location.ModelConfigForExpertLocation,
                "from_model_config",
                return_value=location.ModelConfigForExpertLocation(1, 6),
            ),
            patch("torch.distributed.get_rank", return_value=0),
        ):
            initial = location.ExpertLocationMetadata.init_trivial(None, 0)
            with patch.object(
                location, "get_global_expert_location_metadata", return_value=initial
            ):
                expected = location.ExpertLocationMetadata.init_by_eplb(None, h)
        buffers = allocate_upload_buffers(initial)
        worker = CPUPlanner(buffers)
        try:
            result = worker.submit(cfg, h, old, [0]).result(timeout=30)
            for name in buffers:
                torch.testing.assert_close(
                    getattr(result.metadata, name), getattr(expected, name)
                )
            torch.testing.assert_close(result.metadata.physical_to_logical_map, old)
            self.assertTrue((result.pull_plans == -1).all())
        finally:
            worker.shutdown()

    def test_compatible_with_deepseek_replica_budget(self):
        h = torch.tensor([[[5, 50, 95, 10, 10, 30]]])
        _, _, expected = algorithms.deepseek.replicate_experts(h[0], 8)
        _, _, actual = plan(h, 4, 2)
        self.assertTrue(torch.equal(actual, expected))

    def test_validate_initial_placement_and_flat_topology(self):
        from sglang.srt.eplb import expert_location as location
        from sglang.srt.runtime_context import get_context

        metadata = location.ExpertLocationMetadata
        for extra, nodes in ((8, 1), (0, 3)):
            with (
                self.subTest(extra=extra, nodes=nodes),
                get_context().override_server_args(
                    device="cpu",
                    nnodes=nodes,
                    ep_size=2,
                    tp_size=2,
                    enable_eplb=True,
                    eplb_algorithm="cost-aware",
                    ep_dispatch_algorithm="static",
                    ep_num_redundant_experts=extra,
                ),
                patch.object(
                    location.ModelConfigForExpertLocation,
                    "from_model_config",
                    return_value=location.ModelConfigForExpertLocation(1, 6),
                ),
                patch("torch.distributed.get_rank", return_value=0),
            ):
                with self.assertRaisesRegex(ValueError, "Cost-aware EPLB"):
                    metadata.init_trivial(None, 0)
                if extra:
                    continue
                with (
                    patch.object(
                        location,
                        "get_global_expert_location_metadata",
                        return_value=None,
                    ),
                    patch.object(
                        algorithms,
                        "rebalance_experts",
                        wraps=algorithms.rebalance_experts,
                    ) as planner,
                ):
                    result = metadata.init_by_eplb(
                        None, torch.ones(1, 6, dtype=torch.long), use_flat_topology=True
                    )
                self.assertEqual(planner.call_args.kwargs["num_nodes"], 1)
                self.assertFalse(planner.call_args.kwargs["prefer_same_node"])
                rebuilt = metadata.init_by_mapping(
                    None, result.physical_to_logical_map, 0, use_flat_topology=True
                )
                torch.testing.assert_close(
                    result.logical_to_rank_dispatch_physical_map,
                    rebuilt.logical_to_rank_dispatch_physical_map,
                )

    def test_filter_only_strict_majority(self):
        h = torch.tensor([[[3, 1]], [[1, 3]], [[10, 0]], [[1, 9]]])
        self.assertEqual(cost_aware._workload(h[:3]).tolist(), h[:2].tolist())
        self.assertEqual(cost_aware._workload(h).tolist(), h.tolist())
        h[:3].zero_()
        self.assertEqual(cost_aware._workload(h).tolist(), h.tolist())

    def test_duplicate_local_owner_repaired_even_without_traffic(self):
        h = torch.zeros(1, 1, 6)
        old = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 5]])
        new = plan(h, 4, 2, old_map=old)[0]
        self.assertTrue((new.view(4, 2).diff() != 0).all())
        self.assertEqual(new.unique().tolist(), list(range(6)))

    def test_shapes_inverse_and_distinct_replicas(self):
        rng = torch.Generator().manual_seed(7)
        for ranks, nodes, experts, width in [
            (1, 1, 3, 3),
            (4, 2, 4, 4),
            (3, 1, 7, 3),
            (8, 2, 15, 2),
            (16, 2, 384, 25),
            (64, 8, 896, 15),
        ]:
            h = torch.randint(0, 400, (5, 3, experts), generator=rng)
            h[:, 0] = 0
            h[:, 1] = 0
            h[:, 1, 0] = 100000
            physical, logical, counts = plan(h, ranks, width, nodes)
            self.assertTrue(torch.equal(physical, plan(h, ranks, width, nodes)[0]))
            self.assertEqual(tuple(physical.shape), (3, ranks * width))
            self.assertTrue(
                (physical.view(3, ranks, width).sort(-1).values.diff() > 0).all()
            )
            self.assertTrue((counts >= 1).all())
            self.assertTrue(torch.equal(counts, (logical >= 0).sum(-1)))
            for layer, ids in enumerate(logical):
                valid = ids >= 0
                self.assertEqual(
                    ids[valid].sort().values.tolist(), list(range(ranks * width))
                )
                found = physical[layer, ids[valid]]
                self.assertTrue(
                    torch.equal(
                        found, torch.arange(experts)[:, None].expand_as(ids)[valid]
                    )
                )

    def test_static_replica_topology(self):
        for extras in (1, 2):
            # Two copies can split across nodes. Three copies on one node
            # keep the fair-choice fallback active for nonowners.
            x = torch.ones((3, 1, 16 - extras), dtype=torch.int32)
            x[..., 0] = 10000
            physical, _, _ = plan(x, 8, 2, nodes=2)
            ranks = torch.where(physical[0] == 0)[0] // 2
            self.assertEqual(len(ranks), 1 + extras)
            self.assertEqual(len((ranks // 4).unique()), 2 if extras == 1 else 1)

    def test_cpu_worker_dispatch_and_install(self):
        cfg = PlannerConfig(16, 4, 1, 2, 0, "cost-aware", True, True)
        old = torch.arange(16).remainder(12).repeat(2, 1)
        h = torch.arange(96).reshape(4, 2, 12) % 9
        h[:, 1, 5] = 1024
        results = [compute_plan(replace(cfg, rank=r), h, old, [0, 1]) for r in range(4)]
        self.assertEqual(len({p.placement_digest for p in results}), 1)
        new = results[0].metadata.physical_to_logical_map
        for rank, result in enumerate(results):
            dispatch = result.metadata.logical_to_rank_dispatch_physical_map
            self.assertTrue(
                torch.equal(
                    new.gather(1, dispatch.long()), torch.arange(12).expand(2, -1)
                )
            )
            for layer in range(2):
                region = slice(rank * 4, (rank + 1) * 4)
                weights = old[layer, region].clone()
                staging = torch.full_like(weights, -1)
                moves = decode_layer_plan(result.pull_plans[layer])
                for src, dst in moves.weight2buffer_copies:
                    staging[dst] = weights[src]
                for peer, pairs in moves.reads.items():
                    for src, dst in pairs:
                        staging[dst] = old[layer, 4 * peer + src]
                for src, dst in moves.buffer2weight_copies:
                    weights[dst] = staging[src]
                self.assertTrue(torch.equal(weights, new[layer, region]))
        again = compute_plan(cfg, torch.zeros_like(h), new, [0, 1])
        self.assertTrue((again.pull_plans == -1).all())
        dynamic = compute_plan(replace(cfg, static_dispatch=False), h, old, [0, 1])
        self.assertIsNone(dynamic.metadata.logical_to_rank_dispatch_physical_map)
        dynamic_map = plan(h, 4, 4, nodes=2, old_map=old, static_dispatch=False)[0]
        self.assertTrue(
            torch.equal(dynamic.metadata.physical_to_logical_map, dynamic_map)
        )

    def test_static_routing_does_not_depend_on_previous_layers(self):
        # Changing only layer 0 changes the number of random draws for
        # nonowners. The 3-way split in layer 1 must keep the same sender.
        from sglang.srt.eplb import expert_location as location
        from sglang.srt.runtime_context import get_context

        first = [4, 6, 1, 4, 0, 2, 4, 0, 3, 6, 5, 7]
        changed = [4, 6, 1, 4, 0, 1, 1, 2, 3, 1, 5, 7]
        fixed = [2, 5, 0, 2, 1, 3, 2, 1, 4, 5, 6, 7]
        cfg = PlannerConfig(12, 4, None, 1, 0, "cost-aware", True, True)
        with get_context().override_server_args(
            device="cpu",
            nnodes=1,
            ep_size=4,
            tp_size=4,
            enable_eplb=True,
            eplb_algorithm="cost-aware",
            ep_dispatch_algorithm="static",
            ep_num_redundant_experts=4,
        ):
            previous = None
            for row in (first, changed):
                physical = torch.tensor([row, fixed])
                layout = physical.view(2, 4, 3).numpy()
                _, logical, _ = cost_aware._maps(layout, 8)
                # Zero traffic keeps these layouts unchanged.
                routes = []
                for rank in range(4):
                    meta = compute_plan(
                        replace(cfg, rank=rank), torch.zeros(2, 8), physical, [0, 1]
                    ).metadata
                    self.assertTrue(torch.equal(physical, meta.physical_to_logical_map))
                    expected = location.compute_logical_to_rank_dispatch_physical_map(
                        logical, 4, 12, rank
                    )
                    self.assertTrue(
                        torch.equal(
                            meta.logical_to_rank_dispatch_physical_map, expected
                        )
                    )
                    routes.append(expected[1])
                routes = torch.stack(routes)
                if previous is not None:
                    self.assertTrue(torch.equal(previous, routes))
                previous = routes
                # One logical token per expert lets us count source ranks directly.
                h = torch.ones(1, 8, 1, dtype=torch.long).numpy()
                traffic = cost_aware._slot_work(
                    h, layout[1:], 1, True, True, first_layer=1
                )
                self.assertEqual(
                    traffic.flatten().tolist(),
                    torch.bincount(routes.flatten(), minlength=12).tolist(),
                )

    def test_initial_static_routes_match_retained_placement(self):
        from sglang.srt.eplb import expert_location as location
        from sglang.srt.runtime_context import get_context

        # Each of experts 0..3 has two owners. Even a local owner must
        # account for the random draws made for all other senders.
        cfg = PlannerConfig(16, 8, None, 1, 0, "cost-aware", True, True)
        with (
            get_context().override_server_args(
                device="cpu",
                nnodes=1,
                ep_size=8,
                tp_size=8,
                moe_a2a_backend="megamoe",
                enable_eplb=True,
                eplb_algorithm="cost-aware",
                ep_dispatch_algorithm="static",
                ep_num_redundant_experts=4,
            ),
            patch.object(
                location.ModelConfigForExpertLocation,
                "from_model_config",
                return_value=location.ModelConfigForExpertLocation(3, 12),
            ),
        ):
            for rank in range(8):
                initial = location.ExpertLocationMetadata.init_trivial(None, rank)
                retained = compute_plan(
                    replace(cfg, rank=rank),
                    torch.zeros(3, 12),
                    initial.physical_to_logical_map_cpu,
                    [0, 1, 2],
                )
                self.assertTrue((retained.pull_plans == -1).all())
                torch.testing.assert_close(
                    initial.logical_to_rank_dispatch_physical_map,
                    retained.metadata.logical_to_rank_dispatch_physical_map,
                )

    def test_chunking_preserves_full_history_and_layer_seeds(self):
        g = torch.Generator().manual_seed(73)
        h = torch.randint(0, 100, (5, 7, 16), dtype=torch.int32, generator=g)
        h[:, :, 2] = 450
        old = torch.arange(24).remainder(16).repeat(7, 1)
        for static in (True, False):
            kwargs = dict(old_map=old, static_dispatch=static)
            expected = plan(h.long(), 8, 3, 2, **kwargs)
            with patch.object(cost_aware, "_MAX_WORK_ITEMS", 1):
                actual = plan(h, 8, 3, 2, **kwargs)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            plan(torch.ones(3, 1, 5), 2, 2)
        with self.assertRaises(ValueError):
            plan(torch.ones(3, 1, 3), 2, 4)
        with self.assertRaises(ValueError):
            plan(torch.ones(3, 1, 4), 2, 2, old_map=torch.tensor([[0, 1, 2, 2]]))


if __name__ == "__main__":
    unittest.main()
