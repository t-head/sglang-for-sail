# SPDX-License-Identifier: Apache-2.0
"""Hardware-free tests for Mooncake GID selection across PD workers."""

import tempfile
import unittest
from ipaddress import IPv6Address
from pathlib import Path

from recipe_pd_gid import candidates, gid_plans


def offer(family, index, width=1, port=1):
    return dict(
        family=family,
        index=index,
        port=port,
        devices=[f"mlx5_{i}" for i in range(width)],
    )


class PDGidTest(unittest.TestCase):
    def test_same_index_can_represent_different_families(self):
        v4 = offer("ipv4", 3)
        v6 = offer("ipv6", 3)
        with self.assertRaises(ValueError):
            gid_plans([[v4], [v4], [v6], [v6]])
        with self.assertRaises(ValueError):
            gid_plans([[v4], [v4], [], [v4]])

        # A common transport may require a different local index and port.
        extra = offer("ipv6", 5, port=2)
        chosen = gid_plans([[v4, extra], [extra, v4], [v6], [v6]])[0]
        self.assertEqual(chosen, [extra, extra, v6, v6])

    def test_maximize_minimum_rails_then_total_then_prefer_ipv6(self):
        for widths, family in (
            ([1, 4, 4, 4], "ipv4"),
            ([2, 2, 2, 2], "ipv4"),
            ([2, 2, 2, 3], "ipv6"),
            ([2, 2, 2, 4], "ipv6"),
        ):
            with self.subTest(widths=widths):
                offers = [
                    [offer("ipv4", 1, v4), offer("ipv6", 3, v6)]
                    for v4, v6 in zip([2, 2, 2, 3], widths)
                ]
                self.assertEqual(
                    [row["family"] for row in gid_plans(offers)[0]], [family] * 4
                )

    def test_active_roce_v2_ports_and_hca_intersection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for device in ("mlx5_0", "mlx5_1", "mlx5_10"):
                for port in (1, 2):
                    p = root / device / "ports" / str(port)
                    (p / "gids").mkdir(parents=True)
                    (p / "gid_attrs/types").mkdir(parents=True)
                    state = (
                        "1: DOWN" if port == 2 and device != "mlx5_0" else "4: ACTIVE"
                    )
                    (p / "state").write_text(state)
                    for index, addr in enumerate(
                        ("::", "fe80::1", "fd01::2", "::ffff:c000:201", "fd01::1")
                    ):
                        kind = "IB/RoCE v1" if index == 2 else "RoCE v2"
                        (p / "gid_attrs/types" / str(index)).write_text(kind)
                        (p / "gids" / str(index)).write_text(IPv6Address(addr).exploded)

            env = {"NCCL_IB_HCA": "=mlx5_0:2,mlx5_1:1", "PCCL_IB_HCA": "^=mlx5_1:1"}
            self.assertCountEqual(
                candidates(root, env),
                [offer("ipv4", 3, port=2), offer("ipv6", 4, port=2)],
            )
            env.update(
                PPU_CI_PD_NCCL_IB_HCA="=mlx5_1",
                PPU_CI_PD_PCCL_IB_HCA="=mlx5_1:1",
            )
            self.assertEqual(
                [row["devices"] for row in candidates(root, env)], [["mlx5_1"]] * 2
            )
            env = {"NCCL_IB_HCA": "mlx5", "PCCL_IB_HCA": "^=mlx5_10,mlx5_0:2"}
            self.assertCountEqual(
                candidates(root, env), [offer("ipv4", 3, 2), offer("ipv6", 4, 2)]
            )


if __name__ == "__main__":
    unittest.main()
