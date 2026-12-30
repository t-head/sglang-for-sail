# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass


@dataclass(frozen=True)
class DraftExpertLayout:
    """Fixed placement; physical slot i stores logical expert i modulo N."""

    num_logical_experts: int
    num_redundant_experts: int
    ep_size: int

    def __post_init__(self):
        if (
            self.num_logical_experts <= 0
            or self.num_redundant_experts < 0
            or self.ep_size <= 0
            or self.num_physical_experts % self.ep_size
        ):
            raise ValueError(
                "DSpark draft logical experts plus replicas must divide evenly "
                f"across EP ranks, got {self.num_logical_experts} + "
                f"{self.num_redundant_experts} experts with EP{self.ep_size}."
            )

    @property
    def num_physical_experts(self) -> int:
        return self.num_logical_experts + self.num_redundant_experts

    def physical_ids(self, logical_id: int) -> range:
        return range(logical_id, self.num_physical_experts, self.num_logical_experts)

    def make_dispatch_info(self, device):
        import torch

        from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo

        rows = [list(self.physical_ids(i)) for i in range(self.num_logical_experts)]
        width = max(map(len, rows))
        mapping = torch.tensor(
            [r + [-1] * (width - len(r)) for r in rows],
            device=device,
            dtype=torch.int32,
        )
        counts = torch.tensor(list(map(len, rows)), device=device, dtype=torch.int32)
        return ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="dynamic",
            partial_logical_to_rank_dispatch_physical_map=None,
            partial_logical_to_all_physical_map=mapping,
            partial_logical_to_all_physical_map_num_valid=counts,
            num_physical_experts=self.num_physical_experts,
            mega_gate_maps=(mapping, counts),
        )
