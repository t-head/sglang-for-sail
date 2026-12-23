# SPDX-License-Identifier: Apache-2.0
"""Step5 compression, selection, and sparse attention kernels."""

import functools

import torch


@functools.cache
def is_ppu_device(
    device: torch.device | str, *, min_capability: tuple[int, int] | None = None
) -> bool:
    """Whether a CUDA device is a PPU, optionally with a minimum capability."""
    device = torch.device(device)
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    if "ZW" not in torch.cuda.get_device_name(device):
        return False
    return (
        min_capability is None
        or torch.cuda.get_device_capability(device) >= min_capability
    )
