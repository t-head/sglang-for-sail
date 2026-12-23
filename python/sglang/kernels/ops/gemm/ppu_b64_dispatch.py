"""Device geometry for the qualified 36/39-CU B64 PPU paths."""

import torch


def ppu_b64_cu_count(device: torch.device) -> int | None:
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) == (8, 9) and props.multi_processor_count in (36, 39):
        return props.multi_processor_count
    return None
