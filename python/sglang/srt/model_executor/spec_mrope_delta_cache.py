"""Device-side MRoPE deltas owned by a model runner."""

import torch

from sglang.srt.utils.device import async_h2d_stack, is_pin_memory_available, is_sail


class SpecMropeDeltaCache:
    def __init__(self, *, model_type: str):
        self._enabled = is_sail() and model_type == "qwen4_exp_text"
        self._cache = None

    def resolve(self, *, deltas, device):
        if not self._enabled or not all(
            delta.device.type == "cpu"
            and delta.dtype == torch.int64
            and delta.numel() == 1
            for delta in deltas
        ):
            return async_h2d_stack(deltas, device=device).reshape(-1)

        key = (str(torch.device(device)), tuple(int(delta.item()) for delta in deltas))
        if self._cache is None or self._cache[0] != key:
            host = torch.tensor(
                key[1], dtype=torch.int64, pin_memory=is_pin_memory_available(device)
            )
            value = host.to(device=device, non_blocking=True)
            ready = owner = None
            if value.device.type != "cpu":
                module = torch.get_device_module(device)
                owner = module.current_stream(value.device)
                ready = module.Event()
                ready.record(owner)
            self._cache = (key, value, ready, owner)

        _, value, ready, owner = self._cache
        if ready is not None:
            stream = torch.get_device_module(device).current_stream(value.device)
            if stream != owner:
                stream.wait_event(ready)
            value.record_stream(stream)
        return value
