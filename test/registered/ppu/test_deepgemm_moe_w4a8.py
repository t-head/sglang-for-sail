"""Exercise Kimi-K3 MXFP4 checkpoint layout on SAIL before runner selection."""

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time={"sm89": 13, "sm80": 18.5}, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not is_sail() or get_device_sm() < 89 or not envs.SGLANG_TEST_PPU_W4A8.get(),
    reason="Requires SAIL SM89+ and SGLANG_TEST_PPU_W4A8=1",
)


def _unpack_mxfp4(weight, scale):
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], device=weight.device, dtype=torch.float32
    )
    return (
        values[codes & 7]
        * torch.where(codes < 8, 1.0, -1.0)
        * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=-1)
    )


@pytest.mark.parametrize("scale_shift", [-2, 0, 2])
def test_kimi_k3_mxfp4_packed_scales(scale_shift):
    from sglang.kernels.ops.quantization.sail_mxfp4 import downcast_to_mxfp4

    x = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16) * (2**scale_shift)
    packed, scales = downcast_to_mxfp4(x, axis=1)
    restored = _unpack_mxfp4(
        packed.view(torch.uint8), scales.contiguous().view(torch.uint8)
    )
    assert restored.shape == x.shape
    assert torch.isfinite(restored).all()
    assert (restored - x.float()).norm() / x.float().norm() < 0.2


def test_w4a8_rejected_before_repacking():
    with envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(True):
        with pytest.raises(ValueError, match="W4A8"):
            Mxfp4MoEMethod._sail_w4a16_modes()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
