"""CPU proof for the packed-byte NaN guard of uniform E4M3 raw gather."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_packed_nan_guard_all_codes():
    for width in (4, 8):
        lo_mask = int.from_bytes(bytes([0x7F]) * width, "little")
        hi_mask = int.from_bytes(bytes([0x80]) * width, "little")
        carry = int.from_bytes(bytes([1]) * width, "little")
        for code in range(256):
            for lane in range(width):
                word = code << (8 * lane)
                fixed = word ^ (((word & lo_mask) + carry) & (word & hi_mask))
                expected = (0x7F if code == 0xFF else code) << (8 * lane)
                assert fixed == expected
        word = int.from_bytes(bytes([0x00, 0x7F, 0xFF, 0x80]) * (width // 4), "little")
        expected = int.from_bytes(
            bytes([0x00, 0x7F, 0x7F, 0x80]) * (width // 4), "little"
        )
        assert word ^ (((word & lo_mask) + carry) & (word & hi_mask)) == expected


def test_finite_fp8_round_trip_bytes():
    raw = torch.arange(256, dtype=torch.uint8)
    finite = (raw & 127) != 127
    restored = raw.view(torch.float8_e4m3fn).to(torch.bfloat16).to(torch.float8_e4m3fn)
    assert torch.equal(restored.view(torch.uint8)[finite], raw[finite])


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
