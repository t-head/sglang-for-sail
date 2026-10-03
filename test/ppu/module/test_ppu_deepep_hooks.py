import unittest

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.moe.deepep import SailDeepEPBuffer
from sglang.test.test_utils import CustomTestCase


class TestPPUDeepEPHooks(CustomTestCase):
    def test_mnnvl_fabric_support_follows_sail_setting(self):
        for enabled in (False, True):
            with envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.override(enabled):
                self.assertEqual(SailDeepEPBuffer.mnnvl_fabric_supported(), enabled)


if __name__ == "__main__":
    unittest.main()
