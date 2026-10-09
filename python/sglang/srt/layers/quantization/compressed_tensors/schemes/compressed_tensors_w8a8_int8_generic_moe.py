# SPDX-License-Identifier: Apache-2.0
"""Add the optional ACEXT runner to the SAIL dynamic-token INT8 scheme."""

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.quantization.compressed_tensors_w8a8_int8 import (
    CompressedTensorsW8A8Int8MoE as _SailInt8MoE,
)
from sglang.srt.hardware_backend.sail.quantization.int8_moe_runner import (
    select_int8_moe_runner_backend,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend


class CompressedTensorsW8A8Int8MoE(_SailInt8MoE):
    def create_moe_runner(self, layer, moe_runner_config: MoeRunnerConfig):
        requested = get_moe_runner_backend()
        if select_int8_moe_runner_backend().is_triton() and (
            requested.is_acext()
            or (requested.is_auto() and envs.SGLANG_SAIL_USE_ACEXT_CUDA.get())
        ):
            import sglang.srt.layers.moe.moe_runner.acext  # noqa: F401

            self.moe_runner_config = moe_runner_config
            self.runner = MoeRunner(MoeRunnerBackend.ACEXT, moe_runner_config)
            return
        super().create_moe_runner(layer, moe_runner_config)
