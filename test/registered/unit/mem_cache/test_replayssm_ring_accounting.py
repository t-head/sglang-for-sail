"""ReplaySSM ring per-slot byte accounting (BaseLinearStateParams.replayssm_ring_bytes_per_req).

The memory solver charges this on top of mamba_cache_per_req so num_slots is not
over-provisioned (the ring is allocated per slot but is NOT part of the state
cache cost). Pins the arithmetic against hand-computed byte counts for the
fold window (raw v / pre-norm k / g / beta) across both gate layouts: GDN
per-head scalar g vs KDA per-K vector g (KDA also keeps the chunked d/k rings
under spec, see MambaPool). If the MambaPool allocation changes shape, update
both the allocation and this expectation together.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.mem_cache.kv_cache_configurator import (  # noqa: F401
    _pp_local_per_request_bytes,
    replayssm_ring_memory_charge,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

# temporal = (hv=4, v_dim=8, k_dim=8), num_k_heads_per_tp = 4, record_len = 8,
# 2 layers. conv bf16 (2B), fp32 gate/beta (4B). Ring tensors (per slot, per
# layer):
# GDN stores compact d/k plus scalar g. KDA stores raw v/k, vector g, beta,
# and its existing d/k rings.
DTYPE = Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)
RL = 8
LAYERS = [0, 1]


def _kda_params():
    shape = KimiLinearStateShape.create(
        tp_world_size=1, num_heads=4, head_dim=8, num_k_heads=4, head_k_dim=8
    )
    return KimiLinearCacheParams(shape=shape, dtype=DTYPE, layers=LAYERS)


def _gdn_params(temporal_dtype=torch.float32):
    # Only shape.temporal and shape.num_k_heads_per_tp are read here; the rest
    # are dummy (the accounting does not depend on them).
    shape = Mamba2StateShape(
        conv=[(4, 3)],
        temporal=(4, 8, 8),
        intermediate_size=0,
        conv_dim=0,
        ssm_state_size=0,
        num_heads=0,
        head_dim=0,
        state_size=0,
        conv_kernel=0,
        num_k_heads_per_tp=4,
    )
    dtype = Mamba2StateDType(conv=torch.bfloat16, temporal=temporal_dtype)
    return Mamba2CacheParams(shape=shape, dtype=dtype, layers=LAYERS)


class TestReplaySSMRingAccounting(CustomTestCase):
    def test_gdn_fold(self):
        # d 512 + normalized k 512 + scalar g 128 + d/k low parts 1024 = 2176
        self.assertEqual(
            _gdn_params().replayssm_ring_bytes_per_req(record_len=RL),
            2176 * len(LAYERS),
        )
        self.assertEqual(
            _gdn_params(torch.bfloat16).replayssm_ring_bytes_per_req(record_len=RL),
            2176 * len(LAYERS),
        )

    def test_step_fold_pd_budget(self):
        from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn
        from sglang.srt import runtime_context as ctx
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache import kv_cache_configurator as config
        from sglang.srt.mem_cache import memory_pool as mem

        params = _gdn_params()
        params = replace(
            params,
            shape=replace(params.shape, temporal=(48, 128, 128), num_k_heads_per_tp=16),
        )
        solver = SimpleNamespace(
            mambaish_config=SimpleNamespace(mamba2_cache_params=params),
            hybrid_gdn_config=True,
            hybrid_kda_config=None,
            pp_size=1,
            attn_dp_size=2,
            spec_algorithm=SimpleNamespace(is_none=lambda: False),
            fused_entry_bytes=lambda name: None,
            _calculate_mamba_ratio=lambda: 1,
            extra_mamba_cache_bytes_per_req=0,
            extra_mamba_cache_bytes_per_request_row=0,
        )
        # Count physical slots and request rows including PD preallocation and padding.
        for capacity, requests, extra, fused in (
            (16, 4, 3, True),
            (4, 4, 3, True),  # decode preallocation raises the H pool size
            (65535, 16380, 3, True),
            (65536, 4, 0, False),
            (16383, 16383, 1, False),  # extra PD row exceeds the ring limit
        ):
            with (
                self.subTest(capacity=capacity, requests=requests, extra=extra),
                ctx.get_context().override_server_args(
                    disable_radix_cache=True,
                    enable_linear_replayssm_spec=True,
                    linear_replayssm_cache_len=32,
                    speculative_num_draft_tokens=4,
                    speculative_eagle_topk=1,
                    max_mamba_cache_size=capacity * 2,
                    max_running_requests=requests * 2,
                    disaggregation_mode="decode",
                    disaggregation_decode_extra_slots=extra,
                    speculative_algorithm="EAGLE",
                    speculative_num_steps=3,
                    disaggregation_transfer_backend="fake",
                ),
                envs.SGLANG_SAIL_GDN_REPLAYSSM_FUSE_FOLD_INTO_VERIFY.override(True),
                envs.SGLANG_SAIL_PLA_CUDA.override(True),
                patch.object(mem, "is_sail", return_value=True),
                patch.object(gdn, "pla_step_fold_verify", return_value=object()),
                patch.object(torch.cuda, "get_device_name", return_value="ZW-M890P"),
            ):
                rest = config.KVCacheConfigurator._handle_max_mamba_cache(solver, 1024)
                rows = requests + extra + 1
                slots = max(capacity + 1, rows)
                # FP32 D/K (or two BF16 parts) and a scalar FP32 gate.
                ring = (48 * 128 + 16 * 128 + 48) * (16 if fused else 32) * 4
                decays = 48 * 5 * 4 if fused else 0
                per_row = len(LAYERS) * (ring + decays) + 9
                per_slot = params.mamba_cache_per_req + (4 if fused else 0)
                self.assertEqual(
                    (1024 - rest) * (1 << 30), slots * per_slot + rows * per_row
                )
                self.assertEqual(solver._allow_gdn_step_fold, fused)

    def test_kda_fold(self):
        # rawv 512 + rawk 512 + g(per-K, 4*8*8*4) 1024 + beta 128
        # + d 512 + k 512 (KDA keeps the chunked rings under spec) = 3200
        self.assertEqual(
            _kda_params().replayssm_ring_bytes_per_req(record_len=RL),
            3200 * len(LAYERS),
        )

    def test_kda_host_only_ring_follows_requests(self):
        per_req = _kda_params().replayssm_ring_bytes_per_req(record_len=RL)
        # A slot-scoped ring charges every mamba slot.
        self.assertEqual(
            replayssm_ring_memory_charge(
                per_req,
                request_scoped=False,
                max_running_requests=96,
                attn_dp_size=1,
            ),
            (0, per_req),
        )
        # Host-only: 96 live requests plus the pool padding slot.
        self.assertEqual(
            replayssm_ring_memory_charge(
                per_req,
                request_scoped=True,
                max_running_requests=96,
                attn_dp_size=1,
            ),
            (per_req * 97, 0),
        )

    def test_zero_len_ring(self):
        self.assertEqual(_gdn_params().replayssm_ring_bytes_per_req(record_len=0), 0)
        self.assertEqual(_kda_params().replayssm_ring_bytes_per_req(record_len=0), 0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
