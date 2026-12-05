"""CPU regressions for KV cache budgeting and stateless request table setup."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.decode import DecodeReqToTokenPool  # noqa: E402
from sglang.srt.mem_cache import kv_cache_configurator as kcc  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _ReachedTokenPool(Exception):
    def __init__(self, req_to_token_pool, state):
        super().__init__()
        self.req_to_token_pool = req_to_token_pool
        self.state = state


def _reach_token_pool(self, *, req_to_token_pool, state, **kwargs):
    raise _ReachedTokenPool(req_to_token_pool, state)


class TestDecodeTableInitPools(CustomTestCase):
    def _init_pools(self, *, disagg):
        cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        cfg.is_draft_worker = False
        cfg.mambaish_config = None
        cfg.model_config = SimpleNamespace(context_len=32, hf_config=None)
        cfg.device = "cpu"
        sizes = kcc._PoolSizes(
            max_total_num_tokens=64,
            max_running_requests=4,
            full_max_total_num_tokens=None,
            swa_max_total_num_tokens=None,
            c4_max_total_num_tokens=0,
            c128_max_total_num_tokens=0,
            c4_state_pool_size=0,
            c128_state_pool_size=0,
            c4_state_dtype=None,
            c128_state_dtype=None,
        )
        with (
            patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(enable_unified_memory=False),
            ),
            patch.object(kcc, "get_disagg", return_value=disagg),
            patch.object(
                kcc,
                "get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_memory_saver=False)
                ),
            ),
            patch.object(
                kcc,
                "get_req_to_token_row_width",
                side_effect=lambda context_len: context_len,
            ),
            patch.object(kcc, "is_deepseek_dsa", return_value=False),
            patch.object(kcc, "is_deepseek_v4", return_value=False),
            patch.object(
                kcc.KVCacheConfigurator,
                "_validate_prefill_only_disable_kv_cache_pool_family",
                lambda self, *a, **kw: None,
            ),
            patch.object(
                kcc.KVCacheConfigurator, "_build_token_to_kv_pool", _reach_token_pool
            ),
        ):
            with self.assertRaises(_ReachedTokenPool) as reached:
                cfg._init_pools(
                    sizes=sizes, req_to_token_pool=None, token_to_kv_pool_allocator=None
                )
        return reached.exception

    def _assert_decode_table_without_state(self, reached):
        self.assertIsInstance(reached.req_to_token_pool, DecodeReqToTokenPool)
        self.assertIsNone(reached.state)

    def test_a_decode_server_reaches_the_token_pool(self):
        """A decode table must expose its absent recurrent state so pool initialization
        can continue to the token pool."""
        reached = self._init_pools(
            disagg=SimpleNamespace(
                disaggregation_mode="decode",
                enable_pd_role_switch=False,
                disaggregation_decode_extra_slots=2,
            )
        )
        self._assert_decode_table_without_state(reached)

    def test_a_role_switching_prefill_reaches_the_token_pool(self):
        """A prefill server that can switch to decode builds the decode table
        too, and must reach the token pool the same way."""
        reached = self._init_pools(
            disagg=SimpleNamespace(
                disaggregation_mode="prefill",
                enable_pd_role_switch=True,
                disaggregation_decode_extra_slots=None,
            )
        )
        self._assert_decode_table_without_state(reached)


class TestKVCacheBudgetMessage(CustomTestCase):
    def test_reservations_exhaust_budget_above_weight_only_threshold(self):
        """Issue #701: distinguish state exhaustion from other reservations
        when the configured fraction already exceeds the weight-only minimum."""
        cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        cfg.device = "cpu"
        cfg.gpu_id = 0
        cfg.model_config = SimpleNamespace(is_multimodal=True)
        cfg.post_capture_kv_active = False
        execution = SimpleNamespace(
            moe=SimpleNamespace(is_ep_offset_joiner=False),
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    prefill=SimpleNamespace(full_prefill_max_req=None)
                )
            ),
        )
        # Original MTP cases, multimodal exhaustion, and a draft ring that
        # exhausts a budget still positive after Mamba state reservations.
        for state, mm, ring in (
            (19.489288330078125, 100 / 1024, 0),
            (27.884674072265625, 100 / 1024, 0),
            (0, 20, 0),
            (8, 0, 10 << 30),
        ):
            cfg.mambaish_config = object() if state else None
            with (
                self.subTest(state=state, mm=mm, ring=ring),
                patch.multiple(
                    kcc,
                    get_available_gpu_memory=lambda *args, **kwargs: 25.72,
                    get_parallel=lambda: SimpleNamespace(
                        launch_world_size=1,
                        world_group=SimpleNamespace(cpu_group=None),
                    ),
                    get_schedule=lambda: SimpleNamespace(
                        mem_fraction_static=0.9, prefill_max_requests=None
                    ),
                    get_exec=lambda: execution,
                    get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
                    get_mm=lambda: SimpleNamespace(mm_feature_transport="cpu"),
                    get_memory=lambda: SimpleNamespace(enable_unified_memory=False),
                    mm_runtime_reservation_gb=lambda **kwargs: mm,
                ),
                patch.object(
                    cfg,
                    "_handle_max_mamba_cache",
                    side_effect=lambda budget: budget - state,
                ),
                patch.object(cfg, "_dflash_draft_kv_ring_bytes", return_value=ring),
            ):
                with self.assertRaises(ValueError) as raised:
                    cfg._profile_available_bytes(95.88)

                message = str(raised.exception)
                self.assertIn("--mem-fraction-static=0.9", message)
                self.assertNotIn("Raise --mem-fraction-static above", message)
                if state > 16:
                    self.assertIn("Mamba/SSM state reservation", message)
                    self.assertIn("16.03 GiB was available", message)
                    self.assertIn(f"state reserves {state:.2f} GiB", message)
                else:
                    self.assertIn("after runtime and cache/state reservations", message)
                    self.assertIn("remaining KV budget: -", message)
                    self.assertNotIn("Mamba/SSM state reservation leaves", message)


if __name__ == "__main__":
    unittest.main()
