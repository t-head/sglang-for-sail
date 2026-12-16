"""Unit tests for SAIL Kimi online channel-wise FP8 loader and weight-cache guards."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.online_channelwise_fp8 import (
    SAIL_KIMI_W8A8_WEIGHT_EXPORT_ERROR,
    sail_kimi_presharded_shard_config_entries,
    sail_reject_kimi_w8a8_ipc,
)
from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.srt.model_loader import loader as loader_mod
from sglang.srt.model_loader.loader import (
    PreshardedModelLoader,
    RemoteInstanceModelLoader,
    RemoteModelLoader,
    ShardedStateLoader,
)
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.weight_cache.protocol import UnsupportedQuantForIPCError
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestOnlineChannelwiseFp8LoaderGuards(CustomTestCase):
    def test_presharded_shard_config_unchanged_outside_sail_kimi_w8a8(self):
        kimi_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["KimiK31ForConditionalGeneration"]
            ),
            quantization=None,
            dtype=torch.bfloat16,
        )
        other_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            quantization=None,
            dtype=torch.bfloat16,
        )
        with (
            override_platform(is_sail=False),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
        ):
            self.assertEqual(sail_kimi_presharded_shard_config_entries(kimi_cfg), {})

        with (
            override_platform(is_sail=True),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(False),
        ):
            self.assertEqual(sail_kimi_presharded_shard_config_entries(kimi_cfg), {})

        with (
            override_platform(is_sail=True),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
        ):
            self.assertEqual(sail_kimi_presharded_shard_config_entries(other_cfg), {})
            with get_parallel().override(dcp_enabled=False, dcp_replicate_q_proj=False):
                self.assertEqual(
                    sail_kimi_presharded_shard_config_entries(kimi_cfg),
                    {"sail_kimi_dense_w8a8": True},
                )
            with get_parallel().override(dcp_enabled=True, dcp_replicate_q_proj=True):
                self.assertEqual(
                    sail_kimi_presharded_shard_config_entries(kimi_cfg),
                    {
                        "sail_kimi_dense_w8a8": True,
                        "sail_kimi_dense_replicated_q": True,
                    },
                )

    def test_presharded_collect_shard_config_conditional_keys(self):
        kimi_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["KimiK31ForConditionalGeneration"]
            ),
            quantization=None,
            dtype=torch.bfloat16,
        )
        loader = PreshardedModelLoader(LoadConfig())
        override = get_context().override_server_args(
            tp_size=8,
            pp_size=1,
            moe_dp_size=1,
            moe_dense_tp_size=1,
            enable_dp_lm_head=False,
        )
        override.install()
        self.addCleanup(override.restore)
        with (
            patch.object(loader, "_normalize_init_expert_location", return_value=None),
            patch.object(loader, "_compute_structural_signature", return_value="sig"),
            patch(
                "sglang.srt.layers.dp_attention.get_moe_cp_size",
                return_value=1,
            ),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=SimpleNamespace(
                    is_none=lambda: True, is_flashinfer=lambda: False
                ),
            ),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                return_value=SimpleNamespace(is_flashinfer_cutedsl=lambda: False),
            ),
        ):
            with (
                override_platform(is_sail=False),
                envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
            ):
                cfg_cuda = loader._collect_shard_config(kimi_cfg)
            self.assertNotIn("sail_kimi_dense_w8a8", cfg_cuda)

            with (
                override_platform(is_sail=True),
                envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(False),
            ):
                cfg_sail_off = loader._collect_shard_config(kimi_cfg)
            self.assertEqual(cfg_cuda, cfg_sail_off)

            with (
                override_platform(is_sail=True),
                envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
                get_parallel().override(dcp_enabled=False, dcp_replicate_q_proj=False),
            ):
                cfg_sail_on = loader._collect_shard_config(kimi_cfg)
            self.assertTrue(cfg_sail_on["sail_kimi_dense_w8a8"])

    def test_rejects_sharded_remote_and_ipc_for_sail_kimi_w8a8(self):
        kimi_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
        )
        other_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        load_cfg = SimpleNamespace(
            model_loader_extra_config=None,
            remote_instance_weight_loader_backend=None,
        )
        with (
            override_platform(is_sail=True),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
        ):
            with self.assertRaisesRegex(ValueError, "sharded_state"):
                ShardedStateLoader(load_cfg).load_model(
                    model_config=kimi_cfg, device_config=SimpleNamespace(device="cpu")
                )
            with self.assertRaisesRegex(ValueError, "remote_instance"):
                RemoteInstanceModelLoader(load_cfg).load_model(
                    model_config=kimi_cfg, device_config=SimpleNamespace(device="cpu")
                )
            for side in ("daemon", "client"):
                with self.assertRaisesRegex(
                    UnsupportedQuantForIPCError, "--weight-cache-mode off"
                ):
                    sail_reject_kimi_w8a8_ipc(kimi_cfg, where=side)
                sail_reject_kimi_w8a8_ipc(other_cfg, where=side)

        with (
            override_platform(is_sail=True),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(False),
        ):
            sail_reject_kimi_w8a8_ipc(kimi_cfg, where="client")

        with (
            override_platform(is_sail=False),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
        ):
            sail_reject_kimi_w8a8_ipc(kimi_cfg, where="daemon")

    def test_remote_loader_rejects_kv_allows_fs_and_exporter_rejects_w8a8(self):
        from sglang.srt.connector import ConnectorType

        kimi_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["KimiK31ForConditionalGeneration"]
            ),
            model_path="remote://bucket/kimi",
            dtype=torch.bfloat16,
        )
        load_cfg = SimpleNamespace(
            load_format="remote",
            model_loader_extra_config=None,
        )
        dummy_model = Mock()
        dummy_model.eval.return_value = dummy_model
        dummy_model.modules.return_value = [dummy_model]
        dummy_model._weight_export_error = SAIL_KIMI_W8A8_WEIGHT_EXPORT_ERROR

        # WeightExporter must reject models carrying _weight_export_error.
        exporter = SimpleNamespace(get_model=lambda: dummy_model)
        self.assertEqual(
            WeightExporter._weight_export_unsupported_reason(exporter),
            SAIL_KIMI_W8A8_WEIGHT_EXPORT_ERROR,
        )

        # RemoteModelLoader: reject KV path while keeping FS path working.
        loader = RemoteModelLoader(load_cfg)
        with (
            override_platform(is_sail=True),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
            patch.object(loader_mod, "_initialize_model", return_value=dummy_model),
            patch.object(
                loader_mod,
                "create_remote_connector",
                return_value=nullcontext(object()),
            ),
            patch.object(loader, "_load_model_from_remote_kv") as kv_mock,
            patch.object(loader, "_load_model_from_remote_fs") as fs_mock,
        ):
            with (
                patch.object(
                    loader_mod, "get_connector_type", return_value=ConnectorType.KV
                ),
                self.assertRaisesRegex(ValueError, "remote"),
            ):
                loader.load_model(
                    model_config=kimi_cfg, device_config=SimpleNamespace(device="cpu")
                )
            kv_mock.assert_not_called()

            with patch.object(
                loader_mod, "get_connector_type", return_value=ConnectorType.FS
            ):
                out = loader.load_model(
                    model_config=kimi_cfg, device_config=SimpleNamespace(device="cpu")
                )
            self.assertIs(out, dummy_model)
            fs_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
