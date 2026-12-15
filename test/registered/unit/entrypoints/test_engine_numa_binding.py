"""CPU tests for NUMA decisions propagated to scheduler processes."""

import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.entrypoints import engine
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEngineAutoNumaBinding(CustomTestCase):
    def _launch(
        self,
        *,
        mode="direct",
        asymmetric=True,
        enabled=True,
        manual=None,
        raw_numa=None,
        bind_v2=True,
        fail=False,
    ):
        parallel = SimpleNamespace(
            num_dp_ranks=1 if mode == "direct" else 2,
            attn_dp_enabled=mode == "prelaunch",
            node_rank=0,
            tp_size=2,
            pp_size=1,
        )
        device = SimpleNamespace(base_gpu_id=1, gpu_id_step=2, numa_node=manual)
        moe = SimpleNamespace(
            ep_join_mode=None,
            elastic_ep_backend=None,
            is_ep_joiner=False,
            is_ep_scale_joiner=False,
        )
        execution = SimpleNamespace(
            moe=moe, features=SimpleNamespace(enable_memory_saver=False)
        )
        processes = []
        binding_states = []
        args = SimpleNamespace(numa_node=raw_numa)
        adapter = MagicMock()
        adapter.configure_subprocess.side_effect = nullcontext

        class Process:
            def __init__(self, target, args=(), kwargs=None):
                self.target = target
                self.args = args
                self.kwargs = kwargs or {}
                self.pid = 1000 + len(processes)
                processes.append(self)

            def start(self):
                self.auto_bind = engine.envs.SGLANG_AUTO_NUMA_BIND.get()
                if fail:
                    raise RuntimeError("scheduler start failed")

        def configure_subprocess(server_args, gpu_id):
            self.assertIs(server_args, args)
            binding_states.append((gpu_id, engine.envs.SGLANG_AUTO_NUMA_BIND.get()))
            return nullcontext()

        initial = {
            "SGLANG_SAIL_ENABLE_AUTO_NUMA_ASYMMETRIC_DETECTION": str(int(enabled)),
            "SGLANG_AUTO_NUMA_BIND": "1",
            "SGLANG_NUMA_BIND_V2": str(int(bind_v2)),
        }
        with (
            patch.dict(os.environ, initial),
            patch.object(engine, "get_parallel", return_value=parallel),
            patch.object(engine, "get_device", return_value=device),
            patch.object(engine, "get_exec", return_value=execution),
            patch.object(engine, "is_sail", return_value=True),
            patch.object(
                engine,
                "_calculate_rank_ranges",
                return_value=(range(1), range(2), 1, 2),
            ),
            patch.object(engine.mp, "Process", Process),
            patch.object(
                engine.mp, "Pipe", side_effect=lambda **kw: (MagicMock(), MagicMock())
            ),
            patch.object(engine, "maybe_reindex_device_id", side_effect=nullcontext),
            patch.object(
                engine.TorchMemorySaverAdapter, "create", return_value=adapter
            ),
            patch.object(
                engine.numa_utils, "configure_subprocess", configure_subprocess
            ),
            patch.object(
                engine.numa_utils,
                "should_disable_auto_numa_binding",
                return_value=asymmetric,
            ) as detect,
        ):
            if fail:
                with self.assertRaisesRegex(RuntimeError, "scheduler start failed"):
                    engine.Engine._launch_scheduler_processes(args, None, MagicMock())
            else:
                engine.Engine._launch_scheduler_processes(args, None, MagicMock())
            self.assertEqual(os.environ["SGLANG_AUTO_NUMA_BIND"], "1")
        return processes, binding_states, detect

    def test_asymmetric_binding_is_disabled_for_all_launch_modes(self):
        for mode in ("direct", "prelaunch", "controller"):
            for bind_v2 in (False, True):
                with self.subTest(mode=mode, bind_v2=bind_v2):
                    processes, bindings, detect = self._launch(
                        mode=mode, bind_v2=bind_v2
                    )
                    expected_ids = {1, 3, 5, 7} if mode == "controller" else {1, 3}
                    self.assertEqual(detect.call_args.args[1], expected_ids)
                    self.assertTrue(all(not proc.auto_bind for proc in processes))
                    expected_bindings = (
                        [] if mode == "controller" else [(1, False), (3, False)]
                    )
                    self.assertEqual(bindings, expected_bindings)

    def test_symmetric_disabled_and_manual_cases_keep_binding(self):
        for settings in (
            {"asymmetric": False},
            {"enabled": False},
            {"manual": [0, 1], "raw_numa": None},
        ):
            with self.subTest(settings=settings):
                processes, bindings, detect = self._launch(**settings)
                self.assertTrue(all(proc.auto_bind for proc in processes))
                self.assertEqual(bindings, [(1, True), (3, True)])
                if (
                    not settings.get("enabled", True)
                    or settings.get("manual") is not None
                ):
                    detect.assert_not_called()

    def test_parent_environment_is_restored_on_start_failure(self):
        self._launch(fail=True)
