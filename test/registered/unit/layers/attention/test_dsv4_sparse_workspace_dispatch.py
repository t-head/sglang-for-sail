"""Check sparse Prefill backend dispatch without allocating a large workspace."""

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDsv4SparseWorkspaceDispatch(CustomTestCase):
    def compile_backend(self, names):
        source = (
            Path(__file__).resolve().parents[5]
            / "python/sglang/srt/layers/attention/deepseek_v4_backend.py"
        )
        candidates = [
            fn
            for fn in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(fn, ast.FunctionDef)
            and fn.name in names
        ]
        self.assertEqual({fn.name for fn in candidates}, names)
        future = ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        )
        module = ast.fix_missing_locations(
            ast.Module(body=[future, *candidates], type_ignores=[])
        )
        return compile(module, str(source), "exec")

    def test_compaction_dispatch_and_output_contracts(self):
        compiled = self.compile_backend(
            {"_forward_prefill_sparse", "_sparse_prefill_workspace_used_by_graph"}
        )
        for case in (
            "compact",
            "mega",
            "q8",
            "capture",
            "breakable_capture",
            "breakable_replay",
            "piecewise",
            "piecewise_full",
            "native_h16",
            "cp_shared",
            "non_ppu",
            "reuse",
        ):
            with self.subTest(case=case):
                self.check_dispatch(compiled, case)

    def check_dispatch(self, compiled, case):
        mega = case == "mega"
        q8 = case == "q8"
        capture = case == "capture"
        cp_shared = case == "cp_shared"
        native_h16 = case == "native_h16"
        ppu = case != "non_ppu"
        indices = torch.zeros((1, 1), dtype=torch.int32)
        lengths = torch.ones(1, dtype=torch.int32)
        workspace = torch.zeros((1, 1, 512), dtype=torch.bfloat16)
        compact_workspace = torch.ones_like(workspace)
        remapped = torch.ones_like(indices)
        bf16_out, q8_out, fp8_out, scales = (object() for _ in range(4))
        fused = Mock(return_value=(fp8_out, scales))
        compact = Mock(return_value=(compact_workspace, remapped))
        ordinary = Mock(return_value=(bf16_out, None, None))
        quantized = Mock(return_value=(q8_out, None, None))
        flash = ModuleType("sglang.kernels.ops.attention.flash_mla_interface")
        flash.flash_mla_sparse_fwd = ordinary
        flash_q8 = ModuleType("flash_mla")
        flash_q8.flash_mla_sparse_quantized_fwd = quantized
        h16 = ModuleType("sglang.kernels.ops.attention.dsv4.cute_sparse_mla_h16")
        h16.cute_sparse_mla_h16_fwd = Mock(return_value=bf16_out)
        buffer = NS(
            get=Mock(return_value=workspace),
            can_reuse_bf16=Mock(),
            release_eager_bf16=Mock(),
        )
        shared = NS(get=Mock(return_value=workspace))
        ns = {
            "_is_xpu": False,
            "torch": NS(cuda=NS(is_current_stream_capturing=lambda: capture)),
            "get_platform": lambda: NS(is_sail=ppu),
            "_current_capture_var": NS(
                get=lambda: object() if case == "breakable_capture" else None
            ),
            "is_in_breakable_cuda_graph": lambda: case in (
                "breakable_capture",
                "breakable_replay",
            ),
            "is_in_tc_piecewise_cuda_graph": lambda: case == "piecewise",
            "get_tc_piecewise_forward_context": lambda: (
                NS(full_graph=True) if case == "piecewise_full" else None
            ),
            "is_cp_active": lambda _: cp_shared,
            "should_compact_sparse_prefill_kv": lambda rows, count: rows >= 4194304,
            "use_dsv4_q8kv8_sparse_prefill": lambda _: q8,
            "_q8kv8_ppu_supported": lambda: ppu,
            "compact_sparse_prefill_kv": compact,
            "dequantize_k_cache_paged_dsv4": Mock(),
        }
        backend = NS(
            forward_metadata=NS(
                sparse_prefill_cache=NS(
                    swa_token_ids=NS(shape=(4194304,)),
                    swa_page_size=256,
                    c0_combined_indices=indices,
                    c0_combined_lens=lengths,
                    layer_inputs=lambda *_: (indices.flatten(), indices, lengths),
                    compressed={2: NS(dequantized_source=(0, workspace.data_ptr()))},
                )
            ),
            sparse_prefill_kv_buffer=buffer,
            shared_compressed_prefill_workspaces={2: shared},
            dsv4_prefill_backend="auto",
            head_dim_v=512,
            softmax_scale=0.125,
            _forward_mega_prefill=fused,
            _q8kv8_sparse_prefill_log_emitted=True,
        )
        pool = NS(
            get_swa_key_buffer_radix=lambda _: object(),
            get_swa_key_layout=lambda: object(),
            get_extra_key_page_size=lambda _: 64,
            get_extra_key_buffer=lambda _: workspace,
            source_layer_of=lambda _: 0,
        )
        rotary = object() if mega else None
        exec(compiled, ns)

        def run():
            return ns["_forward_prefill_sparse"](
                backend,
                torch.zeros((1, 1, 1, 512)),
                1 if cp_shared else 0,
                2 if cp_shared else 0,
                None,
                pool,
                NS(positions=torch.zeros(1, dtype=torch.int32)),
                None,
                rotary,
                use_cutedsl_h16=native_h16,
            )

        with patch.dict(
            sys.modules,
            {flash.__name__: flash, flash_q8.__name__: flash_q8, h16.__name__: h16},
        ):
            buffer.can_reuse_bf16.side_effect = lambda rows: (
                buffer.get.called and buffer.get.call_args.args[0] >= rows
            )
            if case == "reuse":
                # A prior non-compacted forward fills a reusable workspace.
                with patch.dict(
                    ns, {"should_compact_sparse_prefill_kv": lambda *_: False}
                ):
                    self.assertIs(run(), bf16_out)
            out = run()
        if mega:
            self.assertEqual(out, (fp8_out, scales))
            self.assertIs(fused.call_args.kwargs["cos_sin_cache"], rotary)
            ordinary.assert_not_called()
            compact.assert_not_called()
            buffer.release_eager_bf16.assert_not_called()
        elif case in ("compact", "breakable_replay"):
            self.assertIs(out, bf16_out)
            compact.assert_called_once()
            buffer.release_eager_bf16.assert_called_once_with()
            buffer.get.assert_not_called()
            self.assertIs(ordinary.call_args.kwargs["kv"], compact_workspace)
            torch.testing.assert_close(
                ordinary.call_args.kwargs["indices"], remapped.unsqueeze(1)
            )
        elif cp_shared:
            self.assertIs(out, bf16_out)
            shared.get.assert_called_once_with(4194305, retain_for_graph=False)
            buffer.get.assert_not_called()
            buffer.release_eager_bf16.assert_not_called()
            compact.assert_not_called()
            # The consumer only refreshes SWA. It must not dequantize the shared head.
            ns["dequantize_k_cache_paged_dsv4"].assert_called_once()
        elif native_h16:
            self.assertIs(out, bf16_out)
            h16.cute_sparse_mla_h16_fwd.assert_called_once()
            ordinary.assert_not_called()
            buffer.release_eager_bf16.assert_not_called()
            compact.assert_not_called()
        else:
            self.assertIs(out, q8_out if q8 else bf16_out)
            compact.assert_not_called()
            buffer.release_eager_bf16.assert_not_called()
            fused.assert_not_called()
            attention = quantized if q8 else ordinary
            self.assertIs(attention.call_args.kwargs["kv"], workspace)
            torch.testing.assert_close(
                attention.call_args.kwargs["indices"], indices.unsqueeze(1)
            )
            if q8:
                ordinary.assert_not_called()
            self.assertEqual(
                buffer.get.call_args.kwargs["retain_for_graph"],
                ppu and case in ("capture", "piecewise", "piecewise_full"),
            )

    def test_q8_workspace_keeps_captured_storage(self):
        compiled = self.compile_backend({"_forward_prefill_sparse_q8kv8"})
        width = 512
        q = torch.zeros((1, 1, 1, width))
        sink = torch.zeros(1)
        slots = torch.tensor([0], dtype=torch.int32)
        indices = torch.tensor([[0, -1]], dtype=torch.int32)
        lengths = torch.ones(1, dtype=torch.int32)
        fp8_dtype = torch.float8_e4m3fn
        layout = object()
        mod = ModuleType("sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90")
        mod.sparse_mla_q8kv8_prefill_fwd = Mock(return_value=(q.squeeze(1), None, None))
        pool = NS(
            get_swa_key_layout=lambda: layout,
            get_swa_key_buffer_radix=lambda _: object(),
            get_extra_key_page_size=lambda _: 32,
            get_extra_key_buffer=lambda _: object(),
        )
        cache = NS(
            swa_token_ids=slots,
            swa_page_size=256,
            c0_combined_indices=indices,
            c0_combined_lens=lengths,
            layer_inputs=lambda *_: (slots, indices, lengths),
        )
        for ratio in (0, 4):
            with self.subTest(ratio=ratio):
                rows = 2 + int(ratio != 0)
                buffer = NS(get=Mock(return_value=torch.empty((rows, 1, width))))
                backend = NS(
                    _prepare_q8kv8_q_and_sink=lambda q, sink: (q, sink, 1.0, 1),
                    _q8kv8_sparse_prefill_log_emitted=True,
                    sparse_prefill_kv_buffer=buffer,
                    forward_metadata=NS(sparse_prefill_cache=cache),
                    softmax_scale=0.125,
                    head_dim_v=width,
                )
                scope = {
                    "torch": torch,
                    "fp8_dtype": fp8_dtype,
                    "KVLayout": NS(V4=layout),
                    "gather_dequant_requant_fp8_paged_dsv4": Mock(),
                    "_sparse_prefill_workspace_used_by_graph": lambda: True,
                }
                exec(compiled, scope)
                with patch.dict(sys.modules, {mod.__name__: mod}):
                    result = scope["_forward_prefill_sparse_q8kv8"](
                        backend, q, 0, ratio, None, pool, None, sink
                    )
                buffer.get.assert_called_once_with(
                    rows, dtype=fp8_dtype, retain_for_graph=True
                )
                self.assertEqual(result.shape, (1, 1, width))
                observed = mod.sparse_mla_q8kv8_prefill_fwd.call_args.kwargs["indices"]
                self.assertEqual(observed.flatten().tolist(), [0, rows - 1])


if __name__ == "__main__":
    unittest.main()
