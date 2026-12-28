"""CPU dispatch checks without importing device extensions."""

import ast
import inspect
import os
import re
import runpy
import sys
import unittest
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[3] / "python/sglang"
KVLayout = runpy.run_path(str(ROOT / "kernels/ops/attention/dsv4/kv_layout.py"))[
    "KVLayout"
]


def load_function(path, name, **scope):
    tree = ast.parse((ROOT / "srt" / path).read_text())
    fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec("from __future__ import annotations\n" + ast.unparse(fn), scope)
    return scope[name]


class TestMegaLayout(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SGLANG_DSV4_KV_LAYOUT", None)
        os.environ.pop("SGLANG_DSV4_COMPRESSED_KV_LAYOUT", None)
        self.platform = NS(device_sm=90)
        self.kernel = NS(dsv4_attn_backend="flashmla_mega")
        self.supported = Mock(return_value=True)
        self.sail = Mock(return_value=True)
        self.select = load_function(
            "mem_cache/deepseek_v4_memory_pool.py",
            "select_dsv4_kv_layout",
            envs=runpy.run_path(str(ROOT / "srt/environ.py"))["envs"],
            get_platform=lambda: self.platform,
            get_exec=lambda: NS(kernel=self.kernel),
            is_sail=self.sail,
            KVLayout=KVLayout,
            _is_hip=False,
            torch=NS(cuda=NS(is_available=lambda: False)),
            flashmla_supports_v41_kv_layouts=self.supported,
        )

    def test_v41f_requires_sm90_qkv_interface(self):
        model = "models/deepseek_v4.py"
        probe = load_function(model, "_v41f_has_interface", inspect=inspect, re=re)
        enabled = load_function(
            model,
            "_v41f_enabled_projections",
            envs=NS(
                SGLANG_OPT_V41F_QKV_LORA=NS(get=lambda: True),
                SGLANG_OPT_V41F_WV_O=NS(get=lambda: False),
            ),
            _is_sail=True,
            get_device_sm=lambda: self.platform.device_sm,
            get_exec=lambda: NS(deterministic=NS(enable_deterministic_inference=False)),
            get_lora=lambda: NS(enable_lora=False),
            _v41f_has_interface=probe,
        )

        def qkv(
            x,
            qkv_weight,
            q_b_weight,
            q_norm_weight,
            kv_norm_weight,
            positions,
            cos_sin,
            slots,
            q,
            cache,
            eps=1e-6,
        ):
            pass

        ops = NS(v41f_qkv_lora=qkv)
        modules = {
            "deep_gemm": NS(experimental=ops),
            "sglang.srt.batch_invariant_ops": NS(
                is_batch_invariant_mode_enabled=lambda: False
            ),
        }
        with patch.dict(sys.modules, modules):
            self.assertEqual(enabled(), (False, False))
            ops.ppu0017_v41f_qkv_lora = lambda *args, q_lora: None
            self.assertEqual(enabled(), (False, False))
            ops.ppu0017_v41f_qkv_lora = qkv
            self.assertEqual(enabled(), (True, False))
            self.platform.device_sm = 89
            self.assertEqual(enabled(), (True, False))
            del ops.v41f_qkv_lora
            self.assertEqual(enabled(), (False, False))

    def test_v41f_writes_528_byte_slots_and_rejects_legacy_layout(self):
        torch = MagicMock()
        x = MagicMock(shape=(2, 5120), dtype=torch.bfloat16)
        x.new_empty.return_value.shape = (2, 32768)
        core = NS(
            positions=MagicMock(shape=(2,), dtype=torch.int32),
            v41f_qkv_slots=MagicMock(),
        )
        core.v41f_qkv_slots.numel.return_value = 2
        backend = NS(get_v41f_qkv_core_metadata=lambda: core)
        pool = MagicMock(kv_layout=KVLayout.V4, request_window=None, swa_page_size=256)
        raw = pool.get_swa_raw_buffer.return_value
        raw.ndim, raw.dtype, raw.shape = 2, torch.uint8, (4, 256 * 528)
        raw.stride.side_effect = (256 * 528, 1).__getitem__
        layer = NS(
            _log_v41f_projection=Mock(),
            layer_id=0,
            n_local_heads=64,
            head_dim=512,
            eps=1e-6,
            mega_cos_sin_cache=object(),
            _v41f_qkv_weights=(1, 2, NS(shape=(32768, 1280)), 4, 5, 6),
        )
        project = load_function(
            "models/deepseek_v4.py",
            "_try_v41f_qkv_lora",
            torch=torch,
            is_cp_active=lambda _: False,
            get_token_to_kv_pool=lambda: pool,
            ppu_mega_packed_scales=lambda: True,
            sglang_per_token_group_quant_fp8=lambda *a, **kw: (7, 8),
        )
        kernel = Mock()
        modules = {
            "deep_gemm": NS(experimental=NS(ppu0017_v41f_qkv_lora=kernel)),
            "sglang.kernels.ops.attention.dsv4.kv_layout": NS(KVLayout=KVLayout),
            "sglang.kernels.ops.attention.dsv4.v41f_swa": NS(
                store_rank_ordered_rows=None
            ),
        }
        with patch.dict(sys.modules, modules):
            self.assertIsNone(project(layer, x, (7, 8), None, backend))
            kernel.assert_not_called()
            pool.kv_layout = KVLayout.V41_NEW
            result = project(layer, x, (7, 8), None, backend)
        self.assertIs(result, x.new_empty.return_value.view.return_value)
        raw.as_strided.assert_called_once_with(
            (4, 256, 1, 528), (256 * 528, 528, 528, 1)
        )
        kernel.assert_called_once_with(
            (7, 8),
            (1, 2),
            layer._v41f_qkv_weights[2:4],
            5,
            6,
            core.positions,
            layer.mega_cos_sin_cache,
            core.v41f_qkv_slots,
            x.new_empty.return_value,
            raw.as_strided.return_value,
            layer.eps,
        )

    def test_wo_a_selects_only_the_device_abi(self):
        path = "layers/attention/dsv4/ppu_mega_prefill.py"
        for sm in (80, 89, 90):
            with self.subTest(sm=sm):
                cuda = NS(get_device_capability=lambda: divmod(sm, 10))
                packed = load_function(
                    "utils/device.py",
                    "ppu_mega_packed_scales",
                    torch=NS(cuda=cuda),
                    is_sail=lambda: True,
                    lru_cache=lru_cache,
                )
                scope = dict(ppu_mega_packed_scales=packed, lru_cache=lru_cache)
                dense = load_function(path, "_wo_a_dense_gemm", **scope)
                grouped = load_function(path, "wo_a_grouped_gemm", **scope)
                dg = NS()
                for prefix in ("", "ppu0017_"):
                    for name in ("fp8_gemm_nt", "m_grouped_fp8_fp4_gemm_nt_masked"):
                        setattr(dg, prefix + name, lambda p=prefix: p)
                expected = "ppu0017_" if sm == 90 else ""
                with patch.dict(sys.modules, {"deep_gemm": dg}):
                    self.assertEqual(dense(dg)(), expected)
                    self.assertEqual(grouped()(), expected)
                    delattr(dg, expected + "fp8_gemm_nt")
                    delattr(dg, expected + "m_grouped_fp8_fp4_gemm_nt_masked")
                    grouped.cache_clear()
                    self.assertIsNone(dense(dg))
                    self.assertIsNone(grouped())

    def test_default_is_local_to_mega(self):
        self.assertEqual(self.select(), (KVLayout.V41_NEW, "auto"))
        self.assertNotIn("SGLANG_DSV4_KV_LAYOUT", os.environ)
        self.kernel.dsv4_attn_backend = "flashmla"
        self.assertEqual(self.select(), (KVLayout.V4, None))
        self.kernel.dsv4_attn_backend = "flashmla_mega"
        self.platform.device_sm = 89
        self.assertEqual(self.select(), (KVLayout.V4, None))
        self.supported.assert_called_once_with(standalone_only=True)

    def test_explicit_modes_and_compression(self):
        os.environ["SGLANG_DSV4_COMPRESSED_KV_LAYOUT"] = "fp8"
        self.assertEqual(self.select(), (KVLayout.V41_NEW, "fp8"))
        for mode, layout in (
            ("v4", KVLayout.V4),
            ("v41", KVLayout.V41),
            ("v41_new", KVLayout.V41_NEW),
            ("auto", KVLayout.V41_NEW),
        ):
            with self.subTest(mode=mode):
                os.environ["SGLANG_DSV4_KV_LAYOUT"] = mode
                if mode == "v41":
                    with self.assertRaisesRegex(ValueError, "token-interleaved"):
                        self.select()
                else:
                    self.assertEqual(self.select(), (layout, "fp8"))

    def test_legacy_standalone_with_new_sgl_kernel(self):
        probe = load_function(
            "mem_cache/deepseek_v4_memory_pool.py",
            "flashmla_supports_v41_kv_layouts",
            is_sail=lambda: False,
        )
        legacy = NS(flash_mla_with_kvcache=NS(__doc__="584"))
        current = NS(flash_mla_with_kvcache=NS(__doc__="528 288"))
        with patch.dict(
            sys.modules, {"flash_mla": legacy, "sgl_kernel.flash_mla": current}
        ):
            self.assertFalse(probe(standalone_only=True))
            self.assertTrue(probe())

    def test_old_wheel(self):
        self.supported.return_value = False
        self.assertEqual(self.select(), (KVLayout.V4, None))
        os.environ["SGLANG_DSV4_KV_LAYOUT"] = "v41_new"
        with self.assertRaisesRegex(AssertionError, "528"):
            self.select()

    def test_cuda_mega(self):
        self.sail.return_value = False
        self.platform.device_sm = 100
        self.select.__globals__["torch"] = NS(
            version=NS(cuda="13"),
            cuda=NS(is_available=lambda: True, get_device_capability=lambda: (10, 0)),
        )
        self.assertEqual(self.select(), (KVLayout.V41, "auto"))

    def test_early_verify_keeps_captured_addresses(self):
        install = load_function(
            "layers/attention/deepseek_v4_backend.py",
            "_install_early_verify_metadata",
            torch=NS(int32="int32"),
            _GraphBucket=NS(TARGET_VERIFY=0),
        )
        backend = MagicMock()
        backend.cuda_graph_metadata_of_bucket_and_bs = [{}]
        pool = backend.token_to_kv_pool
        pool.request_window = pool.swa_req_ring_size = None
        backend._v41f_qkv_slots_enabled = True
        first, second = MagicMock(), MagicMock()
        backend.make_forward_metadata_from_raw_verify.side_effect = [first, second]
        core = first.core_attn_metadata

        def rebind(other):
            core.swa_out_cache_loc = core.v41f_qkv_slots = None

        first.copy_.side_effect = rebind
        swa, updated = MagicMock(), MagicMock()
        pool.translate_loc_from_full_to_swa.return_value.to.side_effect = [swa, updated]
        install(backend, graph_key=1, raw_metadata=None, out_cache_loc=Mock())
        slots = swa.masked_fill.return_value
        self.assertIs(core.v41f_qkv_slots, slots)
        install(backend, graph_key=1, raw_metadata=None, out_cache_loc=Mock())
        self.assertIs(core.swa_out_cache_loc, swa)
        self.assertIs(core.v41f_qkv_slots, slots)
        swa.copy_.assert_called_once_with(updated)
        slots.copy_.assert_called_once_with(updated)
        slots.copy_.return_value.masked_fill_.assert_called_once_with(updated == 0, -1)


if __name__ == "__main__":
    unittest.main()
