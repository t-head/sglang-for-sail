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

    def test_ppu_indexer_tiles(self):
        path = "../kernels/ops/gemm/tiny_gemm.py"
        tree = ast.parse((ROOT / "srt" / path).read_text())
        device = Mock()
        scope = dict(
            torch=NS(cuda=device, bfloat16="bf16"),
            SIMTSchedule=NS,
            is_sail_runtime=self.sail,
            _arch_family=lambda: "sm90",
            _MMA_TILE_N=16,
            _MMA_CHUNK_K=64,
        )
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(
                node.targets[0], "id", ""
            ) == "_PPU17_INDEXER_SIMT":
                exec(ast.unparse(node), scope)
        schedule = load_function(path, "_ppu17_indexer_schedule", **scope)
        scope["_ppu17_indexer_schedule"] = schedule
        mma = load_function(path, "_supports_mma", **scope)
        device.get_device_capability.return_value = (9, 0)
        for n, k, tile in [(32, 5120, 1), (128, 512, 4)]:
            self.assertFalse(mma(n, k, "bf16"))
            self.assertEqual(schedule(n, k), NS(n_tile=tile, max_m_tile=8, rows_per_lane=1))
        self.assertIsNone(schedule(64, 5120))
        self.sail.return_value = False
        self.assertTrue(mma(32, 5120, "bf16"))
        self.sail.return_value = True
        device.get_device_capability.return_value = (8, 9)
        self.assertIsNone(schedule(32, 5120))

    def test_low_ratio_and_tiny_thresholds(self):
        path = "layers/attention/dsv4/dsv41_sparse.py"
        cuda = Mock()
        cuda.is_available.return_value = True
        for sm, sail, fused, limit in (
            (80, True, False, -1),
            (89, True, True, -1),
            (90, True, True, 32),
            (89, False, False, -1),
            (90, False, True, 32),
        ):
            cuda.get_device_capability.return_value = divmod(sm, 10)
            scope = dict(
                is_sail=lambda: sail,
                get_device_sm=lambda: sm,
                torch=NS(cuda=cuda, version=NS(hip=None)),
                _TINY_GEMM_SHAPES=((32, 5120), (128, 512)),
            )
            self.assertEqual(load_function(path, "fused_low_ratio_compress_supported", **scope)(), fused)
            maximum = load_function(path, "_tiny_gemm_max_m", **scope)
            self.assertEqual(maximum(32, 5120), limit)
            self.assertEqual(maximum(128, 512), limit)
            self.assertEqual(maximum(32, 4096), -1)

    def test_indexer_projection_policy(self):
        path = "layers/attention/dsv4/dsv41_sparse.py"
        class Projection:
            weight = object()
            bias = None

            def __call__(self, x):
                return "module", None

        tiny = Mock(return_value="simt")
        dense = Mock(return_value="deepgemm")
        observed = Mock(return_value=False)
        project = load_function(
            path, "head_weights_raw", ReplicatedLinear=Projection,
            torch=NS(compiler=NS(is_compiling=lambda: False)),
            _weights_proj_observed=observed, tiny_gemm_bf16=tiny,
            try_ppu_indexer_weights=dense,
        )
        layer = NS(weights_proj=Projection(), _ppu_sm=89, weights_proj_small_max_m=-1)
        x = NS(shape=(32, 5120), is_cuda=True)
        self.assertEqual(project(layer, x), "deepgemm")
        layer._ppu_sm, layer.weights_proj_small_max_m = 90, 32
        self.assertEqual(project(layer, x), "simt")
        observed.return_value = True
        self.assertEqual(project(layer, x), "module")
        observed.return_value = False
        x.shape = (33, 5120)
        self.assertEqual(project(layer, x), "deepgemm")
        dense.return_value = None
        self.assertEqual(project(layer, x), "module")
        layer.weights_proj = type("Adapter", (Projection,), {})()
        x.shape = (32, 5120)
        self.assertEqual(project(layer, x), "module")

    def test_indexer_weights_release_guards(self):
        path = "layers/quantization/unquant.py"
        enabled = Mock(return_value=True)
        route = Mock(return_value="deepgemm")
        x = Mock(ndim=2, shape=(33, 5120), is_cuda=True)
        x.data_ptr.return_value = 16
        w = Mock()
        w.data_ptr.return_value = 32
        for sm in (80, 89, 90):
            project = load_function(
                path, "try_ppu_indexer_weights",
                _PPU_BF16_DENSE_DEVICE_SM=sm,
                envs=NS(SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM=NS(get=enabled)),
                deep_gemm_wrapper=NS(ENABLE_JIT_DEEPGEMM=True),
                get_bf16_gemm_backend=lambda: NS(is_auto=lambda: True),
                is_batch_invariant_mode_enabled=lambda: False,
                torch=NS(compiler=NS(is_compiling=lambda: False)),
                _is_k_major_bf16_dense=lambda x, w, bias: bias is None,
                _ppu_bf16_dense_linear=route,
            )
            enabled.return_value = True
            self.assertEqual(project(x, w), None if sm == 80 else "deepgemm")
            self.assertIsNone(project(x, w, object()))
            x.data_ptr.return_value = 18
            self.assertIsNone(project(x, w))
            x.data_ptr.return_value = 16
            enabled.return_value = False
            self.assertIsNone(project(x, w))

    def test_index_key_projection(self):
        class Linear:
            weight = object()

            def __call__(self, x):
                return "linear"

        project = load_function(
            "layers/attention/dsv4/dsv41_sparse.py", "forward_wk",
            nn=NS(Linear=Linear), torch=NS(compiler=NS(is_compiling=lambda: False)),
            _weights_proj_observed=lambda layer: False,
            tiny_gemm_bf16=Mock(return_value="simt"),
            try_deepgemm_bf16_linear=Mock(return_value="deepgemm"),
        )
        layer = NS(_ppu_sm=90, wk_small_max_m=32, wk=Linear())
        self.assertEqual(project(layer, NS(shape=(32, 512))), "simt")
        self.assertEqual(project(layer, NS(shape=(33, 512))), "deepgemm")
        layer._ppu_sm, layer.wk_small_max_m = 89, -1
        self.assertEqual(project(layer, NS(shape=(32, 512))), "linear")

    def test_decode_blocks_fusion(self):
        path = "layers/attention/dsv4/v41_indexer/sparse_table.py"
        tree = ast.parse((ROOT / "srt" / path).read_text())
        for name in ("publish_decode", "_publish_decode_chunked"):
            fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
            calls = [ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)]
            self.assertEqual(calls.count("select_decode_blocks"), 1)
            self.assertNotIn("candidate_row_lens", calls)
        torch = MagicMock(bfloat16="bf16")
        supports = load_function(
            "hardware_backend/sail/dsv4/deep_select.py", "supports_v900_topk",
            torch=torch, wheel_available=lambda: True,
        )
        for sm, dtype, fused in [(89, "bf16", False), (90, "bf16", True), (90, "fp32", False)]:
            torch.cuda.get_device_capability.return_value = divmod(sm, 10)
            module = NS(supports_v900_topk=supports, aligned_bf16_width=lambda n: n,
                        sail_topk=Mock(return_value=(None, "blocks")))
            jit, sort = Mock(), Mock()
            lens = Mock(return_value=("nblocks", "valid"))
            select = load_function(
                "../kernels/ops/attention/dsv4/candidate_blocks.py", "select_decode_blocks",
                is_sail_runtime=lambda: True, torch=torch, CANDIDATE_BLOCK_SIZE=8,
                triton=Mock(), _jit_block_amax_module=jit, candidate_row_lens=lens,
                amax_topk_blocks=Mock(), sort_candidate_blocks=sort,
            )
            with patch.dict(sys.modules, {"sglang.srt.hardware_backend.sail.dsv4.deep_select": module}):
                select(Mock(dtype=dtype, shape=(128, 65536)), Mock(), 1024, Mock(), 64)
            self.assertEqual(jit.return_value.with_lens.called, fused)
            self.assertEqual(sort.call_args.kwargs.get("keep_newest", False), fused)
            self.assertEqual(lens.called, not fused)

    def test_prefill_fp8_widening_is_hopper_only(self):
        platform = NS(is_sm90=True)
        widen = load_function(
            "../kernels/ops/attention/dsv4/index_logits.py",
            "flat_index_logits_widen_to_fp8",
            get_platform=lambda: platform,
            is_sail=self.sail,
        )
        self.assertFalse(widen())
        self.sail.return_value = False
        self.assertTrue(widen())
        platform.is_sm90 = False
        self.assertFalse(widen())

    def test_mega_backend_selection(self):
        hook = "arg_groups/deepseek_v4_hook.py"
        platform = NS(is_sail=True, device_sm=90)
        supported = load_function(
            hook, "_supports_dsv4_mega", get_platform=lambda: platform
        )
        model = NS(model_type="deepseek_v41")
        cfg = NS(device="cuda", kv_cache_dtype="fp8_e4m3", disaggregation_mode="null")
        layout = Mock()
        layout.is_set.return_value = False
        parallel = Mock(return_value=False)
        choose = load_function(
            hook,
            "_default_dsv4_attention_backend",
            resolving_view=lambda args: cfg,
            model_config_of=lambda args: NS(hf_config=model),
            envs=NS(SGLANG_DSV4_KV_LAYOUT=layout),
            _attention_is_tensor_parallel=parallel,
            _supports_dsv4_mega=supported,
        )
        for sm in (80, 89, 90, 100):
            with self.subTest(sm=sm):
                platform.device_sm = sm
                self.assertEqual(supported(auto=False), sm in (89, 90))
                self.assertEqual(choose(None), "flashmla_mega" if sm == 90 else "flashmla")
        platform.device_sm = 90
        for obj, field, value in (
            (model, "model_type", "deepseek_v4"),
            (cfg, "kv_cache_dtype", "bf16"),
            (cfg, "device", "cpu"),
        ):
            with patch.object(obj, field, value):
                self.assertEqual(choose(None), "flashmla")
        parallel.return_value = True
        self.assertEqual(choose(None), "flashmla")
        parallel.return_value = False
        layout.is_set.return_value = True
        layout.get.return_value = "v4"
        self.assertEqual(choose(None), "flashmla")
        layout.get.return_value = "v41_new"
        self.assertEqual(choose(None), "flashmla_mega")
        platform.is_sail = False
        for blackwell in (False, True):
            device = NS(is_sm100_supported=lambda: blackwell)
            with patch.dict(sys.modules, {"sglang.srt.utils.device": device}):
                self.assertEqual(supported(auto=True), blackwell)
                self.assertEqual(supported(auto=False), blackwell)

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
