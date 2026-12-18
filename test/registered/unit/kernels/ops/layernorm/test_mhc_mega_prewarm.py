"""CPU tests for MegaMHC load-time prewarm and TP ordering."""

import ast
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

SRC = Path(__file__).resolve().parents[6] / "python/sglang"
ADAPTER = "sglang.kernels.ops.layernorm.mhc_mega"
PREFILL = "SGLANG_OPT_DSV41_MEGA_MHC_PREFILL"
DECODE = "SGLANG_OPT_DSV41_MEGA_MHC_DECODE"
PRECOMPILE = "SGLANG_JIT_DEEPGEMM_PRECOMPILE"
TILELANG = "SGLANG_OPT_USE_TILELANG_MHC_PRE"


def _load_functions(path, scope, *names, class_name=None):
    # Execute production host code without importing accelerator backends.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = tree.body
    if class_name is not None:
        body = next(
            n.body for n in body if isinstance(n, ast.ClassDef) and n.name == class_name
        )
    functions = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    tree.body = [*ast.parse("from __future__ import annotations").body, *functions]
    exec(compile(tree, str(path), "exec"), scope)


@pytest.fixture
def adapter(monkeypatch):
    for flag in (PREFILL, DECODE, PRECOMPILE):
        monkeypatch.setenv(flag, "1")
    scope = dict(
        envs=envs,
        torch=torch,
        logger=logging.getLogger(__name__),
        _is_sail=True,
        _mega_mhc_supported=lambda: True,
    )
    _load_functions(
        SRC / "kernels/ops/layernorm/mhc_mega.py",
        scope,
        "get_mhc_mega_token_representatives",
        "prewarm_mhc_mega",
    )
    return scope


def test_token_representatives(adapter):
    representatives = adapter["get_mhc_mega_token_representatives"]
    rows = representatives(4096, include_prefill=True, include_decode=True)
    assert {1, 32, 65, 68, 484, 1249, 3776, 4096} <= set(rows)
    assert rows == tuple(m for m in range(1, 4097) if m % 32 in {0, 1, 4})
    assert representatives(4096, include_prefill=False, include_decode=False) == ()
    for limit in (0, -1):
        assert representatives(limit, include_prefill=True, include_decode=True) == ()
    prefill = representatives(100_000, include_prefill=True, include_decode=False)
    assert prefill[-1] == 16384
    assert representatives(4096, include_prefill=False, include_decode=True)[-1] == 256
    assert representatives(
        4096, include_prefill=False, include_decode=True, decode_max_tokens=3
    ) == (1, 3)
    assert representatives(
        4096, include_prefill=False, include_decode=True, decode_max_tokens=0
    ) == (1,)


@pytest.fixture
def prewarm_args():
    return dict(
        residual_template=SimpleNamespace(
            shape=(1, 4, 5120), ndim=3, device=torch.device("meta"), is_cuda=True
        ),
        fn=object(),
        scale=object(),
        base=object(),
        weight=object(),
        rms_eps=1e-6,
        hc_eps=1e-5,
        norm_eps=1e-6,
        sinkhorn_iters=20,
    )


@pytest.mark.parametrize("include_mxfp8,flashinfer", [(False, False), (True, True)])
def test_dispatch_modes_reuse_buffers(
    adapter, prewarm_args, monkeypatch, include_mxfp8, flashinfer
):
    buffers = []
    events = []
    pairs = {}

    def zeros(*args, **kwargs):
        assert torch.is_inference_mode_enabled()
        buf = torch.zeros(*args, **kwargs)
        buffers.append(buf)
        return buf

    def pair(rows, hidden, device, *, flashinfer):
        assert torch.is_inference_mode_enabled()
        events.append((rows, "allocate_pair", flashinfer))
        assert hidden == 5120 and device.type == "meta"
        y_fp8 = torch.empty((rows, hidden), device=device, dtype=torch.float8_e4m3fn)
        y_sf = torch.empty((rows, hidden // 128), device=device, dtype=torch.int32)
        pairs[rows] = y_fp8, y_sf
        return pairs[rows]

    def dispatch(x, residual, pre, post, comb, *args, y_fp8=None, y_gemm_sf=None):
        assert torch.is_inference_mode_enabled()
        rows = x.shape[0]
        for view, buf in zip((x, residual, pre, post, comb), buffers, strict=True):
            assert view.shape == (rows, *buf.shape[1:]) and view.is_contiguous()
            assert view.untyped_storage() is buf.untyped_storage()
        assert args == tuple(
            prewarm_args[name]
            for name in (
                "fn",
                "scale",
                "base",
                "weight",
                "rms_eps",
                "hc_eps",
                "norm_eps",
                "sinkhorn_iters",
            )
        )
        if y_fp8 is None:
            assert y_gemm_sf is None
            events.append((rows, "bf16"))
            # A declined dispatch is not counted.
            return None if rows == 1 else object()
        events.append((rows, "mxfp8"))
        assert y_fp8 is pairs[rows][0] and y_gemm_sf is pairs[rows][1]
        return object()

    adapter["torch"] = SimpleNamespace(
        zeros=zeros,
        inference_mode=torch.inference_mode,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
    )
    adapter["try_mhc_mega_boundary"] = dispatch
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.models.deepseek_v4_mhc",
        SimpleNamespace(empty_deepgemm_mxfp8_pair=pair) if include_mxfp8 else None,
    )
    count = adapter["prewarm_mhc_mega"](
        **prewarm_args,
        max_num_tokens=5,
        include_mxfp8=include_mxfp8,
        flashinfer_mxfp8=flashinfer,
    )

    assert [(tuple(b.shape), b.dtype) for b in buffers] == [
        ((5, 5120), torch.bfloat16),
        ((5, 4, 5120), torch.bfloat16),
        ((5, 4), torch.float32),
        ((5, 4), torch.float32),
        ((5, 4, 4), torch.float32),
    ]
    expected = []
    for rows in (1, 4, 5):
        expected.append((rows, "bf16"))
        if include_mxfp8:
            expected.extend([(rows, "allocate_pair", flashinfer), (rows, "mxfp8")])
    assert events == expected
    assert count == (5 if include_mxfp8 else 2)


@pytest.mark.parametrize(
    "reason",
    ["off", "no_precompile", "unsupported", "sail_hidden", "cpu_template", "no_rows"],
)
def test_skips_without_allocating(adapter, prewarm_args, monkeypatch, reason):
    if reason == "off":
        monkeypatch.setenv(PREFILL, "0")
        monkeypatch.setenv(DECODE, "0")
    elif reason == "no_precompile":
        monkeypatch.setenv(PRECOMPILE, "0")
    elif reason == "unsupported":
        adapter["_mega_mhc_supported"] = lambda: False
    elif reason == "sail_hidden":
        prewarm_args["residual_template"].shape = (1, 4, 4096)
    elif reason == "cpu_template":
        prewarm_args["residual_template"].is_cuda = False

    def unexpected(*args, **kwargs):
        pytest.fail("Skipped prewarm must not allocate or dispatch")

    adapter["torch"] = SimpleNamespace(zeros=unexpected)
    adapter["try_mhc_mega_boundary"] = unexpected
    max_rows = 0 if reason == "no_rows" else 5
    assert adapter["prewarm_mhc_mega"](**prewarm_args, max_num_tokens=max_rows) == 0


@pytest.mark.parametrize("chunked,expected", [(4, [1, 4]), (0, [1, 4, 5])])
def test_reads_schedule(adapter, prewarm_args, monkeypatch, chunked, expected):
    schedule = SimpleNamespace(chunked_prefill_size=chunked, max_prefill_tokens=5)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_schedule=lambda: schedule),
    )
    rows = []

    def dispatch(x, *args):
        rows.append(x.shape[0])
        return object()

    adapter["try_mhc_mega_boundary"] = dispatch
    assert adapter["prewarm_mhc_mega"](**prewarm_args) == len(expected)
    assert rows == expected


@pytest.mark.parametrize(
    "rank,tilelang,jit,layout,expected",
    [
        (0, False, True, True, "layout mega barrier sync cache barrier"),
        (1, False, True, False, "barrier mega sync cache barrier"),
        (None, False, True, "unpublished", "layout mega sync cache"),
        (0, True, True, False, "pre post mega barrier sync cache barrier"),
        (1, True, False, False, "pre post sync cache barrier"),
        (0, False, False, False, ""),
    ],
)
def test_model_prewarm_order(monkeypatch, rank, tilelang, jit, layout, expected):
    monkeypatch.setenv(PREFILL, "0")
    monkeypatch.setenv(DECODE, "1")
    monkeypatch.setenv(PRECOMPILE, str(int(jit)))
    monkeypatch.setenv(TILELANG, str(int(tilelang)))
    events = []

    class Layer(SimpleNamespace):
        pass

    weight = torch.empty(5120, device="meta", dtype=torch.bfloat16)
    layer = Layer(
        hc_mult=4,
        hidden_size=5120,
        hc_attn_fn=torch.empty((24, 4 * 5120), device="meta"),
        hc_attn_scale=object(),
        hc_attn_base=object(),
        rms_norm_eps=1e-6,
        hc_eps=1e-5,
        hc_sinkhorn_iters=20,
        input_layernorm=SimpleNamespace(weight=weight, variance_epsilon=1e-6),
    )
    other_layer = Layer(
        self_attn=SimpleNamespace(accepts_deepgemm_mxfp8_input=lambda: bool(layout))
    )
    model = SimpleNamespace(
        _mhc_prewarmed_at_load=False,
        model=SimpleNamespace(layers=[object(), layer, other_layer]),
    )

    def pre(**kwargs):
        assert kwargs["residual"].shape == (1, 4, 5120)
        assert kwargs["n_splits"] == 1 and kwargs["n_splits_pre"] == 32
        events.append("pre")

    def post(**kwargs):
        assert kwargs["x"].shape == (1, 5120)
        assert kwargs["post_layer_mix"].shape == (1, 4, 1)
        assert kwargs["comb_res_mix"].shape == (1, 4, 4)
        events.append("post")

    def mega(**kwargs):
        assert kwargs["residual_template"].shape == (1, 4, 5120)
        assert kwargs["residual_template"].untyped_storage() is weight.untyped_storage()
        assert kwargs["fn"] is layer.hc_attn_fn
        assert kwargs["include_mxfp8"] is bool(layout)
        assert kwargs["flashinfer_mxfp8"] is (layout is True)
        events.append("mega")

    def flashinfer():
        events.append("layout")
        if layout == "unpublished":
            raise ValueError("exec context is not published")
        return layout

    monkeypatch.setitem(sys.modules, ADAPTER, SimpleNamespace(prewarm_mhc_mega=mega))
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.layernorm.mhc",
        SimpleNamespace(prewarm_mhc_pre=pre, mhc_post=post),
    )
    tp_group = (
        None
        if rank is None
        else SimpleNamespace(
            rank_in_group=rank, barrier=lambda: events.append("barrier")
        )
    )
    scope = dict(
        torch=SimpleNamespace(
            zeros=torch.zeros,
            bfloat16=torch.bfloat16,
            float32=torch.float32,
            cuda=SimpleNamespace(
                synchronize=lambda: events.append("sync"),
                empty_cache=lambda: events.append("cache"),
            ),
        ),
        time=time,
        logger=logging.getLogger(__name__),
        envs=envs,
        get_parallel=lambda: SimpleNamespace(tp_group=tp_group),
        DeepseekV4DecoderLayer=Layer,
        deepgemm_pair_takes_flashinfer=flashinfer,
        MHC_POST_MULT_VALUE=2.0,
        _is_npu=False,
        _is_xpu=False,
    )
    _load_functions(
        SRC / "srt/models/deepseek_v4.py",
        scope,
        "_prewarm_mhc_kernels",
        class_name="DeepseekV4ForCausalLM",
    )
    scope["_prewarm_mhc_kernels"](model)
    scope["_prewarm_mhc_kernels"](model)
    assert model._mhc_prewarmed_at_load
    assert events == expected.split()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
