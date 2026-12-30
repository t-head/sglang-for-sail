"""Host contracts for orchestration with isolated GPU boundaries, not numerics."""

import __future__

import ast
import copy
import functools
import inspect
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[5]
ATTN = ROOT / "python/sglang/kernels/ops/attention"
RUNTIME = ROOT / "python/sglang/srt/layers/attention/linear"


def load_function(path, name, context):
    node = copy.deepcopy(
        next(
            n
            for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
    )
    node.decorator_list = []
    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        context,
    )
    return context[name]


@pytest.mark.parametrize(
    "name,runtime_counts",
    [
        (
            "gdn_conv_gates_prefix_unified_cu_kernel",
            {"NQK", "NV", "NG", "CQK", "CV", "OWNERS"},
        ),
        ("_conv_stripes", {"TASKS", "OWNERS"}),
        ("_gates_prefix_unified", {"TASKS"}),
    ],
)
def test_conv_workload_counts_remain_runtime(name, runtime_counts):
    """Workload counts must not become exact-value JIT keys anywhere in the call chain."""
    tree = ast.parse((ATTN / "gdn_conv_gates_prefix_unified.py").read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    arguments = {arg.arg: arg.annotation for arg in function.args.args}
    assert runtime_counts <= arguments.keys()
    assert all(arguments[count] is None for count in runtime_counts)
    for node in ast.walk(function):
        if (
            isinstance(node, ast.AnnAssign)
            and ast.unparse(node.annotation) == "gl.constexpr"
        ):
            dependencies = {
                child.id
                for child in ast.walk(node.value)
                if isinstance(child, ast.Name)
            }
            assert not dependencies & runtime_counts, ast.unparse(node)


def install_boundary(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


class TensorMeta:
    def __init__(self, shape=(1, 9, 2, 128), dtype="bf16", packed=True):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = "cuda:0"
        self.is_cuda = True
        self.packed = packed
        self.updates = 0
        self.contiguous_calls = 0

    def zero_(self):
        self.zero_calls = self.__dict__.get("zero_calls", 0) + 1
        return self

    def contiguous(self):
        self.contiguous_calls += 1
        return self if self.packed else TensorMeta(self.shape, self.dtype)

    def is_contiguous(self):
        return self.packed

    def __getitem__(self, index):
        return TensorMeta(self.shape[1:], self.dtype)

    def __len__(self):
        return self.shape[0]

    def numel(self):
        import math

        return math.prod(self.shape)

    def stride(self, dim=None):
        import math

        if dim is None:
            return tuple(self.stride(i) for i in range(len(self.shape)))
        return math.prod(self.shape[dim % len(self.shape) + 1 :])

    def float(self):
        return TensorMeta(self.shape, "fp32")

    def transpose(self, first, second):
        shape = list(self.shape)
        shape[first], shape[second] = shape[second], shape[first]
        return TensorMeta(tuple(shape), self.dtype)

    def view_as(self, other):
        return TensorMeta(other.shape, self.dtype)

    def view(self, *shape):
        return TensorMeta(shape, self.dtype)

    def to(self, dtype):
        assert dtype == self.dtype
        return self


def load_chunk_entry(context):
    context["torch"] = SimpleNamespace(
        float32="fp32",
        _C=SimpleNamespace(_is_alias_of=lambda a, b: a is b),
        set_grad_enabled=Mock(),
    )
    load_function(ATTN / "fla/utils.py", "has_packed_slots", context)
    forward = load_function(ATTN / "fla/chunk.py", "forward", context)
    context["ChunkGatedDeltaRuleFunction"] = SimpleNamespace(
        apply=lambda *args: forward(None, *args)
    )
    return load_function(ATTN / "fla/chunk.py", "chunk_gated_delta_rule", context)


@pytest.mark.parametrize(
    "conv,wu,norm_output",
    [(bool(a), bool(b), bool(c)) for a in range(2) for b in range(2) for c in range(2)],
)
def test_public_chunk_scan_norm_and_state_ownership(monkeypatch, conv, wu, norm_output):
    fused_wu = Mock(return_value=("fused_w", "fused_u"))
    install_boundary(
        monkeypatch,
        "sglang.kernels.ops.attention.fla.gdn_chunk_kkt_solve_wu",
        gdn_chunk_kkt_solve_wu=fused_wu,
    )
    norm = Mock(side_effect=lambda x: x)
    scan = Mock(side_effect=lambda g, **kw: g)
    intra = Mock(return_value=("native_w", "native_u", "A"))
    state = TensorMeta((4, 2, 128, 128))
    value = TensorMeta()

    def update(**kwargs):
        assert kwargs["initial_state"] is state
        state.updates += 1
        assert (kwargs["w"], kwargs["u"]) == (
            ("fused_w", "fused_u") if wu else ("native_w", "native_u")
        )
        return "h", value

    output = Mock(return_value=TensorMeta())
    gated_output = Mock(return_value=TensorMeta())
    install_boundary(
        monkeypatch,
        "sglang.kernels.ops.attention.gdn_chunk_output_gated_rmsnorm",
        gdn_chunk_output_gated_rmsnorm=gated_output,
    )
    context = dict(
        l2norm_fwd=norm,
        chunk_local_cumsum=scan,
        chunk_gated_delta_rule_fwd_intra=intra,
        chunk_gated_delta_rule_fwd_h=update,
        chunk_fwd_o=output,
        CHUNK_SIZE=64,
        SUPPRESS_LEVEL=0,
    )
    load_function(ATTN / "fla/chunk.py", "chunk_gated_delta_rule_fwd", context)
    run = load_chunk_entry(context)
    x = TensorMeta()
    chunks, slots, cu = object(), TensorMeta((2,), "int32"), TensorMeta((3,), "int32")
    gate = TensorMeta((1, 9, 2))
    output_norm = (
        (TensorMeta((9, 2, 128)), TensorMeta((128,)), 1e-6) if norm_output else None
    )
    result = run(
        x,
        x,
        x,
        gate,
        gate,
        initial_state=state,
        initial_state_indices=slots,
        cu_seqlens=cu,
        chunk_indices=chunks,
        use_qk_l2norm_in_kernel=not conv,
        g_is_cumsum=conv,
        use_fused_kkt_wu=wu,
        output_norm=output_norm,
    )
    assert result[0].shape == value.shape and result[1:] == (None, "h")
    context["torch"].set_grad_enabled.assert_not_called()
    assert state.updates == 1
    assert norm.call_count == (0 if conv else 2)
    assert scan.call_count == (0 if conv else 1)
    assert fused_wu.call_count == int(wu)
    assert intra.call_count == int(not wu)
    if wu:
        assert fused_wu.call_args.args[2].dtype == "fp32"
        assert fused_wu.call_args.args[3].dtype == "fp32"
    assert output.call_count == int(output_norm is None)
    assert gated_output.call_count == int(output_norm is not None)
    if output_norm is None:
        assert output.call_args.kwargs["chunk_indices"] is chunks
        assert output.call_args.kwargs["v"] is value
    else:
        assert gated_output.call_args.args[2] is value
        assert gated_output.call_args.kwargs["chunk_indices"] is chunks


@pytest.mark.parametrize(
    "conv,wu,norm",
    [(bool(a), bool(b), bool(c)) for a in range(2) for b in range(2) for c in range(2)],
)
def test_adapter_keeps_disabled_and_equivalent_combinations(
    monkeypatch, conv, wu, norm
):
    native = Mock(return_value=("native", None, "h"))
    context = dict(
        is_cpu=lambda: False,
        is_npu=lambda: False,
        is_xpu=lambda: False,
        chunk_gated_delta_rule=native,
    )
    run = load_function(RUNTIME / "kernels/gdn_triton.py", "extend", context)
    x = TensorMeta()
    output_norm = (x, x, 1e-6) if norm else None
    state, slots = object(), object()
    result = run(
        SimpleNamespace(supports_track_state_snapshot=False),
        x,
        x,
        x,
        x,
        x,
        ssm_states=state,
        cache_indices=slots,
        query_start_loc=object(),
        chunk_indices=object() if conv or wu or norm else None,
        qk_normalized=conv,
        g_is_cumsum=conv,
        use_fused_kkt_wu=wu,
        output_norm=output_norm,
    )
    assert result[0] == "native" and native.call_count == 1
    args = native.call_args.kwargs
    assert args["initial_state"] is state
    assert args["initial_state_indices"] is slots
    if conv or wu or norm:
        assert args["output_norm"] is output_norm
        assert args["use_qk_l2norm_in_kernel"] == (not conv)
        assert args["g_is_cumsum"] == conv
        assert args["use_fused_kkt_wu"] == wu
    else:
        assert "g_is_cumsum" not in args and "output_norm" not in args


@pytest.mark.parametrize("offsets", [None, "graph_offsets"])
def test_adapter_preserves_graph_offset_contract(offsets):
    native = Mock(return_value=("o", None, "h"))
    context = dict(
        is_cpu=lambda: False,
        is_npu=lambda: False,
        is_xpu=lambda: False,
        chunk_gated_delta_rule=native,
    )
    run = load_function(RUNTIME / "kernels/gdn_triton.py", "extend", context)
    kernel = SimpleNamespace(supports_track_state_snapshot=False)
    x, chunks = TensorMeta(), object()
    args = dict(
        ssm_states=object(),
        cache_indices=object(),
        query_start_loc=object(),
        chunk_indices=chunks,
    )
    if offsets is None:
        with pytest.raises(KeyError, match="chunk_offsets"):
            run(kernel, x, x, x, x, x, **args)
        native.assert_not_called()
    else:
        run(kernel, x, x, x, x, x, chunk_offsets=offsets, **args)
        assert native.call_args.kwargs["chunk_offsets"] == offsets
        assert native.call_args.kwargs["chunk_indices"] is chunks
        assert "g_is_cumsum" not in native.call_args.kwargs


@pytest.mark.parametrize("conv,wu", [(True, False), (False, True)])
@pytest.mark.parametrize("invalid", ["graph", "mapped"])
def test_adapter_forwards_static_offsets_and_rejects_mapped_output(conv, wu, invalid):
    context = dict(is_cpu=lambda: False, is_npu=lambda: False, is_xpu=lambda: False)
    entry = Mock(wraps=load_chunk_entry(context))
    context["chunk_gated_delta_rule"] = entry
    kernel = SimpleNamespace(supports_track_state_snapshot=False)
    x, gate = TensorMeta(), TensorMeta((1, 9, 2))
    apply = Mock(return_value=(x, "h"))
    context["ChunkGatedDeltaRuleFunction"].apply = apply
    run = load_function(RUNTIME / "kernels/gdn_triton.py", "extend", context)
    args = dict(
        ssm_states=TensorMeta((4, 2, 128, 128)),
        cache_indices=TensorMeta((2,), "int32"),
        query_start_loc=TensorMeta((3,), "int32"),
        chunk_indices=object(),
        g_is_cumsum=conv,
        use_fused_kkt_wu=wu,
    )
    if invalid == "graph":
        args["chunk_offsets"] = object()
    else:
        args.update(out=x, output_indices=TensorMeta((9,), "int32"))
    if invalid == "graph":
        assert run(kernel, x, x, x, gate, gate, **args) == (x, None, "h")
        assert entry.call_args.kwargs["chunk_offsets"] is args["chunk_offsets"]
        assert apply.call_args.args[12] is args["chunk_offsets"]
    else:
        with pytest.raises(ValueError, match="without mapped output"):
            run(kernel, x, x, x, gate, gate, **args)
        assert entry.call_args.kwargs["out"] is x
        apply.assert_not_called()
    entry.assert_called_once()


@pytest.mark.parametrize("fusion", [False, True])
def test_public_checks_state_layout_once_before_apply(fusion):
    context = {}
    run = load_chunk_entry(context)
    packed = Mock(return_value=False)
    context["has_packed_slots"] = packed
    x, gate = TensorMeta(), TensorMeta((1, 9, 2))
    state = TensorMeta((4, 2, 128, 128), packed=False)
    apply = Mock(return_value=(x, "h"))
    context["ChunkGatedDeltaRuleFunction"].apply = apply
    args = dict(
        initial_state=state,
        initial_state_indices=TensorMeta((2,), "int32"),
        cu_seqlens=TensorMeta((3,), "int32"),
        chunk_indices=object(),
        use_fused_kkt_wu=fusion,
    )
    if fusion:
        with pytest.raises(ValueError, match="packed state slots"):
            run(x, x, x, gate, gate, **args)
        apply.assert_not_called()
        assert state.contiguous_calls == 0
    else:
        run(x, x, x, gate, gate, **args)
        apply.assert_called_once()
        assert apply.call_args.args[6] is not state
        assert state.contiguous_calls == 1
    packed.assert_called_once_with(state)


@pytest.mark.parametrize("invalid", ["reserved", "shape", "stride", "alias", "mapped"])
def test_public_norm_output_rejects_before_state_update(invalid):
    context = {}
    run = load_chunk_entry(context)
    apply = Mock()
    context["ChunkGatedDeltaRuleFunction"].apply = apply
    x, gate = TensorMeta(), TensorMeta((1, 9, 2))
    buffer = TensorMeta((9, 256), packed=invalid != "stride")
    z = buffer if invalid == "alias" else TensorMeta((9, 2, 128))
    if invalid == "shape":
        buffer = TensorMeta((8, 256))
    args = dict(
        initial_state=TensorMeta((4, 2, 128, 128)),
        initial_state_indices=TensorMeta((2,), "int32"),
        cu_seqlens=TensorMeta((3,), "int32"),
        chunk_indices=object(),
        g_is_cumsum=True,
        output_norm=None if invalid == "reserved" else (z, TensorMeta((128,)), 1e-6),
        norm_out=buffer,
    )
    if invalid == "mapped":
        args["out"] = x
        args["output_indices"] = TensorMeta((9,), "int32")
    with pytest.raises(ValueError):
        run(x, x, x, gate, gate, **args)
    apply.assert_not_called()


@pytest.mark.parametrize("with_offsets", [False, True])
@pytest.mark.parametrize("conv", [False, True])
def test_public_norm_output_is_forwarded_without_mapped_indices(with_offsets, conv):
    result = TensorMeta()
    fwd = Mock(return_value=(None, result, None, None, "h", None))
    l2norm = Mock(side_effect=lambda x: x)
    context = dict(chunk_gated_delta_rule_fwd=fwd, l2norm_fwd=l2norm)
    run = load_chunk_entry(context)
    x, gate, buffer = TensorMeta(), TensorMeta((1, 9, 2)), TensorMeta((9, 256))
    output_norm = (TensorMeta((9, 2, 128)), TensorMeta((128,)), 1e-6)
    offsets = object() if with_offsets else None
    run(
        x,
        x,
        x,
        gate,
        gate,
        initial_state=TensorMeta((4, 2, 128, 128)),
        initial_state_indices=TensorMeta((2,), "int32"),
        cu_seqlens=TensorMeta((3,), "int32"),
        chunk_indices=object(),
        use_qk_l2norm_in_kernel=not conv,
        g_is_cumsum=conv,
        output_norm=output_norm,
        norm_out=buffer,
        chunk_offsets=offsets,
    )
    assert fwd.call_args.kwargs["chunk_offsets"] is offsets
    assert fwd.call_args.kwargs["out"] is buffer
    assert fwd.call_args.kwargs["output_indices"] is None
    assert fwd.call_args.kwargs["output_norm"] is output_norm
    assert fwd.call_args.kwargs["g_is_cumsum"] == conv
    assert l2norm.call_count == (0 if conv else 2)
    context["torch"].set_grad_enabled.assert_not_called()


def test_function_input_guard_preserves_state_pitch_and_norm_storage():
    state, buffer = TensorMeta((4, 2, 128, 128), packed=False), TensorMeta((9, 256))
    z = TensorMeta((9, 2, 128), packed=False)
    output_norm = (z, TensorMeta((128,)), 1e-6)
    fwd = Mock(return_value=(None, TensorMeta(), None, None, "h", None))
    context = dict(chunk_gated_delta_rule_fwd=fwd)
    load_chunk_entry(context)
    device_ctx = Mock(side_effect=lambda index: nullcontext())
    guard = load_function(
        ATTN / "fla/utils.py",
        "input_guard",
        dict(
            torch=SimpleNamespace(Tensor=TensorMeta),
            functools=functools,
            inspect=inspect,
            custom_device_ctx=device_ctx,
        ),
    )
    tree = ast.parse((ATTN / "fla/chunk.py").read_text())
    node = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    decorator = next(
        d
        for d in node.decorator_list
        if isinstance(d, ast.Call) and ast.unparse(d.func) == "input_guard"
    )
    keep_strides = ast.literal_eval(decorator.keywords[0].value)
    forward = guard(keep_strides=keep_strides)(context["forward"])
    q = TensorMeta(packed=False)
    q.device = SimpleNamespace(index=0)
    forward(
        None,
        q,
        TensorMeta(),
        TensorMeta(),
        TensorMeta((1, 9, 2)),
        TensorMeta((1, 9, 2)),
        128**-0.5,
        state,
        TensorMeta((2,), "int32"),
        cu_seqlens=TensorMeta((3,), "int32"),
        chunk_indices=object(),
        g_is_cumsum=True,
        output_norm=output_norm,
        norm_out=buffer,
    )
    assert q.contiguous_calls == 1 and fwd.call_args.kwargs["q"] is not q
    assert fwd.call_args.kwargs["initial_state"] is state
    assert fwd.call_args.kwargs["out"] is buffer
    assert fwd.call_args.kwargs["output_norm"] is output_norm
    assert state.contiguous_calls == buffer.contiguous_calls == z.contiguous_calls == 0
    device_ctx.assert_called_once_with(0)


def test_adapter_preserves_mapped_output_pair_rejection():
    context = dict(is_cpu=lambda: False, is_npu=lambda: False, is_xpu=lambda: False)
    run = load_function(RUNTIME / "kernels/gdn_triton.py", "extend", context)
    x = TensorMeta()
    with pytest.raises(ValueError, match="supplied together"):
        run(
            None,
            x,
            x,
            x,
            x,
            x,
            ssm_states=object(),
            cache_indices=object(),
            query_start_loc=object(),
            out=x,
        )


class ChunkTable:
    def __init__(self, pairs):
        self.pairs = list(pairs)

    def reshape(self, *shape):
        assert shape == (-1, 2)
        return self

    def to(self, *args, **kwargs):
        return self


@pytest.mark.parametrize("lengths", [[0, 1, 0, 65], [31, 32, 33, 63, 64, 65], [0, 0]])
@pytest.mark.parametrize(
    "conv,wu,norm",
    [(bool(a), bool(b), bool(c)) for a in range(2) for b in range(2) for c in range(2)],
)
def test_shared_chunk64_table_and_reset(lengths, conv, wu, norm):
    meta = SimpleNamespace(
        gdn_prefill_chunk_indices="stale",
        has_mamba_track_mask=False,
        num_state_checkpoints=0,
        logical_num_tokens=sum(lengths),
        query_start_loc=SimpleNamespace(numel=lambda: len(lengths) + 1),
    )
    pla = SimpleNamespace(get=lambda: False)
    context = dict(
        torch=SimpleNamespace(
            int32="int32", tensor=lambda pairs, **kw: ChunkTable(pairs)
        ),
        envs=SimpleNamespace(SGLANG_SAIL_PLA_CUDA=pla),
        ForwardMode=SimpleNamespace(EXTEND="extend"),
        is_pin_memory_available=lambda: False,
    )
    run = load_function(
        RUNTIME / "gdn_backend.py", "_init_prefill_fusion_metadata", context
    )
    backend = SimpleNamespace(
        forward_metadata=meta,
        fuse_prefill_conv_gates=conv,
        fuse_prefill_kkt_wu=wu,
        fuse_prefill_chunk_output_norm=norm,
        mis_metadata=None,
        device="cuda:0",
    )
    batch = SimpleNamespace(
        forward_mode="extend", tbo_parent_token_range=None, extend_seq_lens_cpu=lengths
    )
    run(backend, batch)
    expected = [
        (i, j) for i, length in enumerate(lengths) for j in range((length + 63) // 64)
    ]
    if conv or wu or norm:
        assert meta.gdn_prefill_chunk_indices.pairs == expected
    else:
        assert meta.gdn_prefill_chunk_indices is None
    backend.fuse_prefill_conv_gates = False
    backend.fuse_prefill_kkt_wu = False
    backend.fuse_prefill_chunk_output_norm = False
    run(backend, batch)
    assert meta.gdn_prefill_chunk_indices is None


@pytest.mark.parametrize(
    "excluded",
    [
        "pla",
        "capture",
        "graph",
        "MIS",
        "tbo",
        "track",
        "checkpoint",
        "decode",
        "verify",
        "tokens",
        "shape",
        "full",
        "static",
    ],
)
def test_live_admission_rejects_before_kernel_import(monkeypatch, excluded):
    context = dict(
        envs=SimpleNamespace(
            SGLANG_SAIL_PLA_CUDA=SimpleNamespace(get=lambda: excluded == "pla")
        ),
        torch=SimpleNamespace(
            bfloat16="bf16",
            float32="fp32",
            cuda=SimpleNamespace(
                is_current_stream_capturing=lambda: excluded == "capture"
            ),
        ),
        ForwardMode=SimpleNamespace(EXTEND="extend"),
    )
    install_boundary(
        monkeypatch,
        "sglang.srt.model_executor.runner_utils.prefill_graph",
        is_in_prefill_graph_scope=lambda: excluded in ("graph", "full"),
        is_in_full_prefill_graph=lambda: excluded == "full",
    )
    install_boundary(
        monkeypatch,
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context",
        is_in_breakable_cuda_graph=lambda: excluded == "full",
    )
    run = load_function(RUNTIME / "gdn_backend.py", "_prefill_fusion_options", context)
    meta = SimpleNamespace(
        gdn_prefill_chunk_indices=object(),
        logical_num_tokens=8 if excluded == "tokens" else 9,
        has_mamba_track_mask=excluded == "track",
        num_state_checkpoints=int(excluded == "checkpoint"),
    )
    backend = SimpleNamespace(
        fuse_prefill_conv_gates=True,
        fuse_prefill_kkt_wu=True,
        fuse_prefill_chunk_output_norm=True,
        forward_metadata=meta,
        prefill_graph_metadata=object() if excluded == "static" else None,
        mis_metadata=object() if excluded == "MIS" else None,
    )
    batch = SimpleNamespace(
        forward_mode=excluded if excluded in ("decode", "verify") else "extend",
        tbo_parent_token_range=object() if excluded == "tbo" else None,
    )
    layer = SimpleNamespace(
        num_q_heads=1,
        num_k_heads=1,
        num_v_heads=2,
        head_q_dim=64 if excluded == "shape" else 128,
        head_k_dim=128,
        head_v_dim=128,
        q_dim=128,
        k_dim=128,
        v_dim=256,
    )
    assert run(
        backend,
        layer,
        batch,
        TensorMeta((9, 512)),
        TensorMeta((9, 2)),
        TensorMeta((9, 2)),
    ) == (False, False, False)


@pytest.mark.parametrize(
    "conv,wu,norm",
    [(bool(a), bool(b), bool(c)) for a in range(2) for b in range(2) for c in range(2)],
)
@pytest.mark.parametrize("conv_contract", ["valid", "validator", "bias", "activation"])
@pytest.mark.parametrize("execution", ["eager", "bcg", "static", "static_track"])
def test_live_prefill_fusion_independence(
    monkeypatch, conv, wu, norm, conv_contract, execution
):
    valid_conv = conv_contract == "valid"
    validator = Mock(
        side_effect=None if valid_conv else ValueError("unsupported conv shape")
    )
    install_boundary(
        monkeypatch,
        "sglang.kernels.ops.attention.gdn_conv_gates_prefix_unified",
        _validate_inputs=validator,
    )
    install_boundary(
        monkeypatch,
        "sglang.srt.model_executor.runner_utils.prefill_graph",
        is_in_prefill_graph_scope=lambda: execution == "bcg",
        is_in_full_prefill_graph=lambda: False,
    )
    install_boundary(
        monkeypatch,
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context",
        is_in_breakable_cuda_graph=lambda: execution == "bcg",
    )
    context = dict(
        envs=SimpleNamespace(SGLANG_SAIL_PLA_CUDA=SimpleNamespace(get=lambda: False)),
        torch=SimpleNamespace(
            bfloat16="bf16",
            float32="fp32",
            cuda=SimpleNamespace(
                is_current_stream_capturing=lambda: execution.startswith("static")
            ),
        ),
        ForwardMode=SimpleNamespace(EXTEND="extend"),
    )
    run = load_function(RUNTIME / "gdn_backend.py", "_prefill_fusion_options", context)
    meta = SimpleNamespace(
        gdn_prefill_chunk_indices=object(),
        logical_num_tokens=9,
        has_mamba_track_mask=False,
        num_state_checkpoints=0,
        query_start_loc=object(),
        mamba_cache_indices=object(),
    )
    state = TensorMeta((4, 2, 128, 128))
    backend = SimpleNamespace(
        fuse_prefill_conv_gates=conv,
        fuse_prefill_kkt_wu=wu,
        fuse_prefill_chunk_output_norm=norm,
        forward_metadata=meta,
        prefill_graph_metadata=None,
        mis_metadata=None,
        state_layer_cache=lambda _: SimpleNamespace(temporal=state, conv=[object()]),
        _prefill_has_initial_state=lambda _: object(),
    )
    layer = SimpleNamespace(
        layer_id=0,
        num_q_heads=1,
        num_k_heads=1,
        num_v_heads=2,
        head_q_dim=128,
        head_k_dim=128,
        head_v_dim=128,
        q_dim=128,
        k_dim=128,
        v_dim=256,
        bias=object() if conv_contract == "bias" else None,
        activation="relu" if conv_contract == "activation" else "silu",
        conv_weights=object(),
        A_log=object(),
        dt_bias=object(),
    )
    batch = SimpleNamespace(forward_mode="extend", tbo_parent_token_range=None)
    graph = SimpleNamespace(
        num_tokens=9,
        track=execution == "static_track",
        chunk_indices=object(),
        cu_seqlens=object(),
        cache_indices=object(),
        has_initial_state=object(),
    )
    graph_args = {"graph_metadata": graph} if execution.startswith("static") else {}
    result = run(
        backend,
        layer,
        batch,
        TensorMeta((9, 512)),
        TensorMeta((9, 2)),
        TensorMeta((9, 2)),
        **graph_args,
    )
    allowed = execution != "static_track"
    assert result == (
        conv and valid_conv and allowed,
        wu and allowed,
        norm and allowed and not execution.startswith("static"),
    )
    assert state.updates == 0
    validates_conv = conv and allowed and conv_contract in ("valid", "validator")
    assert validator.call_count == int(validates_conv)
    if validates_conv and graph_args:
        assert validator.call_args.kwargs["cu_seqlens"] is graph.cu_seqlens
        assert validator.call_args.kwargs["chunk_indices"] is graph.chunk_indices
        assert validator.call_args.kwargs["cache_indices"] is graph.cache_indices
        assert (
            validator.call_args.kwargs["has_initial_state"] is graph.has_initial_state
        )


@pytest.mark.parametrize(
    "conv,norm", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("eligible", [False, True])
def test_output_norm_admission_is_independent_of_live_conv(
    conv, norm, static, eligible
):
    context = dict(torch=SimpleNamespace(bfloat16="bf16", float32="fp32"))
    run = load_function(
        RUNTIME / "gdn_backend.py", "can_fuse_chunk_output_norm", context
    )
    options = Mock(return_value=(conv, True, norm and eligible))
    graph = object() if static else None
    backend = SimpleNamespace(
        fuse_prefill_chunk_output_norm=norm,
        _prefill_fusion_options=options,
        prefill_graph_metadata=graph,
    )
    layer = SimpleNamespace(num_v_heads=2)
    x, z, weight = TensorMeta((9, 512)), TensorMeta((9, 2, 128)), TensorMeta((128,))
    object_batch = object()
    assert run(backend, layer, object_batch, x, x, x, (z, weight, 1e-6)) == (
        norm and eligible and not static
    )
    if norm and not static:
        options.assert_called_once_with(layer, object_batch, x, x, x)
    else:
        options.assert_not_called()


@pytest.mark.parametrize(
    "conv,wu,norm",
    [(bool(a), bool(b), bool(c)) for a in range(2) for b in range(2) for c in range(2)],
)
@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_actual_extend_routes_and_updates_state_once(
    monkeypatch, conv, wu, norm, staged, failure
):
    """Conv fusion replaces conv/gates; W/U keeps preprocessing and staging keeps slots."""
    x, a, b = TensorMeta((9, 512)), TensorMeta((9, 2)), TensorMeta((9, 2))
    q, k, v = TensorMeta(), TensorMeta(), TensorMeta()
    g, beta = TensorMeta((1, 9, 2), "fp32"), TensorMeta((1, 9, 2))
    conv_pool = TensorMeta((4, 512, 3), packed=not staged)
    state_pool = TensorMeta((4, 2, 128, 128), packed=not staged)
    conv_copy, state_copy = TensorMeta((4, 512, 3)), TensorMeta((4, 2, 128, 128))
    conv_state, state = (conv_copy, state_copy) if staged else (conv_pool, state_pool)
    slots, rows, chunks, cu, history = (object() for _ in range(5))
    selected_slots = rows if staged else slots
    staging = SimpleNamespace(kernel_rows=rows)
    stage = Mock(return_value=(conv_copy, state_copy))
    unstage = Mock()
    output, output_norm = object(), (object(), object(), 1e-6) if norm else None

    def fused_conv(*args, **kwargs):
        assert args[0] is x
        assert kwargs["conv_state"] is conv_state
        assert kwargs["cache_indices"] is selected_slots
        assert kwargs["chunk_indices"] is chunks
        assert kwargs["has_initial_state"] is history
        assert kwargs["prefix_chunk_size"] == 64
        conv_state.updates += 1
        return q, k, v, beta, g

    def native_conv(layer, batch, mixed, pool, cache):
        assert mixed is x and pool is conv_state and cache is selected_slots
        conv_state.updates += 1
        return mixed

    def update(**kwargs):
        assert kwargs["ssm_states"] is state
        assert kwargs["cache_indices"] is selected_slots
        assert kwargs["query_start_loc"] is cu
        assert kwargs["q"] is q and kwargs["k"] is k and kwargs["v"] is v
        assert kwargs["g"] is g and kwargs["beta"] is beta
        state.updates += 1
        if failure:
            raise RuntimeError("failure after state update")
        return output, None, "h"

    fused = Mock(side_effect=fused_conv)
    install_boundary(
        monkeypatch,
        "sglang.kernels.ops.attention.gdn_conv_gates_prefix_unified",
        gdn_conv_gates_prefix_unified=fused,
    )
    split = Mock(return_value=(q, k, v))
    context = dict(
        ForwardMode=ForwardMode,
        torch=SimpleNamespace(Tensor=TensorMeta),
        _is_hip=False,
        is_cpu=lambda: False,
        is_cuda=lambda: True,
        is_hip=lambda: False,
        is_xpu=lambda: False,
        is_npu=lambda: False,
        MAX_FUSED_QKV_SPLIT_DIM=8192,
        fused_qkv_split_gdn_prefill=split,
        stage_pool_states=stage,
        unstage_pool_states=unstage,
    )
    run = load_function(RUNTIME / "gdn_backend.py", "forward_extend", context)
    metadata = SimpleNamespace(
        query_start_loc=cu,
        mamba_cache_indices=slots,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
        gdn_prefill_chunk_indices=chunks,
        has_mamba_track_mask=False,
        state_checkpoint_cu_starts=None,
        num_state_checkpoints=0,
        state_checkpoint_every_n_tokens=None,
    )
    extend = Mock(side_effect=update)
    packed = Mock(return_value=None)
    native = Mock(side_effect=native_conv)
    gates = Mock(return_value=(g, beta))
    backend = SimpleNamespace(
        prefill_graph_metadata=None,
        forward_metadata=metadata,
        mis_metadata=None,
        state_layer_cache=lambda _: SimpleNamespace(
            conv=[conv_pool], temporal=state_pool
        ),
        _prefill_fusion_options=lambda *args: (conv, wu, norm),
        requires_contiguous_prefill_state=True,
        _prefill_kernels_follow_slot_pitch=lambda _: not staged,
        _prefill_state_staging=lambda: staging,
        _prefill_has_initial_state=lambda _: history,
        _use_strided_target_verify_qkv=False,
        _convolve_prefill=native,
        _prefill_gates=gates,
        kernel_dispatcher=SimpleNamespace(
            extend=extend,
            packed_prefill=packed,
            extend_kernel=SimpleNamespace(defers_prefill_gates=False),
        ),
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        tbo_parent_token_range=None,
        extend_seq_lens_cpu=[9],
        extend_prefix_lens=object(),
    )
    layer = SimpleNamespace(
        layer_id=0,
        num_q_heads=1,
        num_k_heads=1,
        num_v_heads=2,
        head_q_dim=128,
        head_k_dim=128,
        head_v_dim=128,
        q_dim=128,
        k_dim=128,
        v_dim=256,
        conv_weights=object(),
        bias=None,
        A_log=object(),
        dt_bias=object(),
    )
    if failure:
        with pytest.raises(RuntimeError, match="failure after state update"):
            run(
                backend,
                layer,
                batch,
                x,
                a,
                b,
                output_norm=output_norm,
                linear_attn_output=output,
            )
    else:
        assert (
            run(
                backend,
                layer,
                batch,
                x,
                a,
                b,
                output_norm=output_norm,
                linear_attn_output=output,
            )
            is output
        )
    assert fused.call_count == int(conv)
    assert native.call_count == gates.call_count == split.call_count == int(not conv)
    assert packed.call_count == int(not (conv or wu or norm))
    if packed.called:
        expected_metadata = None if staged else metadata
        assert packed.call_args.kwargs["pla_prefill_metadata"] is expected_metadata
    assert conv_state.updates == state.updates == extend.call_count == 1
    assert stage.call_count == int(staged)
    assert unstage.call_count == int(staged and not failure)
    if staged and not failure:
        assert unstage.call_args.args == (
            (conv_pool, state_pool),
            (conv_copy, state_copy),
            staging,
        )
    args = extend.call_args.kwargs
    if conv or wu or norm:
        assert args["chunk_indices"] is chunks
        assert args["qk_normalized"] == args["g_is_cumsum"] == conv
        assert args["use_fused_kkt_wu"] == wu
        assert args["output_norm"] is output_norm
        assert args["linear_attn_output"] is output
    else:
        assert "chunk_indices" not in args and "output_norm" not in args


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("physical,real_count", [(3, None), (5, 3), (5, 0)])
@pytest.mark.parametrize("static", [False, True])
def test_actual_helper_preserves_eager_norm_and_static_bucket(
    monkeypatch, fused, failure, physical, real_count, static, norm_config=None
):
    import numpy as np

    class Array:
        def __init__(self, data):
            self.data = np.asarray(data)
            self.shape, self.ndim = self.data.shape, self.data.ndim
            self.device = "cpu"

        def __getitem__(self, index):
            return Array(self.data[index])

        def narrow(self, dim, start, length):
            slices = [slice(None)] * self.ndim
            slices[dim] = slice(start, start + length)
            return self[tuple(slices)]

        def zero_(self):
            self.data.fill(0)

        def reshape(self, *shape):
            return Array(self.data.reshape(*shape))

        def view_as(self, other):
            return self.reshape(*other.shape)

        def data_ptr(self):
            return self.data.ctypes.data

        def copy_(self, other):
            np.copyto(self.data, other.data)

    class Norm:
        weight = np.ones(4)
        eps = 1e-6
        norm_before_gate = True
        activation = "sigmoid"
        group_size = None
        bias = None

        def __init__(self):
            self.calls = 0

        def __call__(self, x, z):
            self.calls += 1
            return Array(x.data + z.data.reshape(x.shape))

    class Backend:
        def __init__(self):
            self.calls = 0
            self.probes = 0

        def can_fuse_chunk_output_norm(self, layer, batch, x, a, b, norm_args):
            self.probes += 1
            assert not static
            z, _, _ = norm_args
            assert x.shape[0] == a.shape[0] == b.shape[0] == z.shape[0] == 3
            assert z.data.strides[0] == 12 * z.data.itemsize
            return fused

        def forward(self, *, mixed_qkv, a, b, linear_attn_output, **kwargs):
            self.calls += 1
            assert mixed_qkv.shape[0] == (physical if static else 3)
            assert ("output_norm" in kwargs) == (
                not static and fused and norm_config is None
            )
            if failure:
                raise RuntimeError("failure after state update")
            raw = np.full(linear_attn_output.shape, 5.0)
            if static:
                real = physical if real_count is None else real_count
                raw[:, real:] = 0
                assert "output_norm" not in kwargs
            if "output_norm" in kwargs:
                z, _, _ = kwargs["output_norm"]
                raw += z.data[None]
            return Array(raw)

    install_boundary(
        monkeypatch,
        "sglang.srt.layers.attention.hybrid_linear_attn_backend",
        HybridLinearAttnBackend=type("Hybrid", (), {}),
    )
    install_boundary(
        monkeypatch,
        "sglang.srt.layers.attention.linear.gdn_backend",
        GDNAttnBackend=Backend,
    )
    backend, norm = Backend(), Norm()
    for field, value in (norm_config or {}).items():
        setattr(norm, field, value)
    context = dict(
        get_attn_backend=lambda: backend,
    )
    run = load_function(
        ROOT / "python/sglang/srt/layers/radix_linear_attention.py",
        "_linear_attention_with_output_impl",
        context,
    )
    assert "static_graph" not in inspect.signature(run).parameters
    original = Array(np.arange(physical))
    batch = SimpleNamespace(
        global_num_token_non_padded_cpu=physical if static else real_count,
        out_cache_loc=original,
    )
    output = Array(np.full((1, physical, 2, 4), np.nan))
    z = Array(np.ones((physical, 3, 4))[:, 1:])
    if failure and (static or real_count != 0):
        with pytest.raises(RuntimeError, match="failure after state update"):
            run(
                Array(np.zeros((physical, 8))),
                Array(np.zeros((physical, 2))),
                Array(np.zeros((physical, 2))),
                output,
                object(),
                batch,
                None if static else (z, norm),
            )
        assert backend.calls == 1
        assert norm.calls == 0
        assert batch.out_cache_loc is original
        return
    run(
        Array(np.zeros((physical, 8))),
        Array(np.zeros((physical, 2))),
        Array(np.zeros((physical, 2))),
        output,
        object(),
        batch,
        None if static else (z, norm),
    )
    real = physical if real_count is None else real_count
    np.testing.assert_array_equal(
        output.data[:, :real], np.full((1, real, 2, 4), 5.0 if static else 6.0)
    )
    np.testing.assert_array_equal(
        output.data[:, real:], np.zeros((1, physical - real, 2, 4))
    )
    assert backend.calls == int(static or real > 0)
    assert norm.calls == int(
        not static and real > 0 and not (fused and norm_config is None)
    )
    assert backend.probes == int(not static and real > 0 and norm_config is None)
    assert batch.out_cache_loc is original


@pytest.mark.parametrize(
    "field,value",
    [
        ("norm_before_gate", False),
        ("activation", "swish"),
        ("group_size", 2),
        ("bias", True),
    ],
)
def test_radix_unsupported_norm_semantics_use_original_module(
    monkeypatch, field, value
):
    """Unsupported norm semantics must use the original module exactly once."""
    test_actual_helper_preserves_eager_norm_and_static_bucket(
        monkeypatch,
        fused=True,
        failure=False,
        physical=5,
        real_count=3,
        static=False,
        norm_config={field: value},
    )


@pytest.mark.parametrize(
    "conv,wu,norm",
    [(bool(a), bool(b), bool(c)) for a in range(2) for b in range(2) for c in range(2)],
)
@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_static_extend_uses_fixed_tables_without_repeating_state_updates(
    monkeypatch, conv, wu, norm, track, failure
):
    """Static Graph uses fixed tables; fusion failure must not rerun state updates."""
    x, a, b = TensorMeta((160, 512)), TensorMeta((160, 2)), TensorMeta((160, 2))
    q, k, v, beta, g = (TensorMeta() for _ in range(5))
    conv_pool, state = TensorMeta((4, 512, 3)), TensorMeta((4, 2, 128, 128))
    meta = SimpleNamespace(
        track=track,
        cu_seqlens=object(),
        cache_indices=object(),
        has_initial_state=object(),
        chunk_indices=object(),
        chunk_offsets=object(),
        conv_block_table=object(),
        track_mode=object(),
        track_conv_start=object(),
        track_dst=object(),
        num_logical_tokens=object(),
        track_h_row=object(),
    )
    active_conv, active_wu = conv and not track, wu and not track

    def fused(*args, **kwargs):
        conv_pool.updates += 1
        assert args[0] is x
        assert kwargs["cu_seqlens"] is meta.cu_seqlens
        assert kwargs["chunk_indices"] is meta.chunk_indices
        assert kwargs["cache_indices"] is meta.cache_indices
        assert kwargs["has_initial_state"] is meta.has_initial_state
        assert kwargs["prefix_chunk_size"] == 64
        return q, k, v, beta, g

    def native(*args, **kwargs):
        conv_pool.updates += 1
        assert kwargs["block_table"] is meta.conv_block_table
        assert kwargs["seq_lens_cpu"] is None
        return args[0]

    def update(**kwargs):
        state.updates += 1
        assert kwargs["ssm_states"] is state
        assert kwargs["chunk_indices"] is meta.chunk_indices
        assert kwargs["chunk_offsets"] is meta.chunk_offsets
        assert kwargs["qk_normalized"] == kwargs["g_is_cumsum"] == active_conv
        assert kwargs["use_fused_kkt_wu"] == active_wu
        assert "output_norm" not in kwargs
        assert "linear_attn_output" not in kwargs
        if failure:
            raise RuntimeError("failure after state update")
        return x, None, "h"

    class Kernel:
        extend = Mock(side_effect=update)

    fused_call, native_call = Mock(side_effect=fused), Mock(side_effect=native)
    install_boundary(
        monkeypatch,
        "sglang.kernels.ops.attention.gdn_conv_gates_prefix_unified",
        gdn_conv_gates_prefix_unified=fused_call,
    )
    split, gates = Mock(return_value=(q, k, v)), Mock(return_value=(g, beta))
    track_conv, track_ssm = Mock(), Mock()
    context = dict(
        TritonGDNKernel=Kernel,
        causal_conv1d_fn_triton=native_call,
        gdn_track_conv_window=track_conv,
        gdn_track_ssm_state=track_ssm,
        use_track_state_snapshot=lambda kernel: False,
    )
    run = load_function(RUNTIME / "gdn_backend.py", "_forward_extend_in_graph", context)
    backend = SimpleNamespace(
        kernel_dispatcher=SimpleNamespace(extend_kernel=Kernel(), extend=Kernel.extend),
        prefill_graph_metadata=meta,
        state_layer_cache=lambda _: SimpleNamespace(conv=[conv_pool], temporal=state),
        _prefill_fusion_options=lambda *args, **kwargs: (
            active_conv,
            active_wu,
            norm,
        ),
        _split_prefill_qkv=split,
        _prefill_gates=gates,
    )
    layer = SimpleNamespace(
        layer_id=0,
        conv_weights=object(),
        bias=None,
        activation="silu",
        A_log=object(),
        dt_bias=object(),
        num_q_heads=1,
        num_k_heads=1,
        num_v_heads=2,
    )
    args = dict(layer=layer, mixed_qkv=x, a=a, b=b)
    if failure:
        with pytest.raises(RuntimeError, match="failure after state update"):
            run(backend, **args)
    else:
        assert run(backend, **args) is x
    assert conv_pool.updates == state.updates == 1
    assert fused_call.call_count == int(active_conv)
    assert (
        native_call.call_count
        == split.call_count
        == gates.call_count
        == int(not active_conv)
    )
    assert track_conv.call_count == int(track)
    assert track_ssm.call_count == int(track and not failure)


@pytest.mark.parametrize(
    "scope,bcg,static,full,capture,expected",
    [
        (False, False, False, False, False, True),
        (False, False, False, False, True, False),
        (True, True, False, False, True, True),
        (True, True, False, False, False, True),
        (True, True, True, False, True, False),
        (True, True, True, False, False, False),
        (True, False, False, True, True, False),
        (True, True, False, True, True, False),
    ],
)
@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("pla", [False, True])
def test_model_norm_ownership_distinguishes_eager_break_from_static_capture(
    scope, bcg, static, full, capture, expected, conv, norm, pla
):
    """Only Eager and BCG callbacks delegate norm; static capture keeps model norm."""
    path = ROOT / "python/sglang/srt/models/qwen3_5.py"
    node = next(
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "owns_output_norm" for t in n.targets
        )
    )
    context = dict(
        envs=SimpleNamespace(
            SGLANG_ENABLE_GDN_PREFILL_CONV_GATES_FUSION=SimpleNamespace(
                get=lambda: conv
            ),
            SGLANG_ENABLE_GDN_PREFILL_CHUNK_OUTPUT_NORM_FUSION=SimpleNamespace(
                get=lambda: norm
            ),
            SGLANG_SAIL_PLA_CUDA=SimpleNamespace(get=lambda: pla),
        ),
        use_strided_prefill_z=True,
        forward_batch=SimpleNamespace(forward_mode="extend"),
        ForwardMode=SimpleNamespace(EXTEND="extend"),
        is_in_prefill_graph_scope=lambda: scope,
        is_in_full_prefill_graph=lambda: full,
        is_in_breakable_cuda_graph=lambda: bcg,
        _linear_extend_in_graph=lambda: static,
        torch=SimpleNamespace(
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: capture)
        ),
        self=SimpleNamespace(),
    )
    assert eval(compile(ast.Expression(node.value), str(path), "eval"), context) == (
        expected and norm and not pla
    )


@pytest.mark.parametrize("norm", [False, True])
def test_static_radix_keeps_original_output_without_creating_an_eager_break(norm):
    output, output_norm, helper = object(), object() if norm else None, Mock()
    context = dict(
        torch=SimpleNamespace(empty=lambda *args, **kwargs: output),
        is_in_prefill_graph_scope=lambda: True,
        is_in_full_prefill_graph=lambda: False,
        is_in_breakable_cuda_graph=lambda: True,
        _linear_extend_in_graph=lambda: True,
        _linear_attention_with_output_impl=helper,
    )
    run = load_function(
        ROOT / "python/sglang/srt/layers/radix_linear_attention.py", "forward", context
    )
    layer = SimpleNamespace(
        num_v_heads=2, head_v_dim=128, _eager_linear_attention=Mock()
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_extend=lambda: True, is_extend_without_speculative=lambda: True
        ),
        global_num_token_non_padded_cpu=160,
    )
    x, a, b = TensorMeta((160, 512)), TensorMeta((160, 2)), TensorMeta((160, 2))
    if norm:
        with pytest.raises(
            ValueError,
            match="Chunk output normalization fusion does not support static",
        ):
            run(layer, batch, x, a, b, output_norm)
        helper.assert_not_called()
    else:
        assert run(layer, batch, x, a, b) is output
        helper.assert_called_once_with(x, a, b, output, layer, batch)
    layer._eager_linear_attention.assert_not_called()


@pytest.mark.parametrize("norm", [False, True])
def test_static_extend_rejects_output_norm_before_state_updates(norm):
    context = dict(
        torch=SimpleNamespace(Tensor=TensorMeta),
        _is_hip=False,
    )
    run = load_function(RUNTIME / "gdn_backend.py", "forward_extend", context)
    static_extend = Mock(return_value="raw_output")
    backend = SimpleNamespace(
        prefill_graph_metadata=object(), _forward_extend_in_graph=static_extend
    )
    x, layer = TensorMeta(), SimpleNamespace(layer_id=0)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: False)
    )
    output_norm = (object(), object(), 1e-6) if norm else None
    if norm:
        with pytest.raises(
            ValueError,
            match="Chunk output normalization fusion does not support static",
        ):
            run(backend, layer, batch, x, x, x, output_norm=output_norm)
        static_extend.assert_not_called()
    else:
        assert run(backend, layer, batch, x, x, x) == "raw_output"
        static_extend.assert_called_once_with(layer=layer, mixed_qkv=x, a=x, b=x)


def test_bcg_capture_retains_norm_and_callback_reads_live_batch():
    """Capture defers the callback; replay forwards norm and reads the live batch."""
    calls, helper = [], Mock()
    recorder = SimpleNamespace(
        end_current_segment=Mock(),
        retain_for_replay=lambda value: value,
        register_eager_call=calls.append,
        begin_next_segment=Mock(),
    )
    capture = [recorder]
    graph_context = dict(
        functools=functools,
        get_breakable_capture_recorder=lambda: capture[0],
        _EagerOnGraphCallable=lambda wrapper, inner: wrapper,
    )
    decorator = load_function(
        ROOT
        / "python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py",
        "eager_on_graph",
        graph_context,
    )
    batch = [object()]
    context = dict(
        get_forward_batch=lambda: batch[0],
        _linear_attention_with_output_impl=helper,
    )
    body = load_function(
        ROOT / "python/sglang/srt/layers/radix_linear_attention.py",
        "_eager_linear_attention",
        context,
    )
    callback = decorator(body)
    layer, x, a, b, output, output_norm = (object() for _ in range(6))
    callback(layer, x, a, b, output, output_norm)
    helper.assert_not_called()
    assert len(calls) == 1
    capture[0] = None
    for _ in range(2):
        batch[0] = object()
        calls[0]()
        assert helper.call_args.args == (x, a, b, output, layer, batch[0], output_norm)
    assert helper.call_count == 2


@pytest.mark.parametrize(
    "tokens,chunks,half",
    [
        (16, 17, True),
        (32, 33, True),
        (33, 34, False),
        (64, 65, False),
        (160, 131, False),
    ],
)
def test_kkt_wu_padded_table_does_not_truncate_live_chunks(tokens, chunks, half):
    """Padding must not reject valid inputs or truncate live chunks beyond 32 rows."""
    k = TensorMeta((1, tokens, 2, 128))
    v = TensorMeta((1, tokens, 4, 128))
    g = TensorMeta((1, tokens, 4), "fp32")
    beta = TensorMeta(g.shape, "fp32")
    cu = TensorMeta((min(tokens, 128) + 1,), "int32")
    indices = TensorMeta((chunks, 2), "int32")
    indices.size = lambda dim: indices.shape[dim]
    k.new_empty = lambda shape: TensorMeta(shape)
    launch = Mock()
    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    context = dict(
        torch=SimpleNamespace(
            bfloat16="bf16",
            float32="fp32",
            int32="int32",
            int64="int64",
            empty_like=lambda tensor: TensorMeta(tensor.shape, tensor.dtype),
            cuda=SimpleNamespace(device=lambda device: nullcontext()),
        ),
        gdn_chunk_kkt_solve_wu_kernel=kernel,
    )
    run = load_function(
        ATTN / "fla/gdn_chunk_kkt_solve_wu.py", "gdn_chunk_kkt_solve_wu", context
    )
    w, u = run(k, v, g, beta, cu_seqlens=cu, chunk_indices=indices)
    assert w.shape == u.shape == v.shape
    kernel.__getitem__.assert_called_once_with((4, chunks))
    launch.assert_called_once()
    assert launch.call_args.kwargs["HALF"] is half


@pytest.mark.parametrize(
    "bos,length,chunk",
    [
        (350000, 160, 0),
        (350000, 160, 1),
        (350000, 80, 1),
        (350000, 97, 1),
        (350000, 65, 1),
        (350000, 64, 1),
        (350000, 64, 2**32),
        (350000, 2**31 + 64, 2**25),
    ],
)
def test_kkt_wu_chunk_rebase_preserves_addresses_and_i32_offsets(bos, length, chunk):
    """Block offsets must be int32 without truncating large chunk base addresses."""
    import numpy as np

    class Scalar(np.ndarray):
        def __new__(cls, value, dtype=np.int64):
            return np.asarray(value, dtype=dtype).view(cls)

        def to(self, dtype):
            return self.astype(dtype)

    path = ATTN / "fla/gdn_chunk_kkt_solve_wu.py"
    kernel = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "gdn_chunk_kkt_solve_wu_kernel"
    )
    first = next(
        i
        for i, node in enumerate(kernel.body)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "start >= T"
    )
    last = next(
        i
        for i, node in enumerate(kernel.body)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "SHORT_TAILS"
    )
    kernel.name = "run"
    kernel.args = (
        ast.parse("def run(start, T, bos, k, v, w, u, g, beta): pass").body[0].args
    )
    kernel.decorator_list = []
    kernel.body = (
        kernel.body[first:last] + ast.parse("return start, T, k, v, w, u, g, beta").body
    )
    initial_start = chunk * 64
    context = dict(
        start=Scalar(initial_start),
        T=Scalar(length),
        bos=Scalar(bos),
        H=48,
        Hg=16,
        D=128,
        head=5,
        tl=SimpleNamespace(
            int32=np.int32,
            minimum=np.minimum,
            full=lambda shape, value, dtype: Scalar(value, dtype),
        ),
        **dict.fromkeys(("k", "v", "w", "u", "g", "beta"), np.int64(0)),
    )
    exec(
        compile(ast.Module(body=[kernel], type_ignores=[]), str(path), "exec"), context
    )
    result = context["run"](
        **{
            name: context[name]
            for name in ("start", "T", "bos", "k", "v", "w", "u", "g", "beta")
        }
    )
    if initial_start >= length:
        assert result is None
        return
    start, remaining, *addresses = result
    assert start.dtype == remaining.dtype == np.int32
    assert int(start) == 0 and int(remaining) == min(length - initial_start, 64)
    base = bos + initial_start
    gate_address = base * 48 + 5
    assert [int(address) for address in addresses] == [
        (base * 16 + 1) * 128,
        *([gate_address * 128] * 3),
        gate_address,
        gate_address,
    ]
    assert all(address.dtype == np.int64 for address in addresses)
    np.testing.assert_array_equal(
        np.arange(64) + start < remaining,
        np.arange(64, dtype=np.int64) + initial_start < length,
    )


def test_kkt_wu_registry_declares_cuda_only(monkeypatch):
    """The KKT/WU entry must not advertise availability on non-CUDA devices."""
    before = set(sys.modules)
    kernels = ATTN.parents[1]
    for name, path in (
        ("sglang.kernels.spec", kernels / "spec.py"),
        ("sglang.kernels.registry", kernels / "registry.py"),
        ("sglang.kernels.selector", kernels / "selector.py"),
        ("sglang.kernels.ops.attention", ATTN / "__init__.py"),
    ):
        install_boundary(monkeypatch, name)
        exec(compile(path.read_text(), str(path), "exec"), sys.modules[name].__dict__)

    metadata = sys.modules["sglang.kernels.spec"]
    registry = sys.modules["sglang.kernels.registry"].registry
    specs = registry.get("attention.gdn_chunk_kkt_solve_wu")
    assert len(specs) == 1
    spec = specs[0]
    assert spec.backend == metadata.KernelBackend.TRITON
    assert spec.target == (
        "sglang.kernels.ops.attention.fla.gdn_chunk_kkt_solve_wu:gdn_chunk_kkt_solve_wu"
    )
    assert {
        device: spec.is_available(metadata.PlatformInfo(device_type=device))
        for device in ("cuda", "cpu", "hip", "npu", "musa", "mlu")
    } == {
        "cuda": True,
        "cpu": False,
        "hip": False,
        "npu": False,
        "musa": False,
        "mlu": False,
    }
    assert spec.capabilities == metadata.CUDA_ONLY
    assert not any(
        name == "torch"
        or name.startswith("torch.")
        or name == "triton"
        or name.startswith("triton.")
        or name == spec.target.split(":")[0]
        for name in set(sys.modules) - before
    )


def test_three_flags_default_off():
    tree = ast.parse((ROOT / "python/sglang/srt/environ.py").read_text())
    names = {
        "SGLANG_ENABLE_GDN_PREFILL_CONV_GATES_FUSION",
        "SGLANG_ENABLE_GDN_PREFILL_KKT_WU_FUSION",
        "SGLANG_ENABLE_GDN_PREFILL_CHUNK_OUTPUT_NORM_FUSION",
    }
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    assert ast.unparse(node.value.func) == "EnvBool"
                    found[target.id] = ast.literal_eval(node.value.args[0])
    assert found == dict.fromkeys(names, False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
