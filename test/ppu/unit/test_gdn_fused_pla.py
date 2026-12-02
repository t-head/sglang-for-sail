# SPDX-License-Identifier: Apache-2.0
"""Host-only PLA integration contracts, prepared for review; not run in this task.

Extract the adapter and Decode method to avoid importing the full device stack.
No fake numerical reference is used: state mutations below count dispatches only.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
LINEAR = ROOT / "python/sglang/srt/layers/attention/linear"


def source_classes(path, names, context):
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(path), "exec"), context)
    return context


def adapter_context(master=True, enabled=True):
    context = dict(__name__=__name__, dataclass=dataclass, Optional=Optional, torch=torch,
                   is_sail=lambda: True, rank0_log=Mock(),
                   envs=SimpleNamespace(SGLANG_SAIL_PLA_CUDA=SimpleNamespace(get=lambda: master),
                                        SGLANG_SAIL_GDN_FUSED_CUDA=SimpleNamespace(get=lambda: enabled)))
    return source_classes(LINEAR / "kernels/gdn_pla.py",
                          {"PLAGdnFusedKernel", "GdnFusedBuffers"}, context)


def api_mock():
    return SimpleNamespace(GDN_FUSED_API_VERSION=1,
                           gdn_fused_is_available=Mock(return_value=True),
                           gdn_fused_forward_out=Mock(return_value=0),
                           GdnMode=SimpleNamespace(Decode=0, Verify=1),
                           GdnProjectionLayout=SimpleNamespace(PackedQkv=0),
                           GdnTokenLayout=SimpleNamespace(FixedPhysicalRows=0),
                           GdnFusedLaunchResult=SimpleNamespace(Unsupported=0, Launched=1))


def construct(context, api):
    pla = ModuleType("pla")
    pla.__path__ = []
    decode = ModuleType("pla.decode")
    decode.gdn = api
    with patch.dict(sys.modules, {"pla": pla, "pla.decode": decode}):
        return context["PLAGdnFusedKernel"]()


@pytest.mark.parametrize("master,enabled", [(False, False), (False, True), (True, False)])
def test_both_switches_required_without_symbol_probe(master, enabled):
    context, api = adapter_context(master, enabled), api_mock()
    assert not construct(context, api).available
    api.gdn_fused_is_available.assert_not_called()


def test_old_wheel_declines_and_probe_runs_only_once():
    context = adapter_context()
    assert not construct(context, object()).available
    api = api_mock()
    adapter = construct(context, api)
    assert adapter.available
    assert adapter.available
    api.gdn_fused_is_available.assert_called_once_with()


def host_request(verify=False):
    mode = SimpleNamespace(is_decode=lambda: not verify, is_target_verify=lambda: verify)
    steps = 3 if verify else 1
    batch = SimpleNamespace(logical_forward_mode=mode, batch_size=2,
                            input_ids=torch.empty(2*steps),
                            spec_info=SimpleNamespace(draft_token_num=steps, ragged_verify_layout=None))
    metadata = SimpleNamespace(has_mamba_track_mask=False, query_start_loc=torch.empty(3))
    return batch, metadata, SimpleNamespace(), 1


@pytest.mark.parametrize("owner,name,value", [
    ("batch", "multi_item_delimiter_indices", object()),
    ("batch", "tbo_parent_token_range", (0, 3)),
    ("batch", "mamba_track_mask", torch.zeros(2, dtype=torch.bool)),
    ("metadata", "has_mamba_track_mask", True),
    ("metadata", "retrieve_parent_token", torch.empty(1)),
    ("metadata", "retrieve_next_token", torch.empty(1)),
    ("pool", "enable_linear_replayssm", True),
    ("pool", "enable_linear_replayssm_spec", True),
])
def test_host_only_mode_exclusions(owner, name, value):
    cls = adapter_context()["PLAGdnFusedKernel"]
    batch, metadata, pool, topk = host_request(verify=True)
    setattr(dict(batch=batch, metadata=metadata, pool=pool)[owner], name, value)
    assert cls.host_steps(batch, metadata, pool, topk) is None


def test_ragged_and_tree_never_declare_fixed_rows():
    cls = adapter_context()["PLAGdnFusedKernel"]
    args = host_request(verify=True)
    assert cls.host_steps(*args) == 3
    assert cls.host_steps(*args[:3], 2) is None
    args[0].spec_info.ragged_verify_layout = object()
    assert cls.host_steps(*args) is None


def backend_method(context, name="forward_decode"):
    tree = ast.parse((LINEAR / "gdn_backend.py").read_text())
    backend = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GDNAttnBackend")
    method = next(n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), "gdn_backend.py", "exec"), context)
    return context[name]


@pytest.mark.parametrize("enabled,accepted", [(False, False), (True, False), (True, True)])
def test_decode_fallback_updates_convolution_exactly_once(enabled, accepted):
    conv, state, raw = torch.zeros(1), torch.zeros(1), torch.zeros(2, 512)
    output = torch.zeros(1, 2, 2, 128)
    def legacy_conv(*args, **kwargs):
        conv.add_(1)
        return raw
    def fused_call(**kwargs):
        if accepted:
            conv.add_(1)
            return output
        return None
    context = dict(torch=torch, _is_hip=False, causal_conv1d_update=Mock(side_effect=legacy_conv))
    run = backend_method(context)
    cache = SimpleNamespace(conv=[conv], temporal=state, replayssm_d=None, replayssm_k=None, replayssm_g=None)
    dispatch = SimpleNamespace(pla_fused=SimpleNamespace(forward=Mock(side_effect=fused_call)),
                               supports_packed_decode=True, packed_decode=Mock(return_value=output))
    metadata = SimpleNamespace(query_start_loc=torch.arange(3), mamba_cache_indices=torch.arange(2),
                                replayssm_write_pos=None, replayssm_force_flush=None,
                                gdn_fused_buffers=object() if enabled else None)
    backend = SimpleNamespace(req_to_token_pool=SimpleNamespace(mamba2_layer_cache=lambda _: cache),
                              forward_metadata=metadata, kernel_dispatcher=dispatch,
                              _track_mamba_state_decode=Mock())
    layer = SimpleNamespace(layer_id=0, conv_weights=torch.zeros(512, 4), bias=None, activation="silu",
                            A_log=torch.zeros(2), dt_bias=torch.zeros(2), head_k_dim=128,
                            num_v_heads=2, head_v_dim=128)
    assert run(backend, layer, SimpleNamespace(batch_size=2), raw, torch.zeros(2), torch.zeros(2)) is output
    assert conv.item() == 1
    assert context["causal_conv1d_update"].call_count == (0 if accepted else 1)
    assert dispatch.packed_decode.call_count == (0 if accepted else 1)
    assert dispatch.pla_fused.forward.call_count == int(enabled)


def test_adapter_does_not_swallow_runtime_error():
    context, api = adapter_context(), api_mock()
    adapter = construct(context, api)
    api.gdn_fused_forward_out.side_effect = RuntimeError("device launch failed")
    buffers = context["GdnFusedBuffers"](2, 1, 1, 2, torch.zeros(128), torch.arange(3),
                                        {0: torch.zeros(1, 2, 2, 128)})
    layer = SimpleNamespace(layer_id=0, num_q_heads=1, num_k_heads=1, num_v_heads=2,
                            head_q_dim=128, head_k_dim=128, head_v_dim=128,
                            A_log=None, dt_bias=None, conv_weights=None, bias=None, activation="silu")
    with pytest.raises(RuntimeError, match="device launch failed"):
        adapter.forward(buffers=buffers, layer=layer, mixed_qkv=torch.zeros(2, 512),
                        a=None, b=None, conv_state=None, ssm_state=None, slots=None)


def test_capture_has_private_buffers_and_padding_slots_without_replay_allocation():
    context = dict(torch=torch)
    prepare = backend_method(context, "_prepare_pla_fused_buffers")
    zero = backend_method(context, "init_forward_metadata_in_graph")
    fused = SimpleNamespace(available=True, host_steps=Mock(return_value=1),
                            pool_geometry=Mock(return_value=(1, 2, "cuda")),
                            allocate_readers=Mock(side_effect=lambda *a: torch.empty(256)))
    fused.prepare_buffers = Mock(side_effect=lambda p, b, t, r: SimpleNamespace(readers=r))
    slots = torch.zeros(2, dtype=torch.int32)
    backend = SimpleNamespace(forward_metadata=SimpleNamespace(mamba_cache_indices=slots),
                              kernel_dispatcher=SimpleNamespace(pla_fused=fused), topk=1,
                              device="cpu",
                              req_to_token_pool=SimpleNamespace(mamba_pool=object()),
                              _gdn_fused_graph_max_bs=4, _gdn_fused_graph_buffers=[],
                              _gdn_fused_graph_reader_seed=torch.empty(256))
    batch = SimpleNamespace(batch_size=2)
    with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
        prepare(backend, batch, graph=True, in_capture=True)
        first = backend.forward_metadata.gdn_fused_buffers
        assert slots.tolist() == [0, 0]
        assert first.capture_warmup_slots.tolist() == [-1, -1]
        assert first.capture_warmup_slots.data_ptr() != slots.data_ptr()
        prepare(backend, batch, graph=True, in_capture=True)
        second = backend.forward_metadata.gdn_fused_buffers
    assert first.readers.data_ptr() != second.readers.data_ptr()
    assert backend._gdn_fused_graph_buffers == [first, second]
    # Only the ordered zero is recorded in graph; run twice to represent replay.
    for _ in range(2):
        second.readers.fill_(7)
        with patch.object(torch, "empty", side_effect=AssertionError("capture allocation")):
            zero(backend, batch)
        assert torch.count_nonzero(second.readers).item() == 0
    slots.copy_(torch.tensor([1, 2], dtype=torch.int32))
    with patch.object(fused, "prepare_buffers", side_effect=AssertionError("replay allocation")):
        prepare(backend, batch, graph=True, in_capture=False)
    assert slots.tolist() == [1, 2]
