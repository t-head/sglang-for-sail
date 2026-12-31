# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Tensor:
    def __init__(self, shape, stride, dtype="fp8", device="cuda"):
        self.shape = shape
        self._stride = stride
        self.dtype = dtype
        self.device = SimpleNamespace(type=device)

    def stride(self):
        return self._stride

    def detach(self):
        return self


class Module:
    weight = None

    def named_modules(self):
        return (
            [("", self), ("linear", self.linear)]
            if hasattr(self, "linear")
            else [("", self)]
        )

    def named_parameters(self, *, remove_duplicate):
        return [("linear.scale", self.linear.scale)]

    def get_submodule(self, path):
        return getattr(self, path)

    def get_parameter(self, name):
        return getattr(self, name)


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor))
    path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/weight_cache/dsv41_post_load.py"
    )
    spec = importlib.util.spec_from_file_location("dsv41_post_load", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_disabled_cache_has_no_layout(state, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.environ",
        SimpleNamespace(
            envs=SimpleNamespace(
                SGLANG_EXPERIMENT_PPU_DSV41_TARGET_WEIGHT_CACHE=SimpleNamespace(
                    get=lambda: False
                )
            )
        ),
    )
    assert state.cache_layout_id(None, None, None, None, None) == ""


def test_layout_for_multinode_dspark(state, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.environ",
        SimpleNamespace(
            envs=SimpleNamespace(
                SGLANG_EXPERIMENT_PPU_DSV41_TARGET_WEIGHT_CACHE=SimpleNamespace(
                    get=lambda: True
                )
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.platforms",
        SimpleNamespace(current_platform=SimpleNamespace(is_sail=True)),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.arg_groups.engram_config",
        SimpleNamespace(
            EngramLookup=SimpleNamespace(PEER_READ="peer_read"),
            EngramPlacement=SimpleNamespace(GPU="gpu"),
            EngramReplication=SimpleNamespace(NONE="none"),
        ),
    )
    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v41",
            to_dict=lambda: {"model_type": "deepseek_v41"},
        ),
    )
    parallel = SimpleNamespace(
        nnodes=8, tp_size=64, pp_size=1, dp_size=1, attn_cp_size=1, attn_tp_size=1
    )
    moe = SimpleNamespace(
        moe_a2a_backend="megamoe",
        init_expert_location="trivial",
        enable_eplb=False,
        elastic_ep_backend=None,
        ep_num_redundant_experts=64,
        ep_dispatch_algorithm="dynamic",
    )
    execution = SimpleNamespace(
        moe=moe,
        offload=SimpleNamespace(
            engram_config=SimpleNamespace(
                placement="gpu", replication="none", lookup="peer_read"
            )
        ),
    )
    layout = state.cache_layout_id(cfg, "mxfp4", parallel, execution, "DSPARK")
    assert len(layout) == 64
    moe.ep_num_redundant_experts = 0
    assert state.cache_layout_id(cfg, "mxfp4", parallel, execution, "DSPARK") != layout
    with pytest.raises(ValueError, match="SAIL DSpark"):
        state.cache_layout_id(cfg, "mxfp4", parallel, execution, "EAGLE")


@pytest.mark.parametrize(
    "local_ok, remote_ok", [(True, True), (True, False), (False, True)]
)
def test_target_state_attach_is_collective(state, monkeypatch, local_ok, remote_ok):
    group = SimpleNamespace(world_size=2, cpu_group=object())
    result = {"entries": {state.STATE_ENTRY: {}}}

    def gather(target, ok, *, group):
        assert ok is local_ok
        target[:] = [ok, remote_ok]

    def fetch():
        if not local_ok:
            raise OSError("Local owner failed")
        return result

    dist = SimpleNamespace(all_gather_object=gather)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setattr(state.torch, "distributed", dist, raising=False)
    if local_ok and remote_ok:
        assert state.fetch_target_state(fetch, group) is result
    else:
        failed_rank = 1 if local_ok else 0
        with pytest.raises(RuntimeError, match=rf"TP ranks \[{failed_rank}\]"):
            state.fetch_target_state(fetch, group)


def test_engram_restore_uses_tp_order_and_local_mapping(state, monkeypatch):
    group = SimpleNamespace(world_size=2, rank_in_group=1, cpu_group=object())
    shard0 = {"7": {"shard": [0, 12, 4096], "fabric_handle": b"remote"}}
    shard1 = {"7": {"shard": [12, 9, 4096], "fabric_handle": b"local"}}

    def gather(target, local, *, group):
        assert local == shard1
        target[:] = [shard0, local]

    def from_weight_cache(rows, dim, tp_group, **kwargs):
        assert (rows, dim, tp_group) == (9, 128, group)
        assert kwargs["local_rank"] == 1
        assert kwargs["device_id"] == 3
        assert [p.fabric_handle for p in kwargs["publications"]] == [
            b"remote",
            b"local",
        ]
        return "restored"

    dist = SimpleNamespace(all_gather_object=gather)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setattr(state.torch, "distributed", dist, raising=False)
    peer_type = SimpleNamespace(from_weight_cache=from_weight_cache)
    with state.engram_restore_scope(shard1, group, device_id=3):
        assert (
            state.restore_engram_peer(
                peer_type, 7, 9, 128, group, mxfp4=False, row_start=12
            )
            == "restored"
        )


def make_model():
    model = Module()
    model.linear = Module()
    model.linear.scale = Tensor((4,), (1,), "int32")
    return model


def test_round_trip_without_repacking(state):
    owner = make_model()
    owner.linear.scale.format_ue8m0 = True
    owner.linear._ppu_b64 = (Tensor((2, 4), (8, 1)), Tensor((4,), (1,)))
    owner.linear.ape_converted = True
    owner.linear.k_scale_float = None
    owner.linear.v_scale_float = 1.0
    owner.linear.mega_wo_a_recipe = (1, 1, 4096)
    owner.linear._mxfp4_backend = "deep_gemm"

    def project():
        raise AssertionError("Restoring a reference must not invoke the kernel")

    owner.linear.mega_q_b_project = project
    manifest, payloads = state.export_post_load_state(owner, packet_project=project)
    client = make_model()
    state.restore_post_load_state(client, manifest, payloads, packet_project=project)
    assert client.linear._ppu_b64 == owner.linear._ppu_b64
    assert client.linear.scale.format_ue8m0 is True
    assert client.linear.ape_converted is True
    assert client.linear.k_scale_float is None and client.linear.v_scale_float == 1.0
    assert client.linear.mega_wo_a_recipe == (1, 1, 4096)
    assert client.linear._mxfp4_backend == "deep_gemm"
    assert client.linear.mega_q_b_project is project


@pytest.mark.parametrize("problem", ["stride", "meta", "kernel", "version", "extra"])
def test_bad_state_leaves_client_unmodified(state, problem):
    owner = make_model()
    owner.linear._ppu_b64 = (Tensor((2, 4), (8, 1)),)
    project = len
    owner.linear.mega_q_b_project = project
    manifest, payloads = state.export_post_load_state(owner, packet_project=project)
    if problem == "stride":
        payloads["0"] = Tensor((2, 4), (4, 1))
    elif problem == "meta":
        payloads["0"] = Tensor((2, 4), (8, 1), device="meta")
    elif problem == "kernel":
        project = None
    elif problem == "version":
        manifest["version"] += 1
    else:
        payloads["extra"] = Tensor((1,), (1,))
    client = make_model()
    with pytest.raises(ValueError):
        state.restore_post_load_state(
            client, manifest, payloads, packet_project=project
        )
    assert not hasattr(client.linear, "_ppu_b64")
    assert not hasattr(client.linear, "mega_q_b_project")


def test_routed_bias_and_hc_rebind(state):
    def make_layer():
        old = object()
        topk = SimpleNamespace(
            correction_bias=old,
            _correction_bias_cache_key="old",
            _correction_bias_dtype_cache=old,
        )
        layer = SimpleNamespace(
            mlp=SimpleNamespace(
                topk=SimpleNamespace(topk_config=topk),
                gate=SimpleNamespace(e_score_correction_bias=object()),
            )
        )
        layer.refresh_mhc_norm_weight_cache = lambda: setattr(layer, "hc_bound", True)
        layer.bind_next = lambda nxt: setattr(layer, "next_layer", nxt)
        return layer

    layers = [make_layer(), make_layer()]
    packed = [object() for _ in range(4)]
    layers[0].mlp.experts = SimpleNamespace(
        _mega_moe_weights_built=True,
        **{
            name: SimpleNamespace(data=value)
            for name, value in zip(
                ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
                packed,
            )
        },
    )
    layers[0].self_attn = SimpleNamespace(
        freqs_cis=object(),
        compressor=SimpleNamespace(freqs_cis=object()),
        indexer=SimpleNamespace(
            freqs_cis=object(), compressor=SimpleNamespace(freqs_cis=object())
        ),
    )
    state.reconnect_local_references(
        SimpleNamespace(model=SimpleNamespace(layers=layers))
    )
    for layer in layers:
        topk = layer.mlp.topk.topk_config
        assert topk.correction_bias is layer.mlp.gate.e_score_correction_bias
        assert (
            topk._correction_bias_cache_key is topk._correction_bias_dtype_cache is None
        )
        assert layer.hc_bound
    assert layers[0].next_layer is layers[1]
    assert layers[1].next_layer is None
    assert layers[0].mlp.experts.mega_l1_weights == tuple(packed[:2])
    assert layers[0].mlp.experts.mega_l2_weights == tuple(packed[2:])
    attn = layers[0].self_attn
    assert (
        attn.compressor.freqs_cis
        is attn.indexer.freqs_cis
        is attn.indexer.compressor.freqs_cis
        is attn.freqs_cis
    )


@pytest.mark.parametrize(
    "error", [None, "ready", "rows", "bad_base", "overlap", "too_small"]
)
def test_engram_uses_client_mappings(state, error):
    calls = []
    peer = SimpleNamespace(
        ready=error == "ready",
        rows=10,
        size=4096,
        base=0x4000,
        row_bytes=128,
        _set_shards=lambda rows, bases: calls.append((rows, bases)),
    )
    shards = [
        state.PeerShard(0, 10, 4096),
        state.PeerShard(
            11 if error == "rows" else 10, 15, 512 if error == "too_small" else 4096
        ),
    ]
    bases = [
        0x8000 if error == "bad_base" else peer.base,
        0x4800 if error == "overlap" else 0x2000,
    ]
    if error:
        with pytest.raises(ValueError):
            state.bind_peer_shard_views(
                peer, shards, bases, local_rank=0, scale_bytes_per_row=4
            )
        assert not calls
    else:
        state.bind_peer_shard_views(
            peer, shards, bases, local_rank=0, scale_bytes_per_row=4
        )
        assert calls == [([(0, 10), (10, 15)], [0x4000, 0x2000])]


@pytest.mark.parametrize("fail_at", [None, "import", "map", "alignment"])
def test_engram_fabric_mappings_cleanup(state, monkeypatch, fail_at):
    calls = []

    class Reservation:
        def __init__(self, size, prop, device_id, *, alignment):
            self.handle = prop
            assert device_id == 3 and alignment == 4096
            self.base = 0x1000 * (prop + 1)
            calls.append(("reserve", prop))

        def map_existing(self, offset, size, handle):
            if fail_at == "map" and handle == 2:
                raise RuntimeError("mapping failed")
            assert offset == 0 and size == 4096
            calls.append(("map", handle))

        def close(self):
            calls.append(("close", self.handle))

    def import_handle(payload, fd, *, use_fabric, peer_rank):
        assert fd is None and use_fabric
        if fail_at == "import" and peer_rank == 1:
            raise RuntimeError("import failed")
        handle = int(payload)
        calls.append(("import", handle))
        return handle

    driver = SimpleNamespace(
        cuMemGetAllocationPropertiesFromHandle=lambda handle: handle,
        cuMemRelease=lambda handle: calls.append(("release", handle)),
        CUmemAllocationHandleType=SimpleNamespace(CU_MEM_HANDLE_TYPE_FABRIC=1),
        cuMemExportToShareableHandle=lambda handle, kind, flags: SimpleNamespace(
            data=str(handle).encode()
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.utils.cuda_vmm_utils",
        SimpleNamespace(
            VmmReservation=Reservation,
            check_drv=lambda result, _: result,
            _get_cuda_driver=lambda: driver,
            get_allocation_granularity=lambda _: 4096,
            import_peer_handle=import_handle,
        ),
    )
    pubs = [
        state.publish_peer_shard(
            SimpleNamespace(handle=1, rows=10, size=4096), row_start=0
        ),
        state.publish_peer_shard(
            SimpleNamespace(
                handle=2, rows=10, size=1 if fail_at == "alignment" else 4096
            ),
            row_start=10,
        ),
    ]
    assert pubs[0].fabric_handle == b"1"
    if fail_at:
        with pytest.raises((RuntimeError, ValueError)):
            state.map_published_shards(pubs, device_id=3)
        assert ("release", 1) in calls and ("close", 1) in calls
        assert (("release", 2) in calls) == (fail_at != "import")
        assert (("close", 2) in calls) == (fail_at == "map")
    else:
        mappings = state.map_published_shards(pubs, device_id=3)
        assert [m.base for m in mappings] == [0x2000, 0x3000]
        assert ("release", 1) in calls and ("release", 2) in calls
        assert not any(op == "close" for op, _ in calls)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
