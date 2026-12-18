"""QSA PD peers must agree on whether indexer state is populated."""

import asyncio
import dataclasses
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    PrefillServerInfo,
    QSAAttentionModeMismatch,
    qsa_attention_mode_mismatch,
)
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.runtime_context import attention_backends, get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Peer(SimpleNamespace):
    supported_versions = {0: (0, 0)}
    request_status = None
    _check_qsa_attention_mode = CommonKVManager._check_qsa_attention_mode
    try_ensure_parallel_info = CommonKVManager.try_ensure_parallel_info
    record_failure = CommonKVManager.record_failure


class _Queue(SimpleNamespace):
    _ensure_prefill_info = DecodePreallocQueue._ensure_prefill_info


def _info(mode):
    return PrefillServerInfo(
        attn_tp_size=1,
        attn_cp_size=1,
        dp_size=1,
        pp_size=1,
        page_size=64,
        kv_cache_dtype="bf16",
        follow_bootstrap_room=True,
        qsa_attention_mode=mode,
    )


@pytest.mark.parametrize(
    "local,remote",
    [
        (None, None),
        ("sparse", None),
        ("sparse", "sparse"),
        ("dense", "dense"),
    ],
)
def test_matching_modes_and_legacy_sparse_are_compatible(local, remote):
    manager = _Peer()
    manager.qsa_attention_mode = local
    manager._check_qsa_attention_mode(_info(remote))


@pytest.mark.parametrize(
    "local,remote",
    [
        ("dense", "sparse"),
        ("sparse", "dense"),
        ("dense", None),
        (None, "dense"),
    ],
)
def test_mismatched_modes_fail_before_rank_mapping(local, remote):
    manager = _Peer()
    manager.qsa_attention_mode = local
    manager.prefill_info_table = {}
    manager._resolve_rank_mapping = Mock(side_effect=AssertionError("must not map"))
    response = Mock(status_code=200)
    response.json.return_value = dataclasses.asdict(_info(remote))
    with patch(
        "sglang.srt.disaggregation.common.conn.requests.get", return_value=response
    ):
        with pytest.raises(
            QSAAttentionModeMismatch, match="QSA attention mode mismatch"
        ):
            manager.try_ensure_parallel_info("prefill:8998")
    assert not manager.prefill_info_table
    manager._resolve_rank_mapping.assert_not_called()


@pytest.mark.parametrize(
    "states,enabled,pair,expected",
    [
        ([], True, ("fa3", "fa3"), None),
        ([StateType.QSA_COMPRESSED], False, ("fa3", "fa3"), "sparse"),
        ([StateType.QSA_COMPRESSED], True, ("fa3", "fa3"), "dense"),
        ([StateType.QSA_COMPRESSED], True, ("fa3", "qsa"), "sparse"),
    ],
)
def test_mode_is_scoped_to_qsa_and_resolved_backend_pair(
    states, enabled, pair, expected
):
    args = SimpleNamespace(state_types=states)
    with (
        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(enabled),
        patch("sglang.srt.utils.device.is_sail", return_value=True),
        get_context().override_server_args(
            prefill_attention_backend=pair[0], decode_attention_backend=pair[1]
        ),
    ):
        assert CommonKVManager._get_qsa_attention_mode(args) == expected


def test_default_selected_fa3_advertises_dense_from_published_config():
    with (
        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(True),
        patch("sglang.srt.utils.device.is_sail", return_value=True),
        get_context().override_server_args(attention_backend="fa3") as raw,
    ):
        assert raw.attention_backend is None
        assert attention_backends() == ("fa3", "fa3")
        assert (
            CommonKVManager._get_qsa_attention_mode(
                SimpleNamespace(state_types=[StateType.QSA_COMPRESSED])
            )
            == "dense"
        )


def test_sparse_mode_does_not_require_published_config():
    with (
        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(False),
        patch(
            "sglang.srt.disaggregation.common.conn.attention_backends",
            side_effect=AssertionError("must not read config"),
        ),
    ):
        assert (
            CommonKVManager._get_qsa_attention_mode(
                SimpleNamespace(state_types=[StateType.QSA_COMPRESSED])
            )
            == "sparse"
        )


def test_preallocation_rejects_only_incompatible_requests_and_keeps_progressing():
    manager = _Peer()
    manager.qsa_attention_mode = "dense"
    manager.prefill_info_table = {}
    manager.failure_records = {}
    manager.failure_lock = threading.Lock()
    response = Mock(status_code=200)
    response.json.return_value = dataclasses.asdict(_info("sparse"))
    queue = _Queue()
    queue._ensure_retry_interval = 0
    queue._ensure_last_attempt_time = {}
    queue._max_ensure_retries = 3
    queue.kv_manager = Mock()
    queue.kv_manager.record_failure = manager.record_failure
    queue.kv_manager.try_ensure_parallel_info.side_effect = lambda addr: (
        manager.try_ensure_parallel_info(addr) if addr == "bad" else True
    )
    requests = []
    for room in range(3):
        req = SimpleNamespace(bootstrap_room=room, return_logprob=False)
        req.finish_outside_step = Mock()
        requests.append(
            SimpleNamespace(req=req, kv_receiver=Mock(), awaiting_prefill_dp_rank=True)
        )
    with patch(
        "sglang.srt.disaggregation.common.conn.requests.get", return_value=response
    ):
        assert queue._ensure_prefill_info(
            {"bad": requests[:2], "good": requests[2:]}
        ) == {"good": requests[2:]}
    for request in requests[:2]:
        request.kv_receiver.abort.assert_called_once()
        assert not request.awaiting_prefill_dp_rank
        reason = request.req.finish_outside_step.call_args.args[0]
        assert "QSA attention mode mismatch" in reason.message
        assert reason.status_code == 500
        assert (
            "QSA attention mode mismatch"
            in manager.failure_records[request.req.bootstrap_room]
        )
    requests[2].kv_receiver.abort.assert_not_called()
    requests[2].req.finish_outside_step.assert_not_called()
    assert not queue._ensure_last_attempt_time
    assert not manager.prefill_info_table


def test_preallocation_does_not_hide_unrelated_errors():
    queue = _Queue()
    queue._ensure_retry_interval = 0
    queue._ensure_last_attempt_time = {}
    queue.kv_manager = Mock()
    queue.kv_manager.try_ensure_parallel_info.side_effect = RuntimeError("unrelated")
    with pytest.raises(RuntimeError, match="unrelated"):
        queue._ensure_prefill_info({"prefill": [Mock()]})


def _wire_manager(backend, mode):
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager

    transport = MooncakeKVManager if backend == "mooncake" else NixlKVManager

    class Registration(SimpleNamespace):
        _registration = transport._registration
        build_receiver_registration_message = (
            transport.build_receiver_registration_message
        )
        _publish_peer_registration = MooncakeKVManager._publish_peer_registration
        _add_remote_peer = NixlKVManager._add_remote_peer

    manager = Registration()
    manager._has_staging_allocator = Mock(return_value=False)
    manager._unified_wire_layout = Mock(return_value=None)
    manager._validate_unified_peer = Mock()
    manager._peers = {}
    manager._import_peer = Mock()
    manager.decode_enable_radix_cache = True
    manager.qsa_attention_mode = mode
    manager.local_ip, manager.rank_port = "127.0.0.1", 5000
    manager.attn_tp_size = 2
    manager.dcp_size, manager.dcp_rank = 1, 0
    manager.enable_staging = manager.exchange_aux_item_lens = False
    manager.kv_args = SimpleNamespace(
        kv_data_ptrs=[0x1000],
        kv_data_lens=[256],
        kv_item_lens=[16],
        kv_data_mem_kinds=["VRAM"],
        kv_layer_ids=[7],
        aux_data_ptrs=[],
        state_data_ptrs=[],
        state_data_lens=[],
        state_item_lens=[],
        state_dim_per_tensor=[],
        state_layer_ids=[],
        engine_rank=0,
        gpu_id=0,
        draft_rows_dcp_collapsed=False,
        num_draft_entries=None,
    )
    manager.get_session_id = Mock(return_value="decode")
    manager.transport = SimpleNamespace(
        agent_name="decode", agent_metadata=b"agent-desc"
    )
    return manager


def _parse_registration(manager, backend):
    from sglang.srt.disaggregation.mooncake.wire import legacy as mooncake_wire
    from sglang.srt.disaggregation.nixl.wire import legacy as nixl_wire

    frames = manager.build_receiver_registration_message()
    return (
        mooncake_wire.parse_register(frames)
        if backend == "mooncake"
        else nixl_wire.parse_register(frames[1:])
    )


@pytest.mark.parametrize("backend", ["mooncake", "nixl"])
@pytest.mark.parametrize("mode", [None, "sparse", "dense"])
@pytest.mark.parametrize("step5_layout", [b"", b"step5-layout"])
def test_registration_roundtrip_preserves_mode_and_optional_step5(
    backend, mode, step5_layout
):
    manager = _wire_manager(backend, mode)
    with patch(
        f"sglang.srt.disaggregation.{backend}.conn.encode_step5_pd_layout",
        return_value=step5_layout,
    ):
        info = _parse_registration(manager, backend)
    assert info.qsa_attention_mode == mode
    assert info.step5_layout == step5_layout


@pytest.mark.parametrize("backend", ["mooncake", "nixl"])
@pytest.mark.parametrize("prefill", ["sparse", "dense"])
@pytest.mark.parametrize("decode", [None, "sparse", "dense", "invalid"])
def test_prefill_registration_rejects_incompatible_and_legacy_peers(
    backend, prefill, decode
):
    manager = _wire_manager(backend, decode)
    peer = _parse_registration(manager, backend)
    manager.qsa_attention_mode = prefill
    manager.disaggregation_mode = DisaggregationMode.PREFILL
    manager.decode_kv_args_table = {}
    expected = qsa_attention_mode_mismatch(prefill, decode)
    if backend == "mooncake":
        manager._kv_layout_mismatch = Mock(return_value=None)
        manager._validate_peer_state_layout = Mock(return_value=(True, None))
        manager.check_peer_aux_buffer_count = Mock()
        manager.session_lock = threading.Lock()
        manager._unblacklist_session = Mock()
        manager.state_layout_rejections = {}
        manager.state_strides_validated = set()
        assert manager._publish_peer_registration("decode", peer) == expected
        assert manager.state_layout_rejections.get("decode") == expected
        assert ("decode" in manager.state_strides_validated) == (expected is None)
    else:
        manager._state_layout_rejections = {}
        manager.requires_dcp_relayout = Mock(return_value=False)
        manager._prepare_payload_xfer = Mock()
        manager._prepare_state_xfer = Mock()
        manager.check_peer_aux_buffer_count = Mock()
        manager._add_remote_peer(peer)
        assert manager._state_layout_rejections.get("decode") == expected
        if expected is not None:
            manager._import_peer.assert_not_called()
            manager._prepare_payload_xfer.assert_not_called()
            manager._prepare_state_xfer.assert_not_called()
        else:
            manager._import_peer.assert_called_once_with(peer)
            manager._prepare_payload_xfer.assert_called_once_with(peer)
    assert manager.decode_kv_args_table["decode"] is peer


def _server():
    with patch.object(CommonKVBootstrapServer, "run"):
        return CommonKVBootstrapServer("127.0.0.1", 0)


def _register(server, mode, **extra):
    row = dict(
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_dp_size=1,
        attn_dp_rank=0,
        pp_size=1,
        pp_rank=0,
        system_dp_size=1,
        system_dp_rank=0,
        rank_ip="127.0.0.1",
        rank_port=17000,
        page_size=64,
        kv_cache_dtype="bf16",
        qsa_attention_mode=mode,
    )
    row.update(extra)
    return asyncio.run(
        server._handle_route_put(SimpleNamespace(json=AsyncMock(return_value=row)))
    )


@pytest.mark.parametrize("mode", [None, "sparse", "dense"])
def test_bootstrap_preserves_attention_mode(mode):
    server = _server()
    assert _register(server, mode).status == 200
    query = dict.fromkeys(
        ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank"), "-1"
    )
    response = asyncio.run(server._handle_route_get(SimpleNamespace(query=query)))
    assert response.status == 200
    payload = json.loads(response.text)
    assert payload.get("qsa_attention_mode") == mode
    assert ("qsa_attention_mode" in payload) == (mode is not None)


def test_bootstrap_rejects_mixed_rank_modes_without_losing_first_registration():
    server = _server()
    assert _register(server, "dense", pp_size=2).status == 200
    assert _register(server, "sparse", pp_size=2, pp_rank=1).status == 400
    assert server.qsa_attention_mode == "dense"
    assert server._registered_count == 1
    assert _register(server, "dense", pp_size=2, pp_rank=1).status == 200
    assert server._is_ready()


def test_bootstrap_rejects_unknown_mode():
    server = _server()
    assert _register(server, "unsupported").status == 400
    assert server._registered_count == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
