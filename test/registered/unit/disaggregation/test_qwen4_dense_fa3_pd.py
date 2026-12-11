"""QSA PD peers must agree on whether indexer state is populated."""

import asyncio
import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    PrefillServerInfo,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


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
    manager = CommonKVManager.__new__(CommonKVManager)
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
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.qsa_attention_mode = local
    manager.prefill_info_table = {}
    manager._resolve_rank_mapping = Mock(side_effect=AssertionError("must not map"))
    response = Mock(status_code=200)
    response.json.return_value = dataclasses.asdict(_info(remote))
    with patch(
        "sglang.srt.disaggregation.common.conn.requests.get", return_value=response
    ):
        with pytest.raises(RuntimeError, match="QSA attention mode mismatch"):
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
    server_args = SimpleNamespace(
        prefill_attention_backend=pair[0],
        decode_attention_backend=pair[1],
        attention_backend="fa3",
    )
    with (
        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(enabled),
        patch("sglang.srt.utils.device.is_sail", return_value=True),
    ):
        assert CommonKVManager._get_qsa_attention_mode(args, server_args) == expected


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
