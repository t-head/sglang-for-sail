# SPDX-License-Identifier: Apache-2.0
"""One bounded, isolated Mooncake data-plane check before PD model startup."""

import ctypes
import json
import os
import sys
import time
from pathlib import Path

# The worker starts this script with python -I.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recipe_runner import _barrier_names, _barrier_write, _pd_read, _peer_failures


def probe(
    engine,
    *,
    rank,
    hosts,
    prefill,
    devices,
    barrier,
    config_digest,
    family,
    node_rank=None,
):
    # Probe records address virtual engines; runtime failure records address hosts.
    own_node = rank if node_rank is None else node_rank
    root = Path(barrier)
    deadline = time.monotonic() + 60
    if family not in ("ipv4", "ipv6") or os.environ.get("MC_FORCE_TCP") == "1":
        raise ValueError("PD preflight requires RDMA")
    if engine.initialize(hosts[rank], "P2PHANDSHAKE", "rdma", ",".join(devices)):
        raise RuntimeError("PD probe engine initialization failed")

    def wait_for(predicate):
        while time.monotonic() < deadline:
            if _peer_failures(root, own_rank=own_node):
                raise RuntimeError("PD probe peer failed")
            record = predicate()
            if record:
                return record
            time.sleep(0.1)
        raise TimeoutError("PD probe timed out waiting for peer")

    def receive(name, peer):
        record = wait_for(lambda: _pd_read(root, name))
        if record.get("rank") != peer or record.get("config_digest") != config_digest:
            raise ValueError("invalid PD probe peer")
        return record

    # The shared directory carries only RPC ports and acknowledgements.
    # Retrieve the remote registered region through Mooncake's own handshake.
    buf = ctypes.create_string_buffer(len(hosts))
    ptr = ctypes.addressof(buf)
    if engine.register_memory(ptr, len(buf)):
        raise RuntimeError("PD probe memory registration failed")
    prefix = f"rdma-{family}"
    own = {"rank": rank, "config_digest": config_digest}
    try:
        if rank in prefill:
            buf[rank] = rank + 1
            for target, host in enumerate(hosts):
                if target in prefill:
                    continue
                port = receive(f"{prefix}-{target}.probe", target).get("port")
                if type(port) is not int or not 0 < port < 65536:
                    raise ValueError("invalid PD probe RPC port")
                session = f"{host}:{port}"
                dst = engine.get_first_buffer_address(session)
                if not dst or engine.transfer_sync_write(
                    session, ptr + rank, dst + rank, 1
                ):
                    raise RuntimeError("PD probe RDMA write failed")
                done = f"{prefix}-{rank}-{target}.probe"
                _barrier_write(root, done, own)
                try:
                    wait_for(lambda: done not in _barrier_names(root))
                finally:
                    (root / done).unlink(missing_ok=True)
        else:
            port = engine.get_rpc_port()
            if engine.get_first_buffer_address(f"{hosts[rank]}:{port}") != ptr:
                raise RuntimeError("unexpected PD probe buffer")
            ready = f"{prefix}-{rank}.probe"
            _barrier_write(root, ready, dict(own, port=port))
            try:
                for source in prefill:
                    done = f"{prefix}-{source}-{rank}.probe"
                    receive(done, source)
                    if buf.raw[source] != source + 1:
                        raise RuntimeError("PD probe payload mismatch")
                    (root / done).unlink()
            finally:
                (root / ready).unlink(missing_ok=True)
    finally:
        engine.unregister_memory(ptr)


if __name__ == "__main__":
    from mooncake.engine import TransferEngine

    os.umask(0o077)
    probe(TransferEngine(), **json.load(sys.stdin))
