# SPDX-License-Identifier: Apache-2.0
"""Hardware-free tests of the multi-node Mooncake startup probe."""

import ctypes
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import recipe_pd_probe as probe


def read_record(root, name):
    # The production reader additionally requires Linux O_NOFOLLOW.
    path = root / name
    return json.loads(path.read_text()) if path.exists() else None


class PDProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.hosts = [f"192.0.2.{i + 1}" for i in range(4)]
        self.opts = dict(
            hosts=self.hosts,
            devices=["fixture0"],
            prefill=[0, 1],
            barrier=str(self.root),
            config_digest="a" * 64,
            family="ipv6",
        )
        self.enterContext(patch.object(probe, "_pd_read", read_record))

    def test_each_prefill_writes_all_decode_ranks(self):
        for hosts, prefill in (
            (self.hosts, [0, 1]),
            (self.hosts[:3], [0]),
            (self.hosts[:3], [2]),
        ):
            with self.subTest(hosts=hosts, prefill=prefill):
                self.check_transfers(hosts, prefill)

    def check_transfers(self, hosts, prefill):
        opts = {**self.opts, "hosts": hosts, "prefill": prefill}
        buffers = {}
        writes = set()

        def run(rank):
            engine = Mock()
            engine.initialize.return_value = 0
            engine.get_rpc_port.return_value = 9000
            engine.get_first_buffer_address.side_effect = buffers.__getitem__
            session = f"{hosts[rank]}:9000"

            def register(ptr, size):
                buffers[session] = ptr
                return 0

            def write(target, src, dst, size):
                self.assertEqual(dst, buffers[target] + rank)
                self.assertEqual(src, buffers[session] + rank)
                self.assertEqual(size, 1)
                ctypes.memmove(dst, src, size)
                writes.add((rank, target))
                return 0

            engine.register_memory.side_effect = register
            engine.transfer_sync_write.side_effect = write
            probe.probe(engine, rank=rank, **opts)
            engine.unregister_memory.assert_called_once_with(buffers[session])

        with ThreadPoolExecutor(len(hosts)) as pool:
            list(pool.map(run, range(len(hosts))))
        self.assertEqual(
            writes,
            {
                (r, f"{h}:9000")
                for r in prefill
                for i, h in enumerate(hosts)
                if i not in prefill
            },
        )
        self.assertFalse(list(self.root.iterdir()))

    def test_detects_unwritten_receive_buffer_and_cleans_up(self):
        engine = Mock()
        engine.initialize.return_value = 0
        engine.get_rpc_port.return_value = 9000

        def register(ptr, size):
            engine.get_first_buffer_address.return_value = ptr
            return 0

        engine.register_memory.side_effect = register
        probe._barrier_write(
            self.root, "rdma-ipv6-0-2.probe", dict(rank=0, config_digest="a" * 64)
        )
        with self.assertRaisesRegex(RuntimeError, "payload mismatch"):
            probe.probe(engine, rank=2, **self.opts)
        engine.unregister_memory.assert_called_once()
        self.assertFalse((self.root / "rdma-ipv6-2.probe").exists())

    def test_rejects_stale_peer_or_failed_transfer(self):
        engine = Mock()
        engine.initialize.return_value = engine.register_memory.return_value = 0
        engine.get_first_buffer_address.return_value = 1
        engine.transfer_sync_write.return_value = -1
        peer = dict(rank=2, port=9000, config_digest=self.opts["config_digest"])
        for changes, error in (
            ({"rank": 3}, ValueError),
            ({"config_digest": "stale"}, ValueError),
            ({"port": -1}, ValueError),
            ({}, RuntimeError),
        ):
            probe._barrier_write(self.root, "rdma-ipv6-2.probe", {**peer, **changes})
            with self.assertRaises(error):
                probe.probe(engine, rank=0, **self.opts)
        engine.transfer_sync_write.assert_called_once()
        self.assertEqual(engine.unregister_memory.call_count, 4)


if __name__ == "__main__":
    unittest.main()
