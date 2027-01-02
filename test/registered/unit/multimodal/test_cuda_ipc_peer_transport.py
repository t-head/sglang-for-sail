"""CUDA IPC hand-off where the consumer runs on a peer device.

The in-tree CUDA IPC tests keep the producer and the consumer on device 0, so
the ready wait always runs on locally opened memory. Only a peer-opened
allocation exercises the cross-device stream memop path.
"""

import gc
import multiprocessing as mp
import time
import traceback
import unittest

import torch

from sglang.srt.multimodal.transport.cuda_ipc import (
    CudaIpcTensorTransportProxy,
    MmItemMemoryPool,
    _pool_handle_cache_clear,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="2-gpu-large")


def _produce_pooled_tensor(proxy_queue, consumer_done):
    """Tokenizer-worker-like producer owning the pool on device 0."""
    pool = source = proxy = None
    try:
        torch.cuda.set_device(0)
        pool = MmItemMemoryPool(
            memory_size=1 << 20,
            recycle_interval=0.01,
            base_gpu_id=0,
            consumer_count=1,
        )
        source = torch.arange(35, dtype=torch.float32, device="cuda").reshape(5, 7)
        proxy = pool.wrap_tensor(source, use_pool_handle_cache=True)
        if proxy is None:
            raise RuntimeError("test tensor did not fit in the CUDA IPC pool")
        # No producer synchronize: the peer consumer's wait must order the copy.
        proxy_queue.put(proxy)
        if not consumer_done.wait(timeout=60):
            raise TimeoutError("consumer did not release the CUDA IPC tensor")
        # The event only proves the consumer let go; the ack must also recycle.
        deadline = time.monotonic() + 60
        while pool.active_lease_count and time.monotonic() < deadline:
            time.sleep(0.05)
        if pool.active_lease_count:
            raise TimeoutError("peer acknowledgement did not recycle the pool lease")
    except Exception:  # pragma: no cover - returned to the parent
        proxy_queue.put(traceback.format_exc())
        raise
    finally:
        del proxy, source
        if pool is not None:
            pool.shutdown()
            del pool
        gc.collect()
        torch.cuda.ipc_collect()


class TestCudaIpcPeerTransport(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.device_count() < 2:
            raise unittest.SkipTest("two devices are required")
        if not torch.cuda.can_device_access_peer(1, 0):
            raise unittest.SkipTest("device 1 cannot access device 0 memory")

    def test_peer_consumer_reconstructs_pooled_tensor(self):
        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=_produce_pooled_tensor,
            args=(proxy_queue, consumer_done),
        )
        producer.start()
        proxy = reconstructed = None
        try:
            payload = proxy_queue.get(timeout=60)
            if not isinstance(payload, CudaIpcTensorTransportProxy):
                self.fail(f"CUDA IPC producer failed: {payload}")
            proxy = payload
            # Drop the alias so the finally block really releases the mapping.
            del payload

            torch.cuda.set_device(1)
            reconstructed = proxy.reconstruct_on_target_device(1)
            torch.cuda.synchronize()

            expected = torch.arange(35, dtype=torch.float32).reshape(5, 7).tolist()
            self.assertEqual(reconstructed.cpu().tolist(), expected)
        finally:
            del reconstructed, proxy
            _pool_handle_cache_clear()
            gc.collect()
            torch.cuda.ipc_collect()
            consumer_done.set()
            producer.join(timeout=60)
            if producer.is_alive():
                producer.terminate()
                producer.join(timeout=10)
            self.assertEqual(producer.exitcode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
