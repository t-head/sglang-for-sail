"""Peer copies from execution weights into a single layer of symmetric staging."""

import logging
from contextlib import contextmanager

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import exchange_sync_rows

logger = logging.getLogger(__name__)


# A failed completion collective cannot be retried safely on the broken
# group. Keep only the allocation and its peer mapping until process exit.
_UNCONFIRMED_STAGING: list[tuple[torch.Tensor, object]] = []


class CopyFenceError(RuntimeError):
    """A sender could not confirm that its stream stopped writing to peers."""


class PeerStagingUnavailable(RuntimeError):
    pass


@contextmanager
def _agree_on_staging(group):
    """All peers must finish the local stage before entering the next collective."""
    error = None
    try:
        yield
    except (RuntimeError, OSError, NotImplementedError) as exc:
        error = str(exc)
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    for rank, message in enumerate(errors):
        if message is not None:
            raise PeerStagingUnavailable(f"EP rank {rank}: {message}")


def _new_copy_group(ranks: list[int]) -> dist.ProcessGroup:
    # Every WORLD rank must participate in ordinary group creation.
    if len(ranks) != dist.get_world_size():
        raise PeerStagingUnavailable("Async expert copies require EP to span WORLD")
    # Local synchronization can reuse a destroyed group's Gloo rendezvous
    # keys when a runner is recreated. Use the default group counter instead.
    return dist.new_group(ranks=ranks, backend="gloo")


class ExpertCopyEngine:
    def __init__(self, group):
        self.group = group

    @classmethod
    def try_create(cls, group):
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.utils.device import is_mnnvl_fabric_device

        # Reject subgroups before compiling kernels or mapping peer memory.
        if len(group.ranks) != dist.get_world_size():
            return None

        try:
            import torch.distributed._symmetric_memory as symm

            from sglang.kernels.ops.communication.expert_copy import load_expert_copy

            if not all(hasattr(symm, name) for name in ("empty", "rendezvous")):
                return None
            if get_parallel().nnodes > 1 and not is_mnnvl_fabric_device():
                return None
            # The process may see unrelated GPUs or a rank-local device mask.
            # Peer mapping is validated by the EP group's rendezvous in prepare().
            load_expert_copy()
        except (ImportError, OSError, RuntimeError) as exc:
            logger.warning("Cannot initialize the EPLB copy engine: %s", exc)
            return None
        return cls(group)

    def prepare(self, weights):
        import torch.distributed._symmetric_memory as symm

        total = 0
        self.regions = []
        for t in weights:
            total = (total + 255) // 256 * 256
            slot_bytes = t.stride(0) * t.element_size()
            self.regions.append((total, slot_bytes))
            total += t.shape[0] * slot_bytes
        self.slots = weights[0].shape[0]
        self.rank = self.group.rank_in_group
        world = self.group.world_size
        with _agree_on_staging(self.group.cpu_group):
            self.arena = symm.empty(total, dtype=torch.uint8, device=weights[0].device)
        with _agree_on_staging(self.group.cpu_group):
            self.handle = symm.rendezvous(self.arena, group=self.group.device_group)
            if self.handle is None:
                raise PeerStagingUnavailable("Symmetric memory rendezvous failed")
            self.peer_bases = [
                self.handle.get_buffer(r, (total,), torch.uint8).data_ptr()
                for r in range(world)
            ]
            if not all(self.peer_bases):
                raise PeerStagingUnavailable("Could not map all EP peer buffers")
            self.stream = torch.cuda.Stream(device=weights[0].device)
        # The worker and the forward thread may enter collectives concurrently.
        self.copy_group = _new_copy_group(self.group.ranks)
        self.requests = torch.full((self.slots, 2), -1, dtype=torch.int32, device="cpu")
        self.peer_requests = self.requests.new_empty((world, self.slots, 2))
        return [
            self.arena[offset : offset + t.numel() * t.element_size()]
            .view(t.dtype)
            .as_strided(t.shape, t.stride())
            for t, (offset, _) in zip(weights, self.regions, strict=True)
        ]

    # -1 means an unused slot. A failed worker must still participate in
    # the request exchange to keep peers from writing into live staging.
    _STAGING_UNAVAILABLE = -2

    def _exchange_requests(self):
        # Use the scheduler's gather + broadcast for small Gloo messages.
        exchange_sync_rows(
            self.peer_requests.view(-1), self.requests.view(-1), self.copy_group
        )

    def reject_transfer(self):
        self.requests.fill_(self._STAGING_UNAVAILABLE)
        self._exchange_requests()

    def transfer(self, weights, plan):
        try:
            self.requests.fill_(-1)
            for source_rank, pairs in plan.reads.items():
                for src, dst in pairs:
                    self.requests[dst, 0] = source_rank
                    self.requests[dst, 1] = src
        except BaseException:
            self.reject_transfer()
            raise

        self._exchange_requests()
        src_ptrs, dst_ptrs, sizes = [], [], []
        moves = [(self.rank, src, dst) for src, dst in plan.weight2buffer_copies]
        for peer, rows in enumerate(self.peer_requests.tolist()):
            if rows[0][0] == self._STAGING_UNAVAILABLE:
                raise RuntimeError(f"EP rank {peer} could not prepare staging")
            for dst, (owner, src) in enumerate(rows):
                if owner == self.rank:
                    moves.append((peer, src, dst))
        bases = [t.data_ptr() for t in weights]
        for peer, src, dst in moves:
            for base, (offset, size) in zip(bases, self.regions, strict=True):
                src_ptrs.append(base + src * size)
                dst_ptrs.append(self.peer_bases[peer] + offset + dst * size)
                sizes.append(size)
        if sizes:
            from sglang.kernels.ops.communication.expert_copy import (
                enqueue_expert_copies,
            )

            try:
                enqueue_expert_copies(
                    src_ptrs, dst_ptrs, sizes, self.stream.cuda_stream
                )
            finally:
                try:
                    self.stream.synchronize()
                except BaseException as exc:
                    raise CopyFenceError(
                        "Could not fence outgoing EPLB writes"
                    ) from exc

    def retain_staging(self):
        _UNCONFIRMED_STAGING.append((self.arena, self.handle))

    def close(self):
        if hasattr(self, "copy_group"):
            if dist.is_initialized():
                dist.destroy_process_group(self.copy_group)
            del self.copy_group
