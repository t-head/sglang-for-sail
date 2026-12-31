"""One admission vote per fixed DP8 scheduling pass, before allocating fresh KV."""


class YocoPhase:
    # One-hot counts, reduced over the scheduler TP CPU group.
    OTHER, IDLE, NEW, FINAL = range(4)

    def __init__(self, reduce_counts, log_interval=0, rank=0):
        self.log_interval = log_interval
        self.rank = rank
        self.stats = {}
        self.tick = 0
        self.reduce_counts = reduce_counts
        self.cold = True
        self.pending = None
        self.voted = False
        self.eligible = False

    def begin(self, waiting, eligible, *, retiring=False):
        if self.pending is not None and self.pending not in waiting:
            self.pending = None
        self.blocked = (
            "busy" if not eligible else "pending" if self.pending is not None else None
        )
        self.eligible = self.blocked is None
        self.retiring = retiring and eligible
        self.voted = False

    def vote(self, kind, req=None):
        if self.voted:
            return False
        self.voted = True
        proposal = kind
        if not self.eligible:
            kind = self.OTHER
        counts = self.reduce_counts(kind)
        other, idle, _, final = counts
        # Idle peers may be late arrivals. An admitted final chunk never
        # waits. Pending identities veto another hold until admitted/cancelled.
        hold = (
            kind == self.NEW and not other and (final > 0 or (self.cold and idle > 0))
        )
        if self.log_interval > 0:
            self._record(proposal, counts, hold)
        self.cold = idle == 8
        if hold:
            self.pending = req
        return bool(hold)

    def _record(self, proposal, counts, hold):
        import logging

        other, _, new, final = counts
        reason = self.blocked or (
            "unsupported"
            if proposal == self.OTHER
            else "peer_veto"
            if other
            else "hold_skew"
            if hold and final
            else "hold_cold"
            if hold
            else "idle"
            if proposal == self.IDLE
            else "continue"
            if proposal == self.FINAL
            else "admit"
        )
        self.tick += 1
        for key in (
            reason,
            "retiring" if self.retiring else None,
            "mixed_vote" if new and final else None,
            "all_new" if new == 8 else None,
            "all_final" if final == 8 else None,
        ):
            if key:
                self.stats[key] = self.stats.get(key, 0) + 1
        if self.tick % self.log_interval == 0 or (
            reason.startswith("hold") and self.stats[reason] <= 3
        ):
            logging.getLogger(__name__).info(
                "YoCo phase rank=%d tick=%d O/I/N/F=%s reason=%s cumulative=%s",
                self.rank,
                self.tick,
                counts,
                reason,
                self.stats,
            )

    def fresh(self, req, prefix, length, exclusive):
        paired = (
            exclusive
            and length == 2048
            and len(req.full_untruncated_fill_ids) - prefix == 4096
        )
        return self.vote(self.NEW if paired else self.OTHER, req)

    def finish(self, idle):
        if not self.voted:
            self.vote(self.IDLE if idle else self.OTHER)


def make_phase(group, enabled):
    import torch
    import torch.distributed as dist

    if group is None or dist.get_world_size(group) != 8:
        return None
    # Every fixed DP8 peer participates at startup, even with mismatched flags.
    flag = torch.tensor([int(enabled)], dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    if not flag.item():
        return None
    counts = torch.zeros(4, dtype=torch.int32, device="cpu")

    def reduce_counts(kind):
        counts.zero_()
        counts[kind] = 1
        dist.all_reduce(counts, group=group)
        return counts.tolist()

    from sglang.srt.environ import envs

    return YocoPhase(
        reduce_counts,
        envs.SGLANG_OPT_YOCO_PHASE_LOG_INTERVAL.get(),
        dist.get_rank(group),
    )
