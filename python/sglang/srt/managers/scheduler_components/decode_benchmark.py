"""Scheduler-local input and measurement for the offline Decode benchmark."""

from __future__ import annotations

import gc
import json
import random
import time
from array import array
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import BatchTokenIDOutput
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler

WARM_RID = "scheduler-decode-bench:warm:"
DECODE_RID = "scheduler-decode-bench:decode:"


@dataclass(frozen=True)
class DecodeBenchmarkConfig:
    run_dir: str
    ranks: int
    batch_size: int = 128
    prefix_tokens: int = 126976
    suffix_tokens: int = 4096
    warmup_steps: int = 110
    measure_steps: int = 60
    temperature: float = 0.3
    top_p: float = 0.95
    top_k: int = 1024
    top_logprobs: int = 5
    max_new_tokens: int = 131072
    token_id_low: int = 1000
    token_id_high: int = 100000
    additional_batches: list[int] = field(default_factory=list)

    def __post_init__(self):
        if not Path(self.run_dir).is_absolute():
            raise ValueError("The benchmark run directory must be absolute")
        if (
            min(
                self.ranks,
                *self.batch_sizes,
                self.prefix_tokens,
                self.suffix_tokens,
                self.warmup_steps,
                self.measure_steps,
                self.max_new_tokens,
            )
            < 1
        ):
            raise ValueError("Rank, batch, token and step counts must be positive")
        if len(set(self.batch_sizes)) != len(self.batch_sizes):
            raise ValueError("Batch sizes must be distinct")
        if not 0 <= self.token_id_low < self.token_id_high:
            raise ValueError("Invalid synthetic token ID range")
        if self.top_logprobs < 0:
            raise ValueError("Top-logprobs must be nonnegative")

    @property
    def directory(self) -> Path:
        return Path(self.run_dir)

    @property
    def batch_sizes(self) -> tuple[int, ...]:
        return (self.batch_size, *self.additional_batches)

    def stages(self) -> tuple[DecodeBenchmarkConfig, ...]:
        if not self.additional_batches:
            return (self,)  # Preserve single-batch file names.
        return tuple(
            replace(
                self,
                batch_size=size,
                additional_batches=[],
                run_dir=str(self.directory / f"b{size}"),
            )
            for size in self.batch_sizes
        )


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as handle:
        json.dump(data, handle)
    tmp.replace(path)


def synthetic_tokens(
    config: DecodeBenchmarkConfig, seed: int | str, size: int
) -> array:
    rng = random.Random(seed)
    return array(
        "q",
        (rng.randrange(config.token_id_low, config.token_id_high) for _ in range(size)),
    )


def make_request(config, rank, rid, token_ids, vocab_size, *, warm=False):
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
    from sglang.srt.sampling.sampling_params import SamplingParams

    params = (
        SamplingParams(max_new_tokens=1, temperature=0)
        if warm
        else SamplingParams(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            ignore_eos=True,
            max_new_tokens=config.max_new_tokens,
        )
    )
    params.normalize(None)
    params.verify(vocab_size)
    stats = APIServerReqTimeStats()
    stats.set_created_time()
    stats.set_tokenize_finish_time()
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text=None,
        input_ids=token_ids,
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=params,
        return_logprob=not warm and config.top_logprobs > 0,
        logprob_start_len=-1,
        top_logprobs_num=0 if warm else config.top_logprobs,
        token_ids_logprob=None,
        stream=False,
        routed_dp_rank=rank,
        time_stats=stats,
    )


class SchedulerDecodeBenchmark:
    def __init__(self, scheduler: Scheduler, config: DecodeBenchmarkConfig, rank: int):
        self.scheduler = scheduler
        self.root = config.directory
        self.stages = config.stages()
        self.rank = rank
        self.vocab = scheduler.model_config.vocab_size
        if not 0 <= rank < config.ranks or config.token_id_high > self.vocab:
            raise ValueError("Invalid benchmark rank or IDs outside model vocabulary")
        if not scheduler.is_generation or scheduler.uocr_runtime is not None:
            raise ValueError("Scheduler Decode benchmark requires text generation")
        self._enter_stage(0)
        self.gc_callback = self.record_gc
        gc.callbacks.append(self.gc_callback)

    def _enter_stage(self, index):
        self.stage_index = index
        self.config = self.stages[index]
        self.prefix = None
        self.warm_round = 0
        self.next_poll = 0.0
        self.submitted = False
        self.aborted = False
        self.drained = False
        self.measure = False
        self.first_full = None
        self.full_steps = 0
        self.sample_offset = None
        self.samples = []
        self.gc_events = deque(maxlen=8192)
        self.gc_start = None

    def emit(self, name, **fields):
        directory = self.root if name == "exited" else self.config.directory
        write_json(
            directory / f"{name}-{self.rank}.json",
            dict(rank=self.rank, wall_time=time.time(), **fields),
        )

    def has_command(self, command):
        return (self.config.directory / command).is_file()

    def poll(self):
        now = time.perf_counter()
        if now < self.next_poll:
            return []
        self.next_poll = now + 0.2
        if (self.root / "shutdown").is_file():
            from sglang.srt.managers.io_struct import ShutdownReq

            return [ShutdownReq()]
        if self.has_command("abort"):
            if not self.aborted:
                from sglang.srt.managers.io_struct import AbortReq

                self.aborted = True
                return [AbortReq(rid="scheduler-decode-bench:")]
            if not self.drained and self.scheduler.is_fully_idle():
                self.emit("drained")
                self.drained = True
            if self.drained and self.has_command("advance"):
                self._enter_stage(self.stage_index + 1)
                self.emit("ready")
            return []
        if self.warm_round < 2 and self.has_command(f"warm-{self.warm_round + 1}"):
            self.warm_round += 1
            if self.prefix is None:
                self.prefix = synthetic_tokens(
                    self.config, 12345, self.config.prefix_tokens
                )
            return [
                make_request(
                    self.config,
                    self.rank,
                    f"{WARM_RID}{self.stage_index}:{self.warm_round}:{self.rank}",
                    self.prefix
                    + synthetic_tokens(self.config, f"warm:{self.stage_index}", 512),
                    self.vocab,
                    warm=True,
                )
            ]
        if self.warm_round == 2 and not self.submitted and self.has_command("submit"):
            if not self.has_command(f"prefix-2-{self.rank}.json"):
                return []
            self.submitted = True
            requests = [
                make_request(
                    self.config,
                    self.rank,
                    f"{DECODE_RID}{self.stage_index}:{self.rank}:{index}",
                    self.prefix
                    + synthetic_tokens(
                        self.config,
                        (
                            f"decode:{self.stage_index}:{self.rank}:{index}"
                            if len(self.stages) > 1
                            else self.rank * 1000 * 100003 + index
                        ),
                        self.config.suffix_tokens,
                    ),
                    self.vocab,
                )
                for index in range(self.config.batch_size)
            ]
            self.prefix = None
            return requests
        if self.first_full is not None and not self.measure:
            self.measure = self.has_command("measure")
        return []

    def record_warm_completion(self, req: Req) -> None:
        if not req.rid.startswith(WARM_RID) or not req.finished():
            return
        if len(req.output_ids_through_stop) != 1 or req.finished_reason.to_json().get(
            "type"
        ) not in ("stop", "length"):
            raise RuntimeError("A benchmark prefix warm-up did not generate one token")
        warm_round = req.rid.split(":")[-2]
        self.emit(f"prefix-{warm_round}", cached_tokens=req.cached_tokens)

    @staticmethod
    def consume_output(payload: BatchTokenIDOutput) -> None:
        if any(
            not rid.startswith((WARM_RID, DECODE_RID)) for rid in payload.rids or ()
        ):
            raise RuntimeError("Scheduler benchmark received a non-benchmark request")

    def record_gc(self, phase, info):
        now = time.perf_counter()
        if phase == "start":
            self.gc_start = now
        elif self.gc_start is not None:
            self.gc_events.append((self.gc_start, now))
            self.gc_start = None

    def record_step(self, batch: ScheduleBatch, start: float, elapsed: float) -> None:
        if (
            not self.submitted
            or self.aborted
            or len(self.samples) == self.config.measure_steps
        ):
            return
        if len(batch.reqs) != self.config.batch_size or self.scheduler.waiting_queue:
            if self.first_full is not None:
                raise RuntimeError("Scheduler benchmark lost the full Decode batch")
            return
        if self.first_full is None:
            if any(not req.rid.startswith(DECODE_RID) for req in batch.reqs):
                raise RuntimeError("Unexpected request in the benchmark Decode batch")
            if any(
                req.return_logprob != (self.config.top_logprobs > 0)
                or (
                    req.return_logprob
                    and req.logprob.top_logprobs_num != self.config.top_logprobs
                )
                for req in batch.reqs
            ):
                raise RuntimeError("Unexpected logprob settings in the Decode batch")
            hits = min(req.cached_tokens for req in batch.reqs)
            if hits < self.config.prefix_tokens:
                raise RuntimeError(
                    f"Expected {self.config.prefix_tokens} cached tokens, got {hits}"
                )
            if len(self.stages) > 1 and any(
                req.cached_tokens != self.config.prefix_tokens for req in batch.reqs
            ):
                raise RuntimeError("Unexpected cached suffix in Decode sweep")
            self.first_full = time.time()
            self.emit("full", cached_tokens=hits)
        self.full_steps += 1
        if self.full_steps == self.config.warmup_steps:
            self.emit("settled")
        if not self.measure or self.full_steps < self.config.warmup_steps:
            return
        if self.sample_offset is None:
            self.sample_offset = self.full_steps
            return  # Drop the interval that straddles the sampling boundary.
        end = start + elapsed
        gc_overlap = 0.0
        for gc_start, gc_end in reversed(self.gc_events):
            if gc_end <= start:
                break
            gc_overlap += max(0.0, min(end, gc_end) - max(start, gc_start))
        self.samples.append((elapsed, gc_overlap))
        if len(self.samples) == self.config.measure_steps:
            self.emit("timing", samples=self.samples)

    def close(self):
        if self.gc_callback in gc.callbacks:
            gc.callbacks.remove(self.gc_callback)
