"""Scheduler-local input and measurement for the offline Decode benchmark."""

from __future__ import annotations

import gc
import hashlib
import json
import re
import sys
import time
from array import array
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from sglang.benchmark.decode_control import ControlClient, address

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import BatchTokenIDOutput
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler

WARM_RID = "scheduler-decode-bench:warm:"
DECODE_RID = "scheduler-decode-bench:decode:"


PROTOCOL = "deepinfer-cdd32f0c-v1"


@dataclass(frozen=True)
class DecodeBenchmarkConfig:
    run_dir: str
    ranks: int
    control_address: str
    control_session: str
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
    input_protocol: str = PROTOCOL
    seed: int = 0
    trace_batches: list[int] = field(default_factory=list)
    additional_batches: list[int] = field(default_factory=list)
    profile_stage: bool = False
    profile_only: bool = False
    keep_engine: bool = False
    trace_dir: str | None = None
    trace_steps: int = 3
    profile_lead_steps: int = 192
    expected_input_sha256: str | None = None

    def __post_init__(self):
        address(self.control_address)
        if not re.fullmatch(r"[0-9a-f]{32}", self.control_session):
            raise ValueError("Expected a unique 32-hex-digit benchmark control session")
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
                self.trace_steps,
                self.profile_lead_steps,
            )
            < 1
        ):
            raise ValueError("Rank, batch, token and step counts must be positive")
        if len(set(self.batch_sizes)) != len(self.batch_sizes):
            raise ValueError("Batch sizes must be distinct")
        if self.input_protocol != PROTOCOL or self.seed < 0:
            raise ValueError(
                "Expected the DeepInfer input protocol and a nonnegative seed"
            )
        if self.trace_dir is not None and not Path(self.trace_dir).is_absolute():
            raise ValueError("The trace directory must be absolute")
        if self.expected_input_sha256 is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.expected_input_sha256
        ):
            raise ValueError("Expected a SHA256 input digest")
        if self.profile_stage and (self.additional_batches or self.trace_batches):
            raise ValueError("Use one batch for a trace-only replay")
        if self.trace_batches and (
            self.profile_only
            or len(set(self.trace_batches)) != len(self.trace_batches)
            or not set(self.trace_batches).issubset(self.batch_sizes)
        ):
            raise ValueError("Trace batches must be distinct and measured first")
        if self.top_logprobs < 0:
            raise ValueError("Top-logprobs must be nonnegative")

    @property
    def directory(self) -> Path:
        return Path(self.run_dir)

    @property
    def batch_sizes(self) -> tuple[int, ...]:
        return (self.batch_size, *self.additional_batches)

    def stages(self) -> tuple[DecodeBenchmarkConfig, ...]:
        if self.profile_only:
            return tuple(
                resident_profile_stage(self, i, b)
                for i, b in enumerate(self.batch_sizes)
            )
        if not self.additional_batches and not self.trace_batches:
            return (self,)  # Preserve single-batch file names.
        measure = tuple(
            replace(
                self,
                batch_size=size,
                additional_batches=[],
                trace_batches=[],
                run_dir=str(self.directory / f"b{size}"),
            )
            for size in self.batch_sizes
        )
        if not self.trace_batches:
            return measure
        return measure + tuple(
            replace(
                self,
                batch_size=b,
                additional_batches=[],
                trace_batches=[],
                profile_stage=True,
                run_dir=str(self.directory / f"profile-b{b}"),
            )
            for b in self.trace_batches
        )


def resident_profile_stage(base, index, batch):
    if (
        type(index) is not int
        or index < 0
        or type(batch) is not int
        or batch not in base.batch_sizes
    ):
        raise ValueError(
            "A resident capture must use a captured batch and a nonnegative sequence"
        )
    return replace(
        base,
        batch_size=batch,
        additional_batches=[],
        trace_batches=[],
        profile_stage=True,
        profile_only=False,
        keep_engine=False,
        run_dir=str(base.directory / f"resident-{index:04d}-b{batch}"),
    )


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as handle:
        json.dump(data, handle)
    tmp.replace(path)


def token_digest(tokens):
    # Canonical little-endian token bytes, independent of the host machine.
    values = array("i", tokens)
    if values.itemsize != 4:
        raise RuntimeError("Expected 32-bit int")
    if sys.byteorder != "little":
        values.byteswap()
    return hashlib.sha256(values).hexdigest()


def rank_input(vocab_size, tokenizer, rank, prefix_len=126976, suffix_len=4096, seed=0):
    """DeepInfer cdd32f0c examples/benchmark.py: one CPU draw, then fork."""
    import torch

    added = {int(i) for i in tokenizer.added_tokens_decoder}
    allowed = torch.tensor(
        [i for i in range(vocab_size) if i not in added],
        dtype=torch.int32,
        device="cpu",
    )
    if len(allowed) < 2:
        raise ValueError("Not enough regular tokens")
    generator = torch.Generator(device="cpu").manual_seed(seed + rank)
    indices = torch.randint(
        0,
        len(allowed),
        (prefix_len + suffix_len,),
        generator=generator,
        dtype=torch.int64,
        device="cpu",
    )
    prompt = array("q", allowed[indices].tolist())
    # The warm probe must diverge exactly at the cache boundary. Never
    # publish a real request's suffix for its siblings or the next stage.
    warm = prompt[: prefix_len + min(512, suffix_len)]
    warm[prefix_len] = int(allowed[(int(indices[prefix_len]) + 1) % len(allowed)])
    identity = dict(
        protocol=PROTOCOL,
        base_seed=seed,
        seed=seed + rank,
        vocab_size=vocab_size,
        allowed_sha256=token_digest(allowed.tolist()),
        token_count=len(prompt),
        prompt_sha256=token_digest(prompt),
    )
    return prompt, warm, identity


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
        self.base_config = config
        self.stages = config.stages()
        self.rank = rank
        self.vocab = scheduler.model_config.vocab_size
        if not 0 <= rank < config.ranks:
            raise ValueError("Invalid attention DP rank")
        if not scheduler.is_generation or scheduler.uocr_runtime is not None:
            raise ValueError("Scheduler Decode benchmark requires text generation")
        self.prompt, self.warm_input, self.identity = rank_input(
            self.vocab,
            scheduler.tokenizer,
            rank,
            config.prefix_tokens,
            config.suffix_tokens,
            config.seed,
        )
        self._factory = scheduler._create_generation_req
        scheduler._create_generation_req = self._make_req
        self.control = ControlClient(
            config.control_address, config.control_session, asdict(config), "rank", rank
        )
        self._enter_stage(0)
        self.gc_callback = self.record_gc
        gc.callbacks.append(self.gc_callback)

    def _make_req(self, *args, **kwargs):
        req = self._factory(*args, **kwargs)
        if req.rid.startswith(DECODE_RID):
            if not hasattr(req, "skip_radix_cache_insert"):
                raise RuntimeError("This image cannot isolate sibling KV inserts")
            req.skip_radix_cache_insert = True
        return req

    def _enter_stage(self, index):
        self.stage_index = index
        self.config = self.stages[index]
        self.warm_round = 0
        self.next_poll = 0.0
        self.submitted = False
        self.aborted = False
        self.drained = False
        self.measure = False
        self.first_full = None
        self.full_steps = 0
        self.sample_offset = None
        self.capture_ready = False
        self.capture_step = None
        self.capture_complete = False
        self.samples = []
        self.gc_events = deque(maxlen=8192)
        self.gc_start = None

    def emit(self, name, **fields):
        directory = self.root if name == "exited" else self.config.directory
        row = dict(rank=self.rank, wall_time=time.time(), **fields)
        write_json(directory / f"{name}-{self.rank}.json", row)
        self.control.emit(self.stage_key(directory), name, row)
        if name == "exited":
            # Scheduler teardown calls close() before this final notification.
            self.control.flush()
            self.control.close()

    def stage_key(self, directory=None):
        return str((directory or self.config.directory).relative_to(self.root))

    def has_command(self, command):
        return self.control.command(self.stage_key(), command) is not None

    def poll(self):
        now = time.perf_counter()
        if now < self.next_poll:
            return []
        self.next_poll = now + 0.2
        if self.control.command(".", "shutdown") is not None:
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
            elif self.drained and self.base_config.keep_engine:
                command = self.control.command(".", f"resident-next-{len(self.stages)}")
                if command is not None:
                    index = command["index"]
                    if index == len(self.stages):
                        stage = resident_profile_stage(
                            self.base_config, index, command["batch"]
                        )
                        stage.directory.mkdir(mode=0o700, exist_ok=True)
                        self.stages += (stage,)
                        self._enter_stage(index)
                        self.emit("ready")
            return []
        if self.warm_round < 2 and self.has_command(f"warm-{self.warm_round + 1}"):
            self.warm_round += 1
            return [
                make_request(
                    self.config,
                    self.rank,
                    f"{WARM_RID}{self.stage_index}:{self.warm_round}:{self.rank}",
                    self.warm_input[:],
                    self.vocab,
                    warm=True,
                )
            ]
        if self.warm_round == 2 and not self.submitted and self.has_command("submit"):
            if not self.control.has_emitted(self.stage_key(), "prefix-2"):
                return []
            from sglang.srt.utils import set_random_seed

            # The native sweep starts a fresh process per batch. Reset only
            # after the prior stage drained and both prefix probes finished.
            set_random_seed(self.config.seed + self.rank)
            self.submitted = True
            return [
                make_request(
                    self.config,
                    self.rank,
                    f"{DECODE_RID}{self.stage_index}:{self.rank}:{index}",
                    self.prompt[:],
                    self.vocab,
                )
                for index in range(self.config.batch_size)
            ]
        if self.first_full is not None and not self.measure:
            self.measure = self.has_command("measure")
        if (
            self.config.profile_stage
            and self.full_steps >= self.config.warmup_steps
            and not self.capture_complete
        ):
            self.advance_profile()
        return []

    def advance_profile(self):
        if not self.capture_ready:
            self.emit("capture-ready", forward_ct=self.scheduler.forward_ct)
            self.capture_ready = True
        trace_root = (
            Path(self.base_config.trace_dir)
            if self.base_config.trace_dir
            else self.root / "traces"
        )
        trace_dir = trace_root / self.config.directory.relative_to(self.root)
        if self.capture_step is None:
            from sglang.srt.managers.io_struct import ProfileReq

            plan = self.control.command(self.stage_key(), "profile-start")
            if plan is None:
                return
            self.capture_step = plan["forward_ct"]
            if self.scheduler.forward_ct >= self.capture_step:
                raise RuntimeError("Missed synchronized Verify profiling step")
            trace_dir.mkdir(parents=True, exist_ok=True)
            response = self.scheduler.profiler_manager._profile(
                ProfileReq(
                    output_dir=str(trace_dir),
                    start_step=self.capture_step,
                    num_steps=self.config.trace_steps,
                    activities=["CPU", "GPU"],
                    with_stack=False,
                    record_shapes=False,
                    profile_id=f"decode-b{self.config.batch_size}",
                    profile_prefix=f"rank{self.rank:02d}",
                )
            )
            if not response or not response.success:
                raise RuntimeError(f"Could not arm the Verify profiler: {response}")
        elif self.scheduler.forward_ct > self.capture_step + self.config.trace_steps:
            files = list(trace_dir.glob(f"rank{self.rank:02d}-*.trace.json.gz"))
            if len(files) != 1 or files[0].stat().st_size == 0:
                raise RuntimeError("Expected exactly one nonempty local rank trace")
            self.capture_complete = True
            self.emit(
                "profiled",
                start_forward=self.capture_step,
                steps=self.config.trace_steps,
                filename=files[0].name,
                bytes=files[0].stat().st_size,
            )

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
            for req in batch.reqs:
                if (
                    req.cached_tokens != self.config.prefix_tokens
                    or not req.skip_radix_cache_insert
                ):
                    raise RuntimeError(
                        f"Unexpected KV reuse for {req.rid}: {req.cached_tokens}"
                    )
                if req.origin_input_ids != self.prompt:
                    raise RuntimeError(f"Input changed before full batch: {req.rid}")
            self.first_full = time.time()
            self.emit(
                "full", cached_tokens=self.config.prefix_tokens, input=self.identity
            )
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
        self.scheduler._create_generation_req = self._factory
        if self.gc_callback in gc.callbacks:
            gc.callbacks.remove(self.gc_callback)
