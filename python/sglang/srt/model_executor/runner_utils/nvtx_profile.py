"""Optional shape-rich NVTX ranges and model_prof iteration bookkeeping."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

_ENABLED = envs.SGLANG_PROFILE_NVTX.get()
_BATCH_ACTIVE = ContextVar("sglang_nvtx_batch_active", default=False)
_prof_iter = None
if _ENABLED:
    try:
        from torch.cuda.nvtx import range_pop, range_push
    except ImportError:
        _ENABLED = False
    if _ENABLED:
        try:
            from model_prof import prof_iter as _prof_iter
        except ImportError:
            pass


@contextmanager
def _range(label):
    range_push(label)
    try:
        yield
    finally:
        range_pop()


def _profile_iteration(iteration):
    if _prof_iter is not None and not get_is_capture_mode():
        _prof_iter(iteration)


def batch_iteration_enabled():
    return _ENABLED and _prof_iter is not None


def profile_model_batch_iteration(model_runner, batch=None):
    """Advance model_prof once for a standalone logical benchmark batch."""
    if not batch_iteration_enabled():
        return
    if batch is not None and getattr(batch, "nvtx_has_global_work", None) is False:
        return
    model_runner.nvtx_profiler.before_forward()


def profile_batch_iteration(fn):
    if not batch_iteration_enabled():
        return fn

    @wraps(fn)
    def wrapped(self, batch, *args, **kwargs):
        if get_is_capture_mode() or _BATCH_ACTIVE.get():
            return fn(self, batch, *args, **kwargs)

        token = _BATCH_ACTIVE.set(True)
        try:
            # Skip counting only when the entire DP group is known to be idle.
            # Still run the batch with the reentry guard in place.
            if batch.nvtx_has_global_work is not False:
                self.tp_worker.model_runner.nvtx_profiler.before_forward()
            return fn(self, batch, *args, **kwargs)
        finally:
            _BATCH_ACTIVE.reset(token)

    return wrapped


def profile_mtp_stage(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(self, *args, **kwargs):
            if not _ENABLED:
                return fn(self, *args, **kwargs)
            profiler = self.target_worker.model_runner.nvtx_profiler
            with profiler.range(name):
                return fn(self, *args, **kwargs)

        return wrapped

    return decorate


class RunnerNvtxProfiler:
    def __init__(self, *, is_draft_worker):
        self.is_draft_worker = is_draft_worker
        self.iteration = 0

    def range(self, label):
        return _range(label) if _ENABLED else nullcontext()

    def forward_range(self, forward_batch, forward_pass_id):
        if not _ENABLED:
            return nullcontext()
        prefill_bs = (
            len(forward_batch.extend_seq_lens_cpu)
            if forward_batch.forward_mode.is_extend_without_speculative()
            and forward_batch.extend_seq_lens_cpu is not None
            else 0
        )
        return self.range(
            f"total bs={forward_batch.batch_size}, P bs={prefill_bs}, "
            f"forward_pass_id={forward_pass_id}"
        )

    def before_forward(self):
        if (
            _ENABLED
            and _prof_iter is not None
            and not self.is_draft_worker
            and not get_is_capture_mode()
        ):
            _profile_iteration(self.iteration)
            self.iteration += 1

    def mode_range(self, mode):
        if not _ENABLED:
            return nullcontext()
        if mode.is_decode():
            name = "forward_decode"
        elif mode.is_idle():
            name = "forward_idle"
        else:
            name = "forward_extend"
        return self.range(name)

    def sample_range(self, logits):
        if not _ENABLED:
            return nullcontext()
        return self.range(f"[FW_NATIVE] op:sample,logits_output:{logits.shape}")
