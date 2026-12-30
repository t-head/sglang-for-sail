"""Qualified PPU FlashInfer FA2 specialization for the DSpark Draft Graph4."""

import hashlib
import types
from pathlib import Path

import torch
from sglang.srt.speculative.spec_info import SpecInputType

GRAPH_VARIANT = "ppu_dspark_draft_q64_kv4"
BATCH_SIZE = 4
BLOCK_SIZE = 5
_LIBRARY_SHA = "17ed14449f95a3eb6d24383c8c182317b87986ef230ea9319d56b88696b6f7da"
_FLASHINFER_SOURCES = {
    "prefill": "743953a8d301d89c6943dc48a8f6b393c0d636b71b165ae1842c2c65c7defaab",
    "utils": "6cb8ebcc25eb65521808bf40a8aaf0c5a868827283955867ae382ad7ec773815",
}


class UnsupportedGraph4(RuntimeError):
    """The qualified specialization cannot be used with this input or runtime."""


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches_batch(batch, *, capture=False):
    spec = batch.spec_info
    lengths = batch.seq_lens_cpu
    mode = batch.forward_mode if capture else batch.actual_forward_mode
    return (
        mode is not None
        and mode.is_target_verify()
        and batch.batch_size == BATCH_SIZE
        and batch.positions.numel() == BATCH_SIZE * BLOCK_SIZE
        and (capture or batch.num_padding == 0)
        and batch.encoder_lens is None
        and spec is not None
        and spec.spec_input_type == SpecInputType.DFLASH_VERIFY
        and spec.num_tokens_per_req == spec.draft_token_num == BLOCK_SIZE
        and spec.custom_mask is None
        and spec.ragged_verify_layout is None
        and lengths is not None
        and lengths.device.type == "cpu"
        and lengths.dtype == torch.int64
        and lengths.shape == (BATCH_SIZE,)
        and all(x == 1 if capture else x >= BLOCK_SIZE for x in lengths.tolist())
    )


def matches_backend(backend):
    updater = backend.indices_updater_prefill
    return (
        backend.prefill_backend == "fa2"
        and backend.dispatch_reason is None
        and backend.num_wrappers == 1
        and not backend.use_sliding_window_kv_pool
        and (updater.num_qo_heads, updater.num_kv_heads, updater.head_dim)
        == (16, 4, 128)
        and updater.q_data_type == torch.bfloat16
        and updater.data_type == torch.float8_e4m3fn
    )


def load_module(path):
    from flashinfer import prefill, utils
    from tvm_ffi import load_module as load_ffi_module

    if any(
        _sha256(module.__file__) != _FLASHINFER_SOURCES[name]
        for name, module in (("prefill", prefill), ("utils", utils))
    ):
        raise UnsupportedGraph4("unqualified FlashInfer Python ABI")
    if not path:
        raise UnsupportedGraph4("SGLANG_SAIL_DSPARK_DRAFT_Q64_KV4_LIBRARY is unset")

    library = Path(path).resolve(strict=True)
    if _sha256(library) != _LIBRARY_SHA:
        raise UnsupportedGraph4("unqualified Q64/KV4 library")
    try:
        private = load_ffi_module(str(library))
    except (OSError, RuntimeError) as e:
        raise UnsupportedGraph4("cannot load the qualified Q64/KV4 library") from e

    # Reuse the pinned FA2 Python run bridge with a private generator. Its
    # registration decorators in the pinned utils are inert; the stock module
    # cache and the native Graph4 wrapper keep their original specialization.
    factory = prefill.get_batch_prefill_module.__wrapped__

    class Builder:
        def build_and_load(self):
            return private

    specialization = (
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.bfloat16,
        torch.int32,
        128,
        128,
        0,
        False,
        False,
        False,
    )

    def generate(backend, *args):
        if backend != "fa2" or args != specialization:
            raise UnsupportedGraph4("unexpected FA2 specialization")
        return Builder()

    namespace = dict(factory.__globals__, gen_batch_prefill_module=generate)
    private_factory = types.FunctionType(
        factory.__code__,
        namespace,
        name=factory.__name__,
        argdefs=factory.__defaults__,
        closure=factory.__closure__,
    )
    private_factory.__kwdefaults__ = factory.__kwdefaults__
    private_factory.__annotations__ = factory.__annotations__
    return private_factory("fa2", *specialization)


def install_wrapper(wrapper, forward_batch, module):
    """Replace the second capture's initial stock plan using actual Draft width."""
    if (
        not wrapper.is_cuda_graph_enabled
        or wrapper._backend != "fa2"
        or wrapper._kv_layout != "NHD"
        or wrapper._jit_module is not None
        or wrapper._custom_mask_buf is not None
        or wrapper._mask_indptr_buf is not None
        or wrapper._max_total_num_rows != BATCH_SIZE * BLOCK_SIZE
    ):
        raise UnsupportedGraph4("unexpected Graph4 prefill wrapper")

    stock = tuple(wrapper._plan_info)
    if len(stock) != 15 or (stock[0], stock[1], stock[3], *stock[13:]) != (
        19,
        20,
        128,
        1,
        1,
    ):
        raise UnsupportedGraph4("unexpected native Graph4 plan")

    width = forward_batch.spec_info.num_tokens_per_req
    # The capture host buffer holds prefix lengths. DFLASH adds Draft width
    # for the device plan. Replay already carries effective host KV lengths.
    lengths = forward_batch.seq_lens_cpu.to(torch.int32) + width
    qo = torch.arange(BATCH_SIZE + 1, dtype=torch.int32, device="cpu") * width
    kv = torch.zeros_like(qo)
    torch.cumsum(lengths, dim=0, dtype=torch.int32, out=kv[1:])
    plan = module.plan(
        wrapper._float_workspace_buffer,
        wrapper._int_workspace_buffer,
        wrapper._pin_memory_int_workspace_buffer,
        qo,
        kv,
        lengths,
        BATCH_SIZE * width,
        BATCH_SIZE,
        16,
        4,
        1,
        True,
        128,
        128,
        False,
        -1,
        -1,
        False,
        0,
        width,
    )
    candidate = tuple(plan)
    if len(candidate) != len(stock):
        raise UnsupportedGraph4("unexpected Q64 Graph4 plan ABI")
    expected = list(stock)
    expected[3] = 64  # cta_tile_q
    expected[11] = candidate[11]  # s_offset follows the size of the V workspace.
    if candidate != tuple(expected):
        raise UnsupportedGraph4("unexpected Q64 Graph4 plan layout")

    def refresh_plan(*args):
        try:
            replay = module.plan(*args)
            replay_plan = tuple(replay)
        except Exception as e:
            raise UnsupportedGraph4("cannot refresh the Q64 Graph4 plan") from e
        if replay_plan != candidate:
            raise UnsupportedGraph4("Q64 replay plan differs from capture")
        return replay

    wrapper._cached_module = types.SimpleNamespace(
        plan=refresh_plan, paged_run=module.paged_run, ragged_run=module.ragged_run
    )
    wrapper._plan_info = plan
    wrapper._sglang_use_uniform_q_len = True
