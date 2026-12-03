from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def apply_glm_loop_autotune_skips(server_args: ServerArgs, hf_config) -> None:
    from sglang.srt.configs.glm_loop import is_glm_loop_config

    if not is_glm_loop_config(hf_config):
        return
    cfg = resolving_view(server_args)
    # TRTLLM MLA has one tactic; synthetic LSE buckets can exceed its workspace.
    declare_resolution(
        server_args,
        "apply_glm_loop_autotune_skips",
        flashinfer_autotune_skip_ops=sorted(
            set(cfg.flashinfer_autotune_skip_ops or ()) | {"trtllm_batch_decode_mla"}
        ),
    )


def validate_glm_loop_server_args(server_args: ServerArgs, hf_config) -> None:
    """Reject deployments the expanded-slot layout does not serve.

    Each rejection names a mechanism the loop region breaks, not a preference:
    the cycles share one set of parameters, and a later cycle's attention
    reads two cache banks of the same batch.
    """
    from sglang.srt.configs.glm_loop import is_glm_loop_config

    if not is_glm_loop_config(hf_config):
        return
    text_config = getattr(hf_config, "text_config", hf_config)
    cfg = resolving_view(server_args)
    # An encoder-only server runs the vision tower alone; the loop region and
    # its attention backends never execute there.
    if cfg.encoder_only:
        return

    def reject(flag: str, value, requirement: str):
        raise ValueError(f"GLM LoopLM does not support {flag}={value!r}; {requirement}")

    if cfg.pp_size != 1:
        reject(
            "--pipeline-parallel-size",
            cfg.pp_size,
            "a pipeline stage boundary inside the loop region would split the "
            "damp blend from the cycle it commits",
        )
    if cfg.enable_two_batch_overlap:
        reject(
            "--enable-two-batch-overlap",
            True,
            "two interleaved micro-batches would share one loop pass's "
            "cycle-0 Top-K and damp state",
        )
    _validate_prefill_cp(cfg, reject)
    if cfg.dcp_size > 1:
        reject(
            "--dcp-size",
            cfg.dcp_size,
            "the dual-bank read requires both KV banks on the same attention rank",
        )
    if cfg.cpu_offload_gb > 0:
        reject(
            "--cpu-offload-gb",
            cfg.cpu_offload_gb,
            "an alias slot holds the cycle-0 storage, so offloading it would "
            "move the same weights twice",
        )
    if cfg.enable_aiter_allreduce_fusion:
        reject(
            "--enable-aiter-allreduce-fusion",
            True,
            "the fused allreduce + norm path is not validated on ROCm for the "
            "loop region's boundaries",
        )

    if text_config.loop_cycles <= 1:
        return
    _validate_hybrid_swa(cfg, hf_config, reject)
    if cfg.enable_hisparse and cfg.disable_hybrid_swa_memory:
        reject(
            "--disable-hybrid-swa-memory",
            True,
            "with --enable-hisparse a later cycle's own KV must stay in the "
            "device-resident window sub-pool; a HiSparse buffer holds only the "
            "Top-K rows, not the current bank's window",
        )
    if cfg.speculative_eagle_topk not in (None, 1):
        reject(
            "--speculative-eagle-topk",
            cfg.speculative_eagle_topk,
            "the current-cycle window supports a linear draft chain",
        )
    if cfg.attention_backend != "dsa":
        reject(
            "--attention-backend",
            cfg.attention_backend,
            "the loop slots run DSA sparse attention",
        )
    two_bank_backends = ("flashmla_sparse", "trtllm", "prims_ts")
    for flag, backend, allowed in (
        ("--dsa-prefill-backend", cfg.dsa_prefill_backend, two_bank_backends),
        (
            "--dsa-decode-backend",
            cfg.dsa_decode_backend,
            (*two_bank_backends, "flashmla_kv"),
        ),
    ):
        if backend not in allowed:
            reject(
                flag,
                backend,
                "a later cycle merges two sparse banks, which is implemented "
                "for flashmla_sparse, trtllm and prims_ts, and for flashmla_kv "
                "at decode",
            )
    backends = {cfg.dsa_prefill_backend, cfg.dsa_decode_backend}
    fp8 = cfg.kv_cache_dtype == "fp8_e4m3"
    fp8_on_raw = fp8 and backends <= {"trtllm", "prims_ts"}
    # flashmla_kv decodes the tile-scaled rows a flashmla_sparse prefill stores.
    fp8_packed = (
        fp8
        and cfg.dsa_prefill_backend == "flashmla_sparse"
        and cfg.dsa_decode_backend in ("flashmla_sparse", "flashmla_kv")
    )
    if cfg.kv_cache_dtype not in ("bf16", "bfloat16") and not (
        fp8_on_raw or fp8_packed
    ):
        reject(
            "--kv-cache-dtype",
            cfg.kv_cache_dtype,
            "the dual-bank read takes bf16, or fp8_e4m3 with both "
            "--dsa-prefill-backend and --dsa-decode-backend on one row layout: "
            "trtllm and prims_ts read unscaled fp8 rows, flashmla_sparse and "
            "a flashmla_kv decode the tile-scaled rows, and the two layouts "
            "cannot share a pool",
        )
    if cfg.dsa_decode_backend == "flashmla_kv" and not fp8_packed:
        reject(
            "--dsa-decode-backend",
            cfg.dsa_decode_backend,
            "flashmla_kv reads the tile-scaled fp8 rows in place: pass "
            "--kv-cache-dtype fp8_e4m3 with --dsa-prefill-backend flashmla_sparse",
        )
    if fp8_packed:
        _validate_packed_fp8(cfg, reject)


def _validate_packed_fp8(cfg, reject) -> None:
    """The tile-scaled fp8 rows flashmla_sparse dequantizes are read on the
    static pool of one server; the paths that move or re-address rows are not
    wired to them."""
    for flag, value, requirement in (
        (
            "--enable-prefill-cp",
            cfg.enable_prefill_cp,
            "a CP rank's ragged rows are not the batch's, which the "
            "dequantized banks index",
        ),
        (
            "--enable-unified-memory",
            cfg.enable_unified_memory,
            "the dequantized banks index the static pool's token ids",
        ),
        (
            "--enable-hisparse",
            cfg.enable_hisparse,
            "a HiSparse buffer row is addressed through its own translation",
        ),
        (
            "--disaggregation-mode",
            None if cfg.disaggregation_mode == "null" else cfg.disaggregation_mode,
            "KV transfer is not validated for the tile-scaled fp8 window rows",
        ),
    ):
        if value:
            reject(
                flag,
                value,
                f"with --kv-cache-dtype fp8_e4m3 on flashmla_sparse: {requirement}",
            )


def _validate_prefill_cp(cfg, reject) -> None:
    """Prefill CP runs a later cycle's two banks on each rank's interleaved
    query rows, over KV every rank stores whole."""
    if not cfg.enable_prefill_cp:
        if cfg.attn_cp_size > 1:
            reject(
                "--attn-cp-size",
                cfg.attn_cp_size,
                "context parallelism runs prefill only; pass --enable-prefill-cp "
                "--cp-strategy interleave",
            )
        return
    if cfg.cp_strategy != "interleave":
        reject(
            "--cp-strategy",
            cfg.cp_strategy,
            "DSA prefill CP runs the interleave strategy",
        )
    for flag, value in (
        ("--enable-dsa-cache-layer-split", cfg.enable_dsa_cache_layer_split),
        ("--enable-kv-cache-sharding", cfg.enable_kv_cache_sharding),
        ("--cp-kv-layout", cfg.cp_kv_layout),
    ):
        if value:
            reject(
                flag,
                value,
                "a later cycle reads both the cycle-0 slot's and its own KV "
                "layer on each CP rank, so every rank keeps every layer whole",
            )


def _validate_hybrid_swa(cfg, hf_config, reject) -> None:
    """The hybrid SWA layout runs on the static SWA pool, or on the unified
    arena with a sparse route that can address its entry layout; reject the
    deployments it is not validated with."""
    from sglang.srt.configs.glm_loop import glm_loop_window_slots

    if glm_loop_window_slots(hf_config) is None or cfg.disable_hybrid_swa_memory:
        return
    if cfg.enable_unified_memory and {
        cfg.dsa_prefill_backend,
        cfg.dsa_decode_backend,
    } != {"trtllm"}:
        # The arena keeps every layer of a token in one entry, so a layer's KV
        # rows are strided by the entry. trtllm-gen addresses the cache by row
        # from the base pointer, so the stride rides in the sparse index
        # (test/manual/kernels/attention/check_trtllm_sparse_mla_rows.py); the
        # other routes are neither measured nor wired for that layout.
        reject(
            "--dsa-prefill-backend/--dsa-decode-backend",
            (cfg.dsa_prefill_backend, cfg.dsa_decode_backend),
            "--enable-unified-memory strides a layer's KV rows by the whole "
            "token entry; only trtllm is measured to address that layout. "
            "Pass it for both, or drop --enable-unified-memory",
        )
