"""Config-time override declarations for glm_loop."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view


@_register_for("GlmLoopForConditionalGeneration")
def _glm_loop_overrides(server_args: Any, hf_config: Any) -> dict:
    """Default a repeated loop onto a route its dual-bank read runs on.

    The generic DSA defaults pair an fp8 KV cache with mixed backends on
    Blackwell; a later cycle's two-bank merge runs on flashmla_sparse with a
    bf16 cache, or on trtllm with either. An explicit fp8 KV cache defaults the
    backends to trtllm. The window sub-pool of the hybrid SWA layout is sized at
    0.1 of the full one. Explicit values are left alone;
    ``glm_loop_hook`` rejects unsupported ones.
    """
    from sglang.srt.configs.glm_loop import glm_loop_window_slots, is_glm_loop_config

    cfg = resolving_view(server_args)
    if not is_glm_loop_config(hf_config) or cfg.encoder_only:
        return {}
    if hf_config.text_config.loop_cycles <= 1:
        return {}
    backend = "trtllm" if cfg.kv_cache_dtype == "fp8_e4m3" else "flashmla_sparse"
    overrides = {
        name: backend
        for name in ("dsa_prefill_backend", "dsa_decode_backend")
        if getattr(cfg, name) is None
    }
    if cfg.kv_cache_dtype == "auto":
        overrides["kv_cache_dtype"] = "bfloat16"
    if (
        glm_loop_window_slots(hf_config) is not None
        and not cfg.disable_hybrid_swa_memory
        and cfg.swa_full_tokens_ratio is None
    ):
        # A window slot holds about a window plus a page per running request
        # and per cached prefix tail, far below a full slot; 0.1 is what the
        # reference deployment of this layout uses.
        overrides["swa_full_tokens_ratio"] = 0.1
    return overrides
