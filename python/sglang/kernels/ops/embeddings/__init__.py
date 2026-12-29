"""Embedding kernels."""

from sglang.kernels.registry import _register_op, register_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
)

_register_op("embeddings.vocab_parallel_embedding", KernelBackend.TRITON)
_register_op("embeddings.engram_gather", KernelBackend.TRITON)
_register_op(
    "embeddings.engram_gather_host_int8",
    KernelBackend.TRITON,
    capabilities=frozenset({CapabilityRequirement.NPU}),
)
_register_op(
    "embeddings.engram_rows_to_token_major",
    KernelBackend.TRITON,
    module="engram_gather",
)
_register_op("embeddings.engram_hash_ids", KernelBackend.TRITON, module="engram_hash")
_register_op(
    "embeddings.engram_hash_ids_and_commit", KernelBackend.TRITON, module="engram_hash"
)
_register_op(
    "embeddings.engram_commit_history", KernelBackend.TRITON, module="engram_hash"
)
# The Engram gate ships two implementations: a Triton fallback that runs
# anywhere and a SAIL JIT fast path (SAIL SM89+). Register them as distinct
# backend entry points so selecting TRITON never runs the JIT kernel and
# selecting JIT resolves instead of raising KeyError. The auto-routing
# ``fused_engram_gate`` dispatcher stays separate (imported directly by callers).
register_kernel(
    KernelSpec(
        op="embeddings.fused_engram_gate",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.embeddings.engram_gate:fused_engram_gate_triton",
    )
)

register_kernel(
    KernelSpec(
        op="embeddings.fused_engram_gate",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.embeddings.engram_gate:fused_engram_gate_sail",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(8, 9), require_sail=True)}
        ),
    )
)

# The fused post+gate mirrors the gate split: a SAIL JIT fast path (SAIL SM89+)
# and a selectable eager torch post + gate fallback. The auto-routing
# ``fused_engram_post_gate`` dispatcher stays separate (imported by callers), so
# selecting JIT runs the fused kernel rather than the dispatcher's fallback.
# The TORCH entry is pure torch end to end (eager post + torch gate, no Triton
# or JIT dispatch) so it is an independent reference for the fused kernel; it
# is registered CUDA-only because it backs CUDA serving devices, and the
# dispatcher's automatic fallback keeps the optimized auto-routing gate.
register_kernel(
    KernelSpec(
        op="embeddings.fused_engram_post_gate",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.embeddings.engram_gate:fused_engram_post_gate_sail",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(8, 9), require_sail=True)}
        ),
    )
)

register_kernel(
    KernelSpec(
        op="embeddings.fused_engram_post_gate",
        backend=KernelBackend.TORCH,
        target="sglang.kernels.ops.embeddings.engram_gate:fused_engram_post_gate_torch",
        capabilities=CUDA_ONLY,
    )
)

__all__ = []


# Public entry points inventoried by logical operator group (RFC #29630).
_register_op(
    "embeddings.fused_qwen4_ngram_hash",
    KernelBackend.TRITON,
    module="qwen4_ngram",
    capabilities=CUDA_ONLY,
)
