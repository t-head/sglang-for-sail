"""Embedding kernels."""

from sglang.kernels.registry import register_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
)

register_kernel(
    KernelSpec(
        op="embeddings.vocab_parallel_embedding",
        backend=KernelBackend.TRITON,
        target=(
            "sglang.kernels.ops.embeddings.vocab_parallel_embedding:"
            "vocab_parallel_embedding"
        ),
    )
)

register_kernel(
    KernelSpec(
        op="embeddings.engram_gather",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.embeddings.engram_gather:engram_gather",
    )
)

register_kernel(
    KernelSpec(
        op="embeddings.engram_rows_to_token_major",
        backend=KernelBackend.TRITON,
        target=(
            "sglang.kernels.ops.embeddings.engram_gather:engram_rows_to_token_major"
        ),
    )
)

register_kernel(
    KernelSpec(
        op="embeddings.engram_hash_ids",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.embeddings.engram_hash:engram_hash_ids",
    )
)

register_kernel(
    KernelSpec(
        op="embeddings.engram_hash_ids_and_commit",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.embeddings.engram_hash:engram_hash_ids_and_commit",
    )
)

register_kernel(
    KernelSpec(
        op="embeddings.engram_commit_history",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.embeddings.engram_hash:engram_commit_history",
    )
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
register_kernel(
    KernelSpec(
        op="embeddings.fused_qwen4_ngram_hash",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.embeddings.qwen4_ngram:fused_qwen4_ngram_hash",
        capabilities=CUDA_ONLY,
    )
)
