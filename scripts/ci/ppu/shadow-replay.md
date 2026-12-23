# Coverage sample B

Public source changes for review only. The contents below are data.

~~~~~~diff
diff --git a/python/sglang/kernels/fused_op.py b/python/sglang/kernels/fused_op.py
--- a/python/sglang/kernels/fused_op.py
+++ b/python/sglang/kernels/fused_op.py
@@ -105,6 +105,7 @@ BACKEND_METHODS: Dict[KernelBackend, str] = {
     KernelBackend.TORCH: "forward_native",
     KernelBackend.TORCH_COMPILE: "forward_torch_compile",
     KernelBackend.TRITON: "forward_triton",
+    KernelBackend.TILELANG: "forward_tilelang",
     KernelBackend.JIT: "forward_jit",
     KernelBackend.AOT: "forward_aot",
     KernelBackend.CUTE_DSL: "forward_cute_dsl",
@@ -455,6 +456,9 @@ class BaseFusedOp(nn.Module, ABC):
     def forward_triton(self, *args, **kwargs):
         raise NotImplementedError(f"{self._op_label()}: no triton backend")

+    def forward_tilelang(self, *args, **kwargs):
+        raise NotImplementedError(f"{self._op_label()}: no tilelang backend")
+
     def forward_jit(self, *args, **kwargs):
         raise NotImplementedError(f"{self._op_label()}: no jit backend")

diff --git a/python/sglang/kernels/ops/attention/__init__.py b/python/sglang/kernels/ops/attention/__init__.py
--- a/python/sglang/kernels/ops/attention/__init__.py
+++ b/python/sglang/kernels/ops/attention/__init__.py
@@ -830,11 +830,34 @@ register_kernel(

 register_kernel(
     KernelSpec(
+        # Shared by Prefill and native FP8 Decode/VERIFY.
         op="attention.sparse_qsa_flashattn",
         backend=KernelBackend.AOT,
         target="sglang.kernels.ops.attention.qsa_flashattn:sparse_qsa_flashattn",
         capabilities=frozenset(
-            {CapabilityRequirement.cuda(min_sm=(8, 9), max_sm=(8, 9))}
+            {
+                CapabilityRequirement.cuda(
+                    min_sm=(8, 9), max_sm=(8, 9), name_contains="ZW"
+                )
+            }
+        ),
+    )
+)
+
+register_kernel(
+    KernelSpec(
+        op="attention.qsa_fp8_grouped_mqa_decode",
+        backend=KernelBackend.TILELANG,
+        target=(
+            "sglang.kernels.ops.attention.qsa_fp8_grouped_mqa:"
+            "qsa_fp8_grouped_mqa_decode"
+        ),
+        capabilities=frozenset(
+            {
+                CapabilityRequirement.cuda(
+                    min_sm=(8, 9), max_sm=(8, 9), name_contains="ZW"
+                )
+            }
         ),
     )
 )
diff --git a/python/sglang/kernels/ops/attention/qsa_flashattn.py b/python/sglang/kernels/ops/attention/qsa_flashattn.py
--- a/python/sglang/kernels/ops/attention/qsa_flashattn.py
+++ b/python/sglang/kernels/ops/attention/qsa_flashattn.py
@@ -3,7 +3,7 @@ import triton
 import triton.language as tl


-@triton.jit(do_not_specialize=["CONTEXT", "CACHE_ROWS"])
+@triton.jit(do_not_specialize=["CONTEXT", "TABLE_STRIDE", "CACHE_ROWS"])
 def _prepare_qsa(
     Q,
     Indices,
@@ -17,14 +17,16 @@ def _prepare_qsa(
     QWIDTH: tl.constexpr,
     WIDTH: tl.constexpr,
     CONTEXT,
+    TABLE_STRIDE,
     CACHE_ROWS,
     MAPPED: tl.constexpr,
-    FP8: tl.constexpr,
+    LIVE_TABLE: tl.constexpr,
+    CAST_Q: tl.constexpr,
     QBLOCK: tl.constexpr,
     IBLOCK: tl.constexpr,
 ):
     row = tl.program_id(0).to(tl.int64)
-    if FP8:
+    if CAST_Q:
         d = tl.arange(0, QBLOCK)
         q = tl.load(Q + row * QWIDTH + d, d < QWIDTH, other=0)
         tl.store(
@@ -37,16 +39,77 @@ def _prepare_qsa(
     valid = (col < WIDTH) & (idx >= 0)
     if MAPPED:
         batch = tl.load(RowBatch + row)
-        req = tl.load(ReqIds + batch).to(tl.int64)
+        if LIVE_TABLE:
+            table_row = tl.load(ReqIds + batch).to(tl.int64)
+        else:
+            table_row = batch.to(tl.int64)
         length = tl.load(SeqLens + batch)
         valid &= (idx < length) & (idx < CONTEXT)
-        idx = tl.load(Table + req * CONTEXT + tl.maximum(idx, 0), valid, other=-1)
+        idx = tl.load(
+            Table + table_row * TABLE_STRIDE + tl.maximum(idx, 0), valid, other=-1
+        )
     valid &= (idx >= 0) & (idx < CACHE_ROWS)
     dest = tl.maximum(tl.cumsum(valid.to(tl.int32)) - 1, 0)
     tl.store(Slots + row * WIDTH + dest, idx, valid)
     tl.store(Counts + row, tl.sum(valid.to(tl.int32)))


+@triton.jit
+def _quantize_fa3_fp8_query(
+    q,
+    out,
+    descale,
+    kv_descale,
+    row_stride: tl.constexpr,
+    head_stride: tl.constexpr,
+    dim_stride: tl.constexpr,
+    KV_HEADS: tl.constexpr,
+    GROUP: tl.constexpr,
+    DIM: tl.constexpr,
+    BLOCK: tl.constexpr,
+):
+    row = tl.program_id(0)
+    kv_head = tl.program_id(1)
+    lane = tl.arange(0, BLOCK)
+    head = kv_head * GROUP + lane // DIM
+    values = tl.load(
+        q + row * row_stride + head * head_stride + (lane % DIM) * dim_stride,
+        lane < GROUP * DIM,
+        other=0,
+    ).to(tl.float32)
+    scale = tl.maximum(tl.max(tl.abs(values), 0) / 448.0, 1e-12)
+    quantized = tl.minimum(tl.maximum(values / scale, -448.0), 448.0)
+    tl.store(
+        out + (row * KV_HEADS + kv_head) * GROUP * DIM + lane,
+        quantized,
+        lane < GROUP * DIM,
+    )
+    scale_offset = row * KV_HEADS + kv_head
+    tl.store(descale + scale_offset, scale)
+    tl.store(kv_descale + scale_offset, 1.0)
+
+
+def quantize_fa3_query(q, kv_heads):
+    """Use a descale per query token and KV head, shared by its GQA group."""
+    rows, heads, dim = q.shape
+    group = heads // kv_heads
+    q8 = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
+    descale = torch.empty((rows, kv_heads), dtype=torch.float32, device=q.device)
+    kv_descale = torch.empty_like(descale)
+    _quantize_fa3_fp8_query[(rows, kv_heads)](
+        q,
+        q8,
+        descale,
+        kv_descale,
+        *q.stride(),
+        kv_heads,
+        group,
+        dim,
+        triton.next_power_of_2(group * dim),
+    )
+    return q8, descale, kv_descale
+
+
 def qsa_flashattn_supported(q, k_cache, v_cache, kv_head_base=-1):
     if q.ndim != 3 or k_cache.ndim != 3 or v_cache.shape != k_cache.shape:
         return False
@@ -82,19 +145,23 @@ def sparse_qsa_flashattn(
     req_indices=None,
     seq_lens=None,
     flash_attn_with_kvcache=None,
+    cu_seqlens_q=None,
+    dynamic_q_scale: bool = False,
 ):
     """Run sparse attention with a QSA-enabled SAIL FlashAttention build.

     Q is BF16 [rows, q_heads, 256]. K/V are contiguous [slots, kv_heads, 256]
     on the same device, with matching BF16 or E4M3FN dtype and slots divisible
     by 64. Q heads divide evenly into at most 32 query heads per KV head.
-    With FP8 K/V, Q is rounded to E4M3FN and Q/K/V use unit scales.
+    With FP8 K/V, Q is rounded to E4M3FN. Q uses unit scale by default or
+    a per-token, per-KV-head scale when dynamic_q_scale is enabled.
+    K/V use unit scales in both cases.

     The indexer supplies causal selections. Indices are physical slots unless
-    all four logical request-mapping tensors are supplied. The adapter compacts
-    valid slots at the front of each query row, preserving their order, and
-    passes the valid count for each one-token sequence to FlashAttention.
-    Mapping tensors stay live during CUDA graph replay.
+    req_to_token, row_to_batch and seq_lens are supplied. Without req_indices,
+    req_to_token is the eager slot table indexed by batch row. With req_indices,
+    batch rows map to request IDs in the live slot table for CUDA graph replay.
+    Valid slots are compacted in order for each one-token sequence.
     """
     if flash_attn_with_kvcache is None:
         from flash_attn_interface import flash_attn_with_kvcache
@@ -111,22 +178,33 @@ def sparse_qsa_flashattn(
         )
     mapping = (req_to_token, row_to_batch, req_indices, seq_lens)
     mapped = req_to_token is not None
-    if any(x is not None for x in mapping) != all(x is not None for x in mapping):
-        raise ValueError("Logical QSA addressing requires all four mapping tensors")
+    if (row_to_batch is not None) != mapped or (seq_lens is not None) != mapped:
+        raise ValueError(
+            "Logical QSA addressing requires a slot table, rows and lengths"
+        )
+    if req_indices is not None and not mapped:
+        raise ValueError("QSA request IDs require a slot table")
     if mapped and (
         req_to_token.ndim != 2
-        or not req_to_token.is_contiguous()
-        or any(x.ndim != 1 or not x.is_contiguous() for x in mapping[1:])
-        or any(x.device != q.device for x in mapping)
+        or req_to_token.stride(1) != 1
+        or any(
+            x is not None and (x.ndim != 1 or not x.is_contiguous())
+            for x in mapping[1:]
+        )
+        or any(x is not None and x.device != q.device for x in mapping)
         or row_to_batch.numel() < rows
     ):
-        raise ValueError("Invalid live QSA request mapping")
+        raise ValueError("Invalid QSA slot mapping")
     if rows == 0 or indices.shape[1] == 0:
         return torch.zeros_like(q)
-    q, indices = q.contiguous(), indices.contiguous()
+    indices = indices.contiguous()
     width = indices.shape[1]
     fp8 = k_cache.dtype == torch.float8_e4m3fn
-    query = torch.empty_like(q, dtype=torch.float8_e4m3fn) if fp8 else q
+    dynamic_q_scale = fp8 and dynamic_q_scale
+    cast_q = fp8 and not dynamic_q_scale
+    if not dynamic_q_scale:
+        q = q.contiguous()
+    query = torch.empty_like(q, dtype=torch.float8_e4m3fn) if cast_q else q
     slots = torch.empty_like(indices, dtype=torch.int32)
     counts = torch.empty(rows, device=q.device, dtype=torch.int32)
     _prepare_qsa[(rows,)](
@@ -139,26 +217,31 @@ def sparse_qsa_flashattn(
         heads * dim,
         width,
         req_to_token.shape[1] if mapped else 0,
+        req_to_token.stride(0) if mapped else 0,
         k_cache.shape[0],
         mapped,
-        fp8,
+        req_indices is not None,
+        cast_q,
         triton.next_power_of_2(heads * dim),
         triton.next_power_of_2(width),
         num_warps=4,
     )
-    cu = torch.arange(rows + 1, device=q.device, dtype=torch.int32)
-    scales = (
-        torch.ones((rows, kv_heads), device=q.device, dtype=torch.float32)
-        if fp8
-        else None
-    )
+    if cu_seqlens_q is None:
+        cu_seqlens_q = torch.arange(rows + 1, device=q.device, dtype=torch.int32)
+    q_descale = kv_descale = None
+    if dynamic_q_scale:
+        query, q_descale, kv_descale = quantize_fa3_query(q, kv_heads)
+    elif cast_q:
+        q_descale = kv_descale = torch.ones(
+            (rows, kv_heads), device=q.device, dtype=torch.float32
+        )
     return flash_attn_with_kvcache(
         query,
         k_cache.view(-1, 64, kv_heads, dim),
         v_cache.view(-1, 64, kv_heads, dim),
         cache_seqlens=counts,
         page_table=slots[:, None, :],
-        cu_seqlens_q=cu,
+        cu_seqlens_q=cu_seqlens_q,
         max_seqlen_q=1,
         max_seqlen_k=width,
         softmax_scale=softmax_scale if softmax_scale is not None else dim**-0.5,
@@ -166,7 +249,7 @@ def sparse_qsa_flashattn(
         num_splits=0,
         pack_gqa=True,
         qsa_allow_aiu=False,
-        q_descale=scales,
-        k_descale=scales,
-        v_descale=scales,
+        q_descale=q_descale,
+        k_descale=kv_descale,
+        v_descale=kv_descale,
     )
diff --git a/python/sglang/kernels/ops/attention/qsa_fp8_grouped_mqa.py b/python/sglang/kernels/ops/attention/qsa_fp8_grouped_mqa.py
new file mode 100644
--- /dev/null
+++ b/python/sglang/kernels/ops/attention/qsa_fp8_grouped_mqa.py
@@ -0,0 +1,206 @@
+"""Sail FP8 grouped MQA scoring for paged speculative verification."""
+
+import math
+
+import tilelang
+import torch
+from tilelang import language as T
+
+from sglang.srt.layers.attention.qsa.config import qsa_native_fp8_mqa_supported
+from sglang.srt.utils.device import is_sail
+
+_is_sail = is_sail()
+
+
+@tilelang.jit(
+    pass_configs={
+        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
+        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
+        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
+    }
+)
+def _qsa_mqa_kernel(
+    heads: int,
+    physical_heads: int,
+    head_dim: int,
+    queries: int,
+    block_keys: int = 64,
+    page_size: int = 16,
+    key_splits: int = 64,
+    threads: int = 128,
+    min_scored_len: int = 0,
+):
+    dtype = "float8_e4m3fn"
+    qpad = 1 << (queries - 1).bit_length()
+    head_multiple = max(1, 16 // qpad)
+    hpad = (heads + head_multiple - 1) // head_multiple * head_multiple
+    groups = T.dynamic("groups")
+    keys = T.dynamic("keys")
+    max_pages = T.dynamic("max_pages")
+    output_keys = T.dynamic("output_keys")
+    rows = groups * queries
+    q_shape = [rows, physical_heads, head_dim]
+    k_shape = [keys, page_size, 1, head_dim]
+
+    @T.macro
+    def score_and_store(
+        qs: T.Buffer([qpad * hpad, head_dim], dtype),
+        ks: T.Buffer([block_keys, head_dim], dtype),
+        scores: T.Buffer([block_keys, qpad * hpad], T.float32),
+        reduced: T.Buffer([block_keys, qpad], T.float32),
+        ends: T.Buffer([rows], T.int32),
+        out: T.Buffer([rows, output_keys], T.float32),
+        row_base: T.int32,
+        column_base: T.int32,
+        scale: T.float32,
+    ):
+        T.gemm(
+            ks,
+            qs,
+            scores,
+            transpose_B=True,
+            clear_accum=True,
+            policy=T.GemmWarpPolicy.FullCol,
+        )
+        for ki, qhi in T.Parallel(block_keys, qpad * hpad):
+            scores[ki, qhi] = T.max(scores[ki, qhi], 0.0)
+        view = T.reshape(scores, [block_keys, qpad, hpad])
+        T.reduce_sum(view, reduced, dim=2, clear=True)
+        for qi, ki in T.Parallel(qpad, block_keys):
+            if qi < queries:
+                if (
+                    ends[row_base + qi] > min_scored_len
+                    and column_base + ki < ends[row_base + qi]
+                    and column_base + ki < output_keys
+                ):
+                    out[row_base + qi, column_base + ki] = reduced[ki, qi] / scale
+
+    @T.prim_func
+    def kernel(
+        Q: T.Tensor(q_shape, dtype),
+        K: T.Tensor(k_shape, dtype),
+        Table: T.Tensor([rows, max_pages], T.int32),
+        Ends: T.Tensor([rows], T.int32),
+        Out: T.Tensor([rows, output_keys], T.float32),
+        Scale: T.float32,
+    ):
+        with T.Kernel(groups, key_splits, threads=threads) as (bx, sx):
+            qs = T.alloc_shared([qpad * hpad, head_dim], dtype)
+            ks = T.alloc_shared([block_keys, head_dim], dtype)
+            scores = T.alloc_fragment([block_keys, qpad * hpad], T.float32)
+            reduced = T.alloc_fragment([block_keys, qpad], T.float32)
+            base = bx * queries
+            T.clear(qs)
+            for qi in range(queries):
+                T.copy(Q[base + qi, :heads, :], qs[qi * hpad : qi * hpad + heads, :])
+            max_len = T.alloc_var(T.int32)
+            page_row = T.alloc_var(T.int32)
+            max_len = 0
+            page_row = base
+            for qi in T.serial(queries):
+                if Ends[base + qi] > max_len:
+                    max_len = Ends[base + qi]
+                    page_row = base + qi
+            end = T.min(max_len, output_keys)
+            count = T.if_then_else(end > min_scored_len, T.ceildiv(end, block_keys), 0)
+            for step in T.serial(T.ceildiv(T.max(count - sx, 0), key_splits)):
+                block = sx + step * key_splits
+                if block * block_keys < end:
+                    for sp in range(block_keys // page_size):
+                        if block * block_keys + sp * page_size < end:
+                            T.copy(
+                                K[
+                                    Table[
+                                        page_row, block * (block_keys // page_size) + sp
+                                    ],
+                                    :,
+                                    0,
+                                    :,
+                                ],
+                                ks[sp * page_size : (sp + 1) * page_size, :],
+                            )
+                    score_and_store(
+                        qs,
+                        ks,
+                        scores,
+                        reduced,
+                        Ends,
+                        Out,
+                        base,
+                        block * block_keys,
+                        Scale,
+                    )
+
+    return kernel.with_attr("global_symbol", "qsa_mqa")
+
+
+def qsa_fp8_grouped_mqa_supported(
+    q, k_cache, page_table, context_lens, *, num_query_heads, num_queries_per_request
+):
+    return (
+        _is_sail
+        and q.is_cuda
+        and qsa_native_fp8_mqa_supported()
+        and q.ndim == 3
+        and q.shape[0] > 0
+        and q.shape[2] == 128
+        and num_queries_per_request in (3, 4)
+        and q.shape[0] % num_queries_per_request == 0
+        and num_query_heads in (1, 2, 4, 8)
+        and num_query_heads <= q.shape[1]
+        and k_cache.ndim == 4
+        and k_cache.shape[1] in (8, 16, 32, 64)
+        and k_cache.shape[2:] == (1, 128)
+        and q.dtype == k_cache.dtype == torch.float8_e4m3fn
+        and page_table.ndim == 2
+        and page_table.shape[0] == q.shape[0]
+        and context_lens.shape == (q.shape[0],)
+        and page_table.dtype == context_lens.dtype == torch.int32
+        and q.device == k_cache.device == page_table.device == context_lens.device
+        and all(t.is_contiguous() for t in (q, k_cache, page_table, context_lens))
+    )
+
+
+def qsa_fp8_grouped_mqa_decode(
+    *,
+    q,
+    k_cache,
+    page_table,
+    context_lens,
+    max_model_len,
+    num_query_heads,
+    num_queries_per_request,
+    min_scored_len=0,
+):
+    """Score ordered queries from one request with one shared K scan.
+
+    Each query retains its own causal length, head reduction, and output row.
+    The producer must guarantee same-request contiguous groups with a shared
+    page-table prefix. The longest row supplies the page table.
+    Set min_scored_len only for a top-k that skips scores for short rows.
+    """
+    if not qsa_fp8_grouped_mqa_supported(
+        q,
+        k_cache,
+        page_table,
+        context_lens,
+        num_query_heads=num_query_heads,
+        num_queries_per_request=num_queries_per_request,
+    ):
+        raise ValueError("unsupported grouped QSA scoring inputs")
+    shape = (q.shape[0], max_model_len)
+    if min_scored_len > 0:
+        out = torch.empty(shape, device=q.device, dtype=torch.float32)
+    else:
+        out = torch.full(shape, -float("inf"), device=q.device, dtype=torch.float32)
+    if not max_model_len:
+        return out
+    _qsa_mqa_kernel(
+        heads=num_query_heads,
+        physical_heads=q.shape[1],
+        head_dim=q.shape[2],
+        queries=num_queries_per_request,
+        page_size=k_cache.shape[1],
+        min_scored_len=min_scored_len,
+    )(q, k_cache, page_table, context_lens, out, math.sqrt(q.shape[-1]))
+    return out
diff --git a/python/sglang/kernels/ops/gemm/__init__.py b/python/sglang/kernels/ops/gemm/__init__.py
--- a/python/sglang/kernels/ops/gemm/__init__.py
+++ b/python/sglang/kernels/ops/gemm/__init__.py
@@ -510,6 +510,20 @@ register_kernel(
         capabilities=CUDA_ONLY,
     )
 )
+register_kernel(
+    KernelSpec(
+        op="gemm.run_gated_hc",
+        backend=KernelBackend.TRITON,
+        target="sglang.kernels.ops.gemm.hc_gated_mega:run_gated_hc",
+        capabilities=frozenset(
+            {
+                CapabilityRequirement.cuda(
+                    min_sm=(8, 9), max_sm=(8, 9), name_contains="ZW", sm_count=39
+                )
+            }
+        ),
+    )
+)
 register_kernel(
     KernelSpec(
         op="gemm.w8a8_block_fp8_matmul_triton",
diff --git a/python/sglang/kernels/ops/gemm/hc_gated_mega.py b/python/sglang/kernels/ops/gemm/hc_gated_mega.py
new file mode 100644
--- /dev/null
+++ b/python/sglang/kernels/ops/gemm/hc_gated_mega.py
@@ -0,0 +1,522 @@
+"""PPU single-launch combine/RMS, down/gate, split-K reduction and mix-up."""
+
+import logging
+from functools import lru_cache
+
+import torch
+import triton
+import triton.language as tl
+from triton.language.extra import libdevice
+
+logger = logging.getLogger(__name__)
+
+# A capture-time fallback is otherwise silent: the graph simply contains the
+# split-kernel path instead. Log once per (reason, row count).
+_fallback_logged: set = set()
+
+
+@lru_cache(maxsize=1)
+def _log_fused_gated_hc_once() -> None:
+    logger.info("Fused Gated HC active (Triton single-launch).")
+
+
+def _log_capture_fallback(reason: str, rows: int) -> None:
+    key = (reason, rows)
+    if key in _fallback_logged:
+        return
+    _fallback_logged.add(key)
+    logger.warning(
+        "gated-HC mega kernel unavailable during CUDA graph capture (%s, rows=%d); "
+        "falling back to the split-kernel path for this shape",
+        reason,
+        rows,
+    )
+
+
+@triton.jit
+def _mega_wait(counter, ready, end):
+    while ready != end:
+        ready = tl.atomic_add(counter, 0, sem="acquire", scope="gpu").to(tl.uint32)
+
+
+@triton.jit
+def _down(
+    X,
+    WD,
+    WG,
+    P,
+    A,
+    G,
+    S,
+    logical,
+    ticket,
+    epoch,
+    M: tl.constexpr,
+    BM: tl.constexpr,
+    SK: tl.constexpr,
+    DEPTH: tl.constexpr,
+    STATE_STRIDE: tl.constexpr,
+):
+    tile = logical % 6
+    split = logical // 6
+    chunk: tl.constexpr = 10240 // SK
+    row = tl.arange(0, BM)
+    k = tl.arange(0, 64)
+    n = tl.arange(0, 64)
+    valid_n = tile * 64 + n < 324
+    xp = X + row[:, None] * 10240 + split * chunk + k[None, :]
+    columns = tl.where(tile < 5, tile * 64 + n, n)
+    weight = (
+        tl.where(tile < 5, WD, WG)
+        + columns[None, :] * 10240
+        + split * chunk
+        + k[:, None]
+    )
+    _mega_wait(S, ticket, epoch)
+    acc = tl.zeros((BM, 64), tl.float32)
+    for step in tl.range(chunk // 64, num_stages=DEPTH):
+        if M == BM:
+            block = tl.make_block_ptr(
+                X,
+                (BM, 10240),
+                (10240, 1),
+                (0, split * chunk + step * 64),
+                (BM, 64),
+                (1, 0),
+            )
+            a = tl.aiu_load(block)
+        else:
+            a = tl.load(xp + step * 64, row[:, None] < M, 0, cache_modifier=".cg")
+        w = tl.load(
+            weight + step * 64,
+            valid_n[None, :],
+            0,
+            cache_modifier=".cg",
+            eviction_policy="evict_first",
+        )
+        acc = tl.dot(a, w, acc)
+    packed_row = (tile * SK + split) * BM + row
+    tl.store(
+        P + packed_row[:, None] * 64 + n[None, :],
+        acc,
+        (row[:, None] < M) & valid_n[None, :],
+        cache_modifier=".cg",
+    )
+    tl.debug_barrier()
+    done = S + (1 + tile) * STATE_STRIDE
+    # Each split-K CTA reduces its slice of rows after all partials are ready.
+    serial = tl.atomic_add(done, 1, sem="acq_rel", scope="gpu").to(tl.uint32)
+    finished = (serial & (0xFFFFFFFF ^ (SK - 1))) + SK
+    _mega_wait(done, serial + 1, finished)
+    width: tl.constexpr = BM // SK
+    span: tl.constexpr = max(width * 64, 1024)
+    items = tl.arange(0, span)
+    m = split * width + items // 64
+    n_local = items % 64
+    col = tile * 64 + n_local
+    active = (items < width * 64) & (m < M) & (col < 324)
+    s = tl.arange(0, SK)
+    packed_m = (tile * SK + s[:, None]) * BM + m[None, :]
+    offsets = packed_m * 64 + n_local[None, :]
+    total = tl.sum(
+        tl.load(P + offsets, active[None, :], 0, cache_modifier=".cg"), axis=0
+    )
+    if tile < 5:
+        rounded = (
+            (total.to(tl.bfloat16).to(tl.float32) * 0.25).to(tl.bfloat16).to(tl.float32)
+        )
+        tl.store(
+            A + m * 320 + col,
+            (rounded * tl.sigmoid(rounded)).to(tl.bfloat16),
+            active,
+            cache_modifier=".cg",
+        )
+        tl.debug_barrier()
+        count = tl.where((tile == 0) & (split == 0), 513 - 5 * SK, 1)
+        tl.atomic_add(S + 7 * STATE_STRIDE, count, sem="acq_rel", scope="gpu")
+    else:
+        tl.store(G + m * 4 + n_local, 2 * tl.sigmoid(total * 0.25), active)
+
+
+@triton.jit
+def _logical_down(pid, SK: tl.constexpr):
+    if SK == 16:
+        lane = pid % 39
+        wave = pid // 39
+        if lane < 18:
+            split = lane // 2
+            tile = (lane % 2) * 3 + wave
+            logical = split * 6 + tile
+        else:
+            if wave < 2:
+                split = 9 + (lane - 18) // 3
+                tile = ((lane - 18) % 3) * 2 + wave
+                logical = split * 6 + tile
+            else:
+                logical = 96 + lane - 18
+    else:
+        logical = tl.where(pid < 78, (pid % 39) * 2 + pid // 39, pid)
+    return logical
+
+
+@triton.jit
+def _tail_order(pid):
+    lane = pid % 39
+    stage = pid // 39
+    return tl.where(stage == 1, 39 + (lane + 39 - 18) % 39, pid)
+
+
+@triton.jit
+def _norm_pairs(u, BATCH: tl.constexpr):
+    even, odd = tl.split(tl.reshape(u, (BATCH * 256, 4, 2)))
+    pairs = even * even + odd * odd
+    first, second = tl.split(tl.reshape(pairs, (BATCH * 256, 2, 2)))
+    p0, p2 = tl.split(first)
+    p1, p3 = tl.split(second)
+    return p0, p1, p2, p3
+
+
+@triton.jit
+def _warp_norm(B, RES, OLD_G, W, U, X, task, BATCH: tl.constexpr, SPREAD: tl.constexpr):
+    rows: tl.constexpr = BATCH * 8
+    rounds: tl.constexpr = 8 // SPREAD
+    group = tl.arange(0, rows)
+    branch = (group // SPREAD) % BATCH
+    logical_warp = (group // (BATCH * SPREAD)) * SPREAD + group % SPREAD
+    segment = logical_warp[:, None] * 256 + tl.arange(0, 256)[None, :]
+    valid = logical_warp[:, None] < 5
+    tasks = task * BATCH + branch
+    offsets = tasks[:, None] * 2560 + segment
+    base = B + (task // (4 // BATCH)) * 2560
+    wt = W + (tasks % 4)[:, None] * 2560 + segment
+    gates = tl.load(OLD_G + tasks)
+    r0 = tl.load(RES + offsets, valid, 0).to(tl.float32)
+    r1 = tl.load(RES + offsets + 1280, valid, 0).to(tl.float32)
+    b0 = tl.load(base + segment, valid, 0).to(tl.float32)
+    b1 = tl.load(base + segment + 1280, valid, 0).to(tl.float32)
+    u0 = tl.fma(b0, gates[:, None], r0).to(tl.bfloat16)
+    u1 = tl.fma(b1, gates[:, None], r1).to(tl.bfloat16)
+    tl.store(U + offsets, u0, valid, cache_modifier=".cg")
+    tl.store(U + offsets + 1280, u1, valid, cache_modifier=".cg")
+    u0_f = u0.to(tl.float32)
+    u1_f = u1.to(tl.float32)
+    p0, p1, p2, p3 = _norm_pairs(u0_f, BATCH)
+    p4, p5, p6, p7 = _norm_pairs(u1_f, BATCH)
+    sums = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7
+    warp_sums = tl.sum(tl.reshape(sums, (rows, 32)), axis=1)
+    phases = tl.reshape(warp_sums, (rounds, BATCH, SPREAD))
+    warped = tl.reshape(tl.permute(phases, (1, 0, 2)), (BATCH, 8))
+    for power in tl.static_range(2, -1, -1):
+        piece = tl.reshape(warped, (BATCH, 2, 1 << power))
+        low, high = tl.split(tl.permute(piece, (0, 2, 1)))
+        warped = low + high
+    total = tl.reshape(warped, (BATCH,))
+    w0 = tl.load(wt, valid, 0)
+    w1 = tl.load(wt + 1280, valid, 0)
+    q = total * (1.0 / 2560)
+    e = tl.fma(-q, 2560.0, total)
+    mean = tl.fma(e, 1.0 / 2560, q)
+    inv = tl.rsqrt(mean + 1e-6)
+    by_group = tl.broadcast_to(inv[None, :, None], (rounds, BATCH, SPREAD))
+    by_group = tl.reshape(by_group, (rows, 1))
+    x0 = (u0_f * by_group * (1.0 + w0.to(tl.float32))).to(tl.bfloat16)
+    x1 = (u1_f * by_group * (1.0 + w1.to(tl.float32))).to(tl.bfloat16)
+    tl.store(X + offsets, x0, valid, cache_modifier=".cg")
+    tl.store(X + offsets + 1280, x1, valid, cache_modifier=".cg")
+
+
+@triton.jit
+def _norm_tail(B, R, G0, WN, U, X, pid, M: tl.constexpr, CTAS: tl.constexpr):
+    if M > CTAS:
+        items: tl.constexpr = (M - CTAS) * 4
+        tl.static_assert(items <= CTAS, "RMS tail can assign one item per CTA")
+        rank = _tail_order(pid)
+        if rank < items:
+            _warp_norm(B, R, G0, WN, U, X, CTAS * 4 + rank, 1, 8)
+
+
+@triton.jit
+def _activation(A, m, step, M: tl.constexpr, BM: tl.constexpr):
+    start = step * 32
+    if M == BM:
+        block = tl.make_block_ptr(A, (BM, 320), (320, 1), (0, start), (BM, 32), (1, 0))
+        act = tl.aiu_load(block)
+    else:
+        k = tl.arange(0, 32)
+        offsets = m[:, None] * 320 + start + k[None, :]
+        act = tl.load(A + offsets, m[:, None] < M, 0, cache_modifier=".cg")
+    return act
+
+
+@triton.jit
+def _mega_sigmoid(value):
+    rounded = value.to(tl.bfloat16).to(tl.float32)
+    return libdevice.fast_dividef(1.0, 1.0 + libdevice.fast_expf(-rounded))
+
+
+@triton.jit
+def _read_page(W, tile, step):
+    base = W + tile * 128 * 320 + step * 4096
+    n = tl.arange(0, 128)
+    k = tl.arange(0, 32)
+    return tl.load(base + n[None, :] * 32 + k[:, None], cache_modifier=".cg")
+
+
+@triton.jit
+def _unpack_four(v, BM: tl.constexpr):
+    even, odd = tl.split(tl.reshape(v, (BM, 2, 32, 2)))
+    even = tl.permute(even, (0, 2, 1))
+    odd = tl.permute(odd, (0, 2, 1))
+    a0, a2 = tl.split(even)
+    a1, a3 = tl.split(odd)
+    return a0, a1, a2, a3
+
+
+@triton.jit
+def _wait(counter, epoch):
+    initial = tl.atomic_add(counter, 0, sem="acquire", scope="gpu").to(tl.uint32)
+    _mega_wait(counter, initial, epoch)
+
+
+@triton.jit
+def _up(
+    A,
+    W,
+    X,
+    Y,
+    S,
+    epoch,
+    tile,
+    M: tl.constexpr,
+    BM: tl.constexpr,
+    DEPTH: tl.constexpr,
+    STATE_STRIDE: tl.constexpr,
+):
+    m = tl.arange(0, BM)
+    j = tile * 32 + tl.arange(0, 32)
+    _wait(S + 7 * STATE_STRIDE, epoch)
+    acc = tl.zeros((BM, 128), tl.float32)
+    for step in tl.range(0, 10, num_stages=DEPTH):
+        b = _read_page(W, tile, step)
+        acc = tl.dot(_activation(A, m, step, M, BM), b, acc)
+    p0, p1, p2, p3 = _unpack_four(acc, BM)
+    x = X + m[:, None] * 10240 + j[None, :]
+    valid = m[:, None] < M
+    s0 = _mega_sigmoid(p0)
+    s1 = _mega_sigmoid(p1)
+    s2 = _mega_sigmoid(p2)
+    s3 = _mega_sigmoid(p3)
+    x0 = tl.load(x, valid, 0, cache_modifier=".cg").to(tl.float32)
+    x1 = tl.load(x + 2560, valid, 0, cache_modifier=".cg").to(tl.float32)
+    x2 = tl.load(x + 5120, valid, 0, cache_modifier=".cg").to(tl.float32)
+    x3 = tl.load(x + 7680, valid, 0, cache_modifier=".cg").to(tl.float32)
+    out = tl.fma(s0, x0, s1 * x1)
+    out = tl.fma(s2, x2, out)
+    out = tl.fma(s3, x3, out)
+    tl.store(Y + m[:, None] * 2560 + j[None, :], out * 0.25, m[:, None] < M)
+
+
+@triton.jit
+def fused_gated_hc(
+    B,
+    R,
+    G0,
+    WN,
+    WD,
+    WG,
+    WU,
+    U,
+    X,
+    P,
+    A,
+    G,
+    Y,
+    S,
+    M: tl.constexpr,
+    BM: tl.constexpr,
+    SK: tl.constexpr,
+    DOWN_DEPTH: tl.constexpr,
+    UP_DEPTH: tl.constexpr,
+    CTAS: tl.constexpr,
+    STATE_STRIDE: tl.constexpr,
+):
+    pid = tl.program_id(0)
+    _norm_tail(B, R, G0, WN, U, X, pid, M, CTAS)
+    if pid < M:
+        _warp_norm(B, R, G0, WN, U, X, pid, 4, 2)
+    tl.debug_barrier()
+    count = 512 // CTAS + (pid < 512 % CTAS).to(tl.int32)
+    serial = tl.atomic_add(S, count, sem="acq_rel", scope="gpu").to(tl.uint32)
+    epoch = (serial & 0xFFFFFE00) + tl.full((), 512, tl.uint32)
+    logical = _logical_down(pid, SK)
+    if logical < SK * 6:
+        _down(
+            X,
+            WD,
+            WG,
+            P,
+            A,
+            G,
+            S,
+            logical,
+            serial + count.to(tl.uint32),
+            epoch,
+            M,
+            BM,
+            SK,
+            DOWN_DEPTH,
+            STATE_STRIDE,
+        )
+    if pid < 80:
+        up_tile = (pid % 8) * 10 + pid // 8
+        _up(A, WU, X, Y, S, epoch, up_tile, M, BM, UP_DEPTH, STATE_STRIDE)
+
+
+@triton.jit
+def _apply_prepared_gates(
+    Block,
+    Residual,
+    Gates,
+    Out,
+    block_stride_m,
+    block_stride_h,
+    residual_stride_m,
+    residual_stride_h,
+    HC: tl.constexpr,
+    H: tl.constexpr,
+    TILE: tl.constexpr,
+):
+    row_branch = tl.program_id(1)
+    row = row_branch // HC
+    branch = row_branch % HC
+    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
+    mask = col < H
+    gate = tl.load(Gates + row_branch)
+    block = tl.load(
+        Block + row * block_stride_m + col * block_stride_h, mask, other=0
+    ).to(tl.float32)
+    residual = tl.load(
+        Residual + row * residual_stride_m + (branch * H + col) * residual_stride_h,
+        mask,
+        other=0,
+    ).to(tl.float32)
+    tl.store(Out + row_branch * H + col, tl.fma(block, gate, residual), mask)
+
+
+def apply_prepared_gates(
+    block: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor
+) -> torch.Tensor:
+    """Combine using the contiguous FP32 gates produced by Gated HC Mega."""
+    rows, hidden = block.shape
+    hc = gates.shape[1]
+    out = torch.empty_like(residual, memory_format=torch.contiguous_format)
+    tile = 256
+    _apply_prepared_gates[(triton.cdiv(hidden, tile), rows * hc)](
+        block,
+        residual,
+        gates,
+        out,
+        *block.stride(),
+        *residual.stride(),
+        hc,
+        hidden,
+        tile,
+    )
+    return out
+
+
+@lru_cache(maxsize=None)
+def gated_hc_device_supported(device_index: int) -> bool:
+    """Check the SM89 and 39-SM limits of the cooperative kernel."""
+    properties = torch.cuda.get_device_properties(device_index)
+    return (properties.major, properties.minor) == (
+        8,
+        9,
+    ) and properties.multi_processor_count == 39
+
+
+def run_gated_hc(block, residual, old_gates, norm, down, gate, up, owner, *, workspace):
+    """Combine and mix 1–128 rows on PPU SM89 (39 SMs).
+
+    The fused path uses BF16, four 2560-wide residuals, and mix rank 320.
+    The caller supplies a workspace reserved for the launch stream.
+    Return None for unsupported inputs or a cold CUDA graph capture.
+    """
+    if block.ndim != 2:
+        return None
+    rows = block.shape[0]
+    if (
+        not block.is_cuda
+        or not 1 <= rows <= 128
+        or block.shape[1] != 2560
+        or residual.shape != (rows, 10240)
+        or old_gates.shape != (rows, 4)
+        or old_gates.dtype != torch.float32
+        or norm.shape != (10240,)
+        or down.shape != (320, 10240)
+        or gate.shape != (4, 10240)
+        or up.shape != (10240, 320)
+        or torch.is_grad_enabled()
+        or torch.compiler.is_compiling()
+        or not gated_hc_device_supported(block.device.index)
+        or any(
+            value.dtype != torch.bfloat16
+            or value.device != block.device
+            or not value.is_contiguous()
+            for value in (block, residual, norm, down, gate, up)
+        )
+        or old_gates.device != block.device
+        or not old_gates.is_contiguous()
+    ):
+        return None
+
+    version = None if up.is_inference() else up._version
+    cached = getattr(owner, "_mega_packed_up", None)
+    if cached is not None and cached[0] is up and cached[1] == version:
+        packed = cached[2]
+    elif torch.cuda.is_current_stream_capturing():
+        _log_capture_fallback("packed up-projection weights not warmed up", rows)
+        return None
+    else:
+        packed = up.view(2, 2, 80, 32, 10, 32).permute(2, 4, 0, 3, 1, 5).contiguous()
+        owner._mega_packed_up = (up, version, packed)
+
+    if workspace is None:
+        _log_capture_fallback("workspace not warmed up on this stream", rows)
+        return None
+
+    partials, activation, counters = workspace
+    updated = torch.empty_like(residual)
+    normed = torch.empty_like(residual)
+    gates = torch.empty_like(old_gates)
+    mixed = torch.empty_like(block)
+    fused_gated_hc[(117,)](
+        block,
+        residual,
+        old_gates,
+        norm,
+        down,
+        gate,
+        packed,
+        updated,
+        normed,
+        partials,
+        activation,
+        gates,
+        mixed,
+        counters,
+        M=rows,
+        BM=partials.shape[2],
+        SK=partials.shape[1],
+        DOWN_DEPTH=3,
+        UP_DEPTH=4,
+        CTAS=117,
+        STATE_STRIDE=48,
+        num_warps=8,
+        num_stages=4,
+        launch_cooperative_grid=True,
+        enable_fp_fusion=False,
+        maxnreg=160,
+    )
+    _log_fused_gated_hc_once()
+    return updated, normed, mixed, gates
diff --git a/python/sglang/kernels/spec.py b/python/sglang/kernels/spec.py
--- a/python/sglang/kernels/spec.py
+++ b/python/sglang/kernels/spec.py
@@ -40,6 +40,7 @@ class KernelBackend(str, Enum):
     TORCH = "torch"  # pure-torch reference (forward_native)
     TORCH_COMPILE = "torch_compile"  # torch.compile(forward_native)
     TRITON = "triton"
+    TILELANG = "tilelang"
     JIT = "jit"  # sglang.kernels.jit (nvcc / hipcc)
     AOT = "aot"  # sgl_kernel wheel (CUDA / ROCm builds)
     CUTE_DSL = "cute_dsl"
@@ -77,6 +78,8 @@ class PlatformInfo(msgspec.Struct, frozen=True):
     device_type: str = "cpu"  # "cuda", "hip", "cpu", ...
     cuda_arch_major: Optional[int] = None
     cuda_arch_minor: Optional[int] = None
+    cuda_device_name: Optional[str] = None
+    cuda_sm_count: Optional[int] = None

     @property
     def device(self) -> DeviceType:
@@ -132,10 +135,16 @@ class PlatformInfo(msgspec.Struct, frozen=True):
                 return cls(device_type="musa")
             if torch.cuda.is_available():
                 major, minor = torch.cuda.get_device_capability()
+                get_properties = getattr(torch.cuda, "get_device_properties", None)
+                properties = (
+                    get_properties(None) if get_properties is not None else None
+                )
                 return cls(
                     device_type="cuda",
                     cuda_arch_major=major,
                     cuda_arch_minor=minor,
+                    cuda_device_name=getattr(properties, "name", None),
+                    cuda_sm_count=getattr(properties, "multi_processor_count", None),
                 )
         except Exception:
             pass
@@ -167,6 +176,8 @@ class CapabilityRequirement(msgspec.Struct, frozen=True):
     device: DeviceType
     min_cuda_arch: Optional[Tuple[int, int]] = None
     max_cuda_arch: Optional[Tuple[int, int]] = None
+    cuda_name_contains: Optional[str] = None
+    cuda_sm_count: Optional[int] = None

     # Common device-only shortcuts, assigned after the class body (they are
     # instances of the class itself). ClassVar keeps them out of msgspec fields.
@@ -181,13 +192,31 @@ class CapabilityRequirement(msgspec.Struct, frozen=True):
         cls,
         min_sm: Optional[Tuple[int, int]] = None,
         max_sm: Optional[Tuple[int, int]] = None,
+        *,
+        name_contains: Optional[str] = None,
+        sm_count: Optional[int] = None,
     ) -> CapabilityRequirement:
-        """A CUDA requirement bounded to an SM-arch window (inclusive)."""
-        return cls(device=DeviceType.CUDA, min_cuda_arch=min_sm, max_cuda_arch=max_sm)
+        """CUDA requirements for architecture, device name, and SM count."""
+        return cls(
+            device=DeviceType.CUDA,
+            min_cuda_arch=min_sm,
+            max_cuda_arch=max_sm,
+            cuda_name_contains=name_contains,
+            cuda_sm_count=sm_count,
+        )

     def is_satisfied_by(self, platform: PlatformInfo) -> bool:
         if self.device != platform.device:
             return False
+        if self.cuda_name_contains is not None and self.cuda_name_contains not in (
+            platform.cuda_device_name or ""
+        ):
+            return False
+        if (
+            self.cuda_sm_count is not None
+            and self.cuda_sm_count != platform.cuda_sm_count
+        ):
+            return False
         if self.device == DeviceType.CUDA and platform.cuda_arch_major is not None:
             arch = (platform.cuda_arch_major, platform.cuda_arch_minor or 0)
             if self.min_cuda_arch is not None and arch < self.min_cuda_arch:
diff --git a/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py b/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py
--- a/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py
+++ b/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py
@@ -86,17 +86,12 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) -> dict:
     from sglang.srt.configs.qwen4_exp import QWEN4_MODEL_TYPES
     from sglang.srt.layers.attention.qsa.config import (
         parse_qsa_profile,
+        qsa_native_fp8_mqa_supported,
     )

     profile = parse_qsa_profile(hf_config)
     if cfg.qsa_indexer_dtype == "fp8_e4m3":
-        # fp8 scoring runs on TileLang fp8 GEMMs, validated on Hopper and Blackwell.
-        platform = get_platform()
-        cuda_fp8 = platform.is_cuda and (
-            platform.is_sm90 or platform.is_sm100 or platform.is_sm120
-        )
-        sail_fp8 = platform.is_sail and platform.device_sm == 89
-        if not (cuda_fp8 or sail_fp8):
+        if not qsa_native_fp8_mqa_supported():
             raise ValueError(
                 "--qsa-indexer-dtype fp8_e4m3 requires CUDA SM90/SM100/SM120 "
                 "or SAIL PPU SM89"
diff --git a/python/sglang/srt/environ.py b/python/sglang/srt/environ.py
--- a/python/sglang/srt/environ.py
+++ b/python/sglang/srt/environ.py
@@ -2711,6 +2711,8 @@ class Envs:

     # Qwen3.5 and GDN
     SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV = EnvBool(True)
+    SGLANG_SAIL_GATED_HC_MEGA = EnvBool(True)
+    SGLANG_SAIL_QWEN_MEGAMOE_OVERLAP = EnvBool(True)

     # ===================================================================
     # Plugin system
diff --git a/python/sglang/srt/layers/attention/qsa/config.py b/python/sglang/srt/layers/attention/qsa/config.py
--- a/python/sglang/srt/layers/attention/qsa/config.py
+++ b/python/sglang/srt/layers/attention/qsa/config.py
@@ -33,6 +33,18 @@ class QSAProfile(msgspec.Struct, frozen=True):
         return self.budget // self.compress_ratio


+def qsa_native_fp8_mqa_supported() -> bool:
+    """Whether the current platform supports native TileLang E4M3 scoring."""
+    from sglang.srt.runtime_context import get_platform
+
+    platform = get_platform()
+    if platform.is_sail:
+        return platform.device_sm == 89
+    return platform.is_cuda and (
+        platform.is_sm90 or platform.is_sm100 or platform.is_sm120
+    )
+
+
 def _text_config(config):
     return getattr(config, "text_config", config)

diff --git a/python/sglang/srt/layers/attention/qsa/mqa.py b/python/sglang/srt/layers/attention/qsa/mqa.py
--- a/python/sglang/srt/layers/attention/qsa/mqa.py
+++ b/python/sglang/srt/layers/attention/qsa/mqa.py
@@ -7,6 +7,7 @@ from typing import Optional

 import torch

+from sglang.srt.layers.attention.qsa.config import qsa_native_fp8_mqa_supported
 from sglang.srt.utils.device import is_gfx942_supported, is_hip, is_npu, is_sail

 _is_npu = is_npu()
@@ -160,6 +161,16 @@ def _scoring_dtype(q: torch.Tensor, k: torch.Tensor) -> torch.dtype:
     return torch.bfloat16


+def _tilelang_scoring_dtype(q: torch.Tensor, k: torch.Tensor) -> torch.dtype:
+    dtype = _scoring_dtype(q, k)
+    if dtype == torch.float8_e4m3fn and not qsa_native_fp8_mqa_supported():
+        raise ValueError(
+            "Native FP8 QSA MQA requires CUDA SM90/SM100/SM120 or SAIL PPU "
+            "SM89; use --qsa-indexer-dtype bfloat16 on this device"
+        )
+    return dtype
+
+
 if HAS_TILELANG:

     @tilelang.jit(
@@ -533,10 +544,10 @@ def tilelang_qsa_mqa_prefill(
     block_q = max(1, 128 // heads)
     padding = (-rows) % block_q
     padded_rows = rows + padding
+    scoring_dtype = _tilelang_scoring_dtype(q, k)
     # A torch.cat of the padding rows would copy the whole [rows, keys] fp32 matrix,
     # doubling the dominant prefill buffer; allocate pre-padded instead.
     logits = torch.zeros((padded_rows, keys), dtype=torch.float32, device=q.device)
-    scoring_dtype = _scoring_dtype(q, k)
     q_padded = q.to(scoring_dtype).contiguous()
     starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
     ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
@@ -633,8 +644,8 @@ def tilelang_qsa_mqa_prefill_relative(
     block_n = 64
     padding = (-rows) % block_q
     padded_rows = rows + padding
+    scoring_dtype = _tilelang_scoring_dtype(q, k)
     logits = torch.empty((padded_rows, width), dtype=torch.float32, device=q.device)
-    scoring_dtype = _scoring_dtype(q, k)
     q_padded = q.to(scoring_dtype).contiguous()
     starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
     ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
@@ -703,9 +714,10 @@ def tilelang_qsa_mqa_decode(
     a top-k that selects every block of a row that fits k and reads nothing past
     the length.

-    Shared K is restricted to SAIL, BF16 scoring, verify widths 3 or 4,
-    head dimension 128, and four real query heads (optionally padded to 16).
-    It also requires at least 24 query rows or ``max_model_len >= 4096``;
+    Shared K supports BF16 and native E4M3 scoring on SAIL for verify widths
+    3 or 4, head dimension 128, and four real query heads (optionally padded
+    to 16). E4M3 requires complete groups. BF16 requires at least 24 query
+    rows or ``max_model_len >= 4096``;
     ``max_model_len`` is compressed page-table capacity, not live context length.
     All other cases use the ordinary scorer.

@@ -726,6 +738,46 @@ def tilelang_qsa_mqa_decode(
             "TileLang QSA decode requires a compressed page size of "
             f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
         )
+    if not q.shape[0] or not max_model_len:
+        return torch.empty(
+            (q.shape[0], max_model_len), dtype=torch.float32, device=q.device
+        )
+    scoring_dtype = _tilelang_scoring_dtype(q, k_cache)
+    # The E4M3 scorer packs 3/4 queries with four real heads into a
+    # 16-column GEMM tile. It uses 64 key splits per request, with each
+    # split scanning strided 64-key tiles. BF16 below selects its split
+    # count from the number of request groups. Both paths share the
+    # longest row's page table and preserve each query's causal bound.
+    if (
+        verify_query_group_size in (3, 4)
+        and q.shape[1] in (4, 16)
+        and q.dtype == k_cache.dtype == torch.float8_e4m3fn
+        and score_scale is None
+    ):
+        from sglang.kernels.ops.attention.qsa_fp8_grouped_mqa import (
+            qsa_fp8_grouped_mqa_decode,
+            qsa_fp8_grouped_mqa_supported,
+        )
+
+        if qsa_fp8_grouped_mqa_supported(
+            q,
+            k_cache,
+            page_table,
+            context_lens,
+            num_query_heads=4,
+            num_queries_per_request=verify_query_group_size,
+        ):
+            return qsa_fp8_grouped_mqa_decode(
+                q=q,
+                k_cache=k_cache,
+                page_table=page_table,
+                context_lens=context_lens,
+                max_model_len=max_model_len,
+                num_query_heads=4,
+                num_queries_per_request=verify_query_group_size,
+                min_scored_len=min_scored_len,
+            )
+
     if min_scored_len > 0:
         logits = torch.empty(
             (q.shape[0], max_model_len), dtype=torch.float32, device=q.device
@@ -737,13 +789,10 @@ def tilelang_qsa_mqa_decode(
             dtype=torch.float32,
             device=q.device,
         )
-    if not q.shape[0] or not max_model_len:
-        return logits
     # Share the fused-prep alignment so already-padded queries need no copy.
     # Zero heads preserve the weight-free ReLU head sum.
     query_heads, head_dim = q.shape[1:]
     kernel_heads = _qsa_decode_padded_heads(query_heads)
-    scoring_dtype = _scoring_dtype(q, k_cache)
     q_kernel = q.to(scoring_dtype)
     if kernel_heads != query_heads:
         q_kernel = torch.cat(
diff --git a/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py b/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
--- a/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
+++ b/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
@@ -1729,7 +1729,14 @@ class QwenSparseAttnBackend(AttentionBackend):
         return fused_sigmoid_mul(output, output_gate, inplace=output.dtype == dtype)

     def _fa3_qsa_supported(
-        self, q, layer, k_buffer, v_buffer, *, compact_slots: bool = False
+        self,
+        q,
+        layer,
+        k_buffer,
+        v_buffer,
+        *,
+        compact_slots: bool = False,
+        allow_fp8: bool = False,
     ) -> bool:
         """Shape/capability gate for the SAIL FA3 QSA sparse-attention path."""
         if not envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.get():
@@ -1747,16 +1754,27 @@ class QwenSparseAttnBackend(AttentionBackend):
                     "QSA dtype, head mapping or page layout; falling back."
                 )
                 return False
-        elif (
-            q.dtype not in (torch.bfloat16, torch.float16)
-            or k_buffer.dtype != q.dtype
-            or v_buffer.dtype != q.dtype
-        ):
-            print_warning_once(
-                "SGLANG_SAIL_QSA_FA3_SPARSE_ATTN requires matching BF16/FP16 "
-                "Q/K/V; falling back for quantized or mismatched KV caches."
-            )
-            return False
+        else:
+            fp16_or_bf16 = (
+                q.dtype in (torch.bfloat16, torch.float16)
+                and k_buffer.dtype == v_buffer.dtype == q.dtype
+            )
+            fp8 = (
+                allow_fp8
+                and torch.cuda.get_device_capability(q.device) == (8, 9)
+                and q.dtype == torch.bfloat16
+                and k_buffer.dtype == v_buffer.dtype == torch.float8_e4m3fn
+                and k_buffer.shape == v_buffer.shape
+                and k_buffer.shape[0] % 64 == 0
+                and k_buffer.is_contiguous()
+                and v_buffer.is_contiguous()
+            )
+            if not (fp16_or_bf16 or fp8):
+                print_warning_once(
+                    "SGLANG_SAIL_QSA_FA3_SPARSE_ATTN falling back for an unsupported "
+                    "Q/K/V dtype or layout."
+                )
+                return False
         if (
             layer.head_dim != 256
             or k_buffer.shape[-1] != 256
@@ -2557,7 +2575,7 @@ class QwenSparseAttnBackend(AttentionBackend):
             return output.reshape(q.shape[0], -1)

         topk_indices = topk_indices.to(torch.int32).contiguous()
-        if self._fa3_qsa_supported(q, layer, k_buffer, v_buffer):
+        if self._fa3_qsa_supported(q, layer, k_buffer, v_buffer, allow_fp8=True):
             if metadata.is_cuda_graph:
                 cu_seqlens_q = metadata.fa2_cu_seqlens_q
                 if cu_seqlens_q is None:
@@ -2566,6 +2584,44 @@ class QwenSparseAttnBackend(AttentionBackend):
                 cu_seqlens_q = torch.arange(
                     topk_indices.shape[0] + 1, dtype=torch.int32, device=q.device
                 )
+            if k_buffer.dtype == torch.float8_e4m3fn:
+                from sglang.kernels.ops.attention.qsa_flashattn import (
+                    sparse_qsa_flashattn,
+                )
+
+                if topk_indices.numel() == 0:
+                    return q.new_zeros(
+                        (q.shape[0], layer.tp_q_head_num * layer.head_dim)
+                    )
+                row_to_batch = metadata.token_to_batch_idx
+                if row_to_batch.numel() != topk_indices.shape[0]:
+                    raise ValueError("QSA top-k rows do not match query rows")
+                if metadata.is_cuda_graph:
+                    table = metadata.req_to_token
+                    req_indices = metadata.row_req_pool_indices
+                    if table is None or req_indices is None:
+                        raise RuntimeError(
+                            "QSA graph FA3 requires the live request-to-token mapping"
+                        )
+                else:
+                    table = metadata.token_slot_table
+                    req_indices = None
+
+                output = sparse_qsa_flashattn(
+                    q,
+                    k_buffer,
+                    v_buffer,
+                    topk_indices,
+                    layer.scaling,
+                    req_to_token=table,
+                    row_to_batch=row_to_batch,
+                    req_indices=req_indices,
+                    seq_lens=metadata.sequence_lengths,
+                    flash_attn_with_kvcache=_resolve_ppu_fa3_qsa_with_kvcache(),
+                    cu_seqlens_q=cu_seqlens_q,
+                    dynamic_q_scale=True,
+                )
+                return output.reshape(q.shape[0], layer.tp_q_head_num * layer.head_dim)
             return self._forward_fa3_qsa_sparse(
                 q,
                 k_buffer,
diff --git a/python/sglang/srt/layers/hyperconnection.py b/python/sglang/srt/layers/hyperconnection.py
--- a/python/sglang/srt/layers/hyperconnection.py
+++ b/python/sglang/srt/layers/hyperconnection.py
@@ -1,3 +1,4 @@
+from dataclasses import dataclass
 from functools import lru_cache
 from typing import Optional

@@ -12,9 +13,11 @@ from sglang.srt.layers.hc_mix_flydsl import (
     flydsl_hc_mix_weights_supported,
     weight_cache_key,
 )
-from sglang.srt.utils import is_npu
+from sglang.srt.runtime_context import get_resources
+from sglang.srt.utils import is_npu, is_sail

 _is_npu = is_npu()
+_is_sail = is_sail()


 @lru_cache(None)
@@ -134,6 +137,37 @@ class HyperConnectionBase(nn.Module):
         return combined_output


+@dataclass(frozen=True)
+class _HCPreparedMix:
+    owner: "GatedResidual"
+    residual: torch.Tensor
+    normed: torch.Tensor
+    mixed: torch.Tensor
+    gates: torch.Tensor
+
+
+def _gated_hc_workspace(device, rows):
+    # A stream owns its counters, including across graph replays.
+    bm = max(32, 1 << (rows - 1).bit_length())
+    split_k = 8 if 32 < rows <= 64 else 16
+    stream = torch.cuda.current_stream(device)
+    key = ("gated_hc_mega", device.index, stream.cuda_stream, bm, split_k)
+    buffers = get_resources().buffers
+    workspace = buffers.get(key)
+    if workspace is None:
+        if torch.cuda.is_current_stream_capturing():
+            return None
+        partials = torch.empty((6, split_k, bm, 64), device=device, dtype=torch.float32)
+        activation = torch.empty((bm, 320), device=device, dtype=torch.bfloat16)
+        counters = torch.zeros(9 * 48, dtype=torch.int32, device=device)
+        counters[::48] = torch.tensor(
+            [-512, *([-split_k] * 6), -512, 0], dtype=torch.int32, device=device
+        )
+        workspace = (partials, activation, counters)
+        buffers[key] = workspace
+    return workspace
+
+
 class GatedResidual(HyperConnectionBase):
     def __init__(
         self,
@@ -280,8 +314,20 @@ class GatedResidual(HyperConnectionBase):
     def mix(
         self,
         hyper_input: torch.Tensor,
-        normalized_input: Optional[torch.Tensor] = None,
+        normalized_input: Optional[torch.Tensor | _HCPreparedMix] = None,
     ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
+        if isinstance(normalized_input, _HCPreparedMix):
+            if (
+                normalized_input.owner is self
+                and normalized_input.residual is hyper_input
+            ):
+                return normalized_input.mixed, (
+                    hyper_input,
+                    normalized_input.normed,
+                    normalized_input.gates,
+                )
+            # A view or row transformation needs a fresh mix.
+            normalized_input = None
         assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
         if hyper_input.shape[0] == 0:
             mixed_input = hyper_input.new_empty(
@@ -405,7 +451,9 @@ class GatedResidual(HyperConnectionBase):
         block_output: torch.Tensor,
         residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
         next_norm: Optional[GroupedGemmaRMSNorm],
-    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
+        *,
+        next_mixer: Optional["GatedResidual"] = None,
+    ) -> tuple[torch.Tensor, Optional[torch.Tensor | _HCPreparedMix]]:
         """Return the residual and its next HC normalization explicitly.

         The BF16 combine result is retained before calculating the next norm.
@@ -422,8 +470,57 @@ class GatedResidual(HyperConnectionBase):
             )
             if fused_res is not None:
                 return fused_res
+        if (
+            _is_sail
+            and next_mixer is not None
+            and next_norm is next_mixer.hc_norm
+            and next_norm.variance_epsilon == 1e-6
+            and next_norm.group_size == 2560
+            and next_mixer.config.hc_lowrank == 320
+            and next_mixer.hc_count == self.hc_count == 4
+            and self.hidden_size == 2560
+            and 1 <= block_output.shape[0] <= 128
+            and block_output.is_cuda
+            and block_output.dtype == torch.bfloat16
+            and hyper_input.dtype == torch.bfloat16
+            and hyper_input_normed.dtype == torch.bfloat16
+            and not torch.is_grad_enabled()
+            and not torch.compiler.is_compiling()
+        ):
+            from sglang.kernels.ops.gemm.hc_gated_mega import (
+                gated_hc_device_supported,
+                run_gated_hc,
+            )
+
+            if gated_hc_device_supported(block_output.device.index):
+                old_gates = partials
+                if old_gates is None:
+                    logits = F.linear(
+                        hyper_input_normed.float(),
+                        self.block_inject_weight.weight.float(),
+                    )
+                    old_gates = 2.0 * torch.sigmoid(logits / self.hc_count)
+                fused = run_gated_hc(
+                    block_output,
+                    hyper_input,
+                    old_gates,
+                    next_norm.weight,
+                    next_mixer.input_mix_weight_down.weight,
+                    next_mixer.block_inject_weight.weight,
+                    next_mixer.input_mix_weight_up.weight,
+                    next_mixer,
+                    workspace=_gated_hc_workspace(
+                        block_output.device, block_output.shape[0]
+                    ),
+                )
+                if fused is not None:
+                    updated, normed, mixed, gates = fused
+                    return updated, _HCPreparedMix(
+                        next_mixer, updated, normed, mixed, gates
+                    )
         if (
             partials is not None
+            and self._gate_stream is not None
             and next_norm is not None
             and next_norm.group_size == self.hidden_size
             and next_norm.weight.dtype == torch.bfloat16
@@ -451,7 +548,7 @@ class GatedResidual(HyperConnectionBase):
         residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
     ) -> torch.Tensor:
         hyper_input, hyper_input_normed, partials = residuals
-        if partials is not None:
+        if partials is not None and self._gate_stream is not None:
             from sglang.kernels.ops.elementwise.hc_combine_decode import (
                 hc_combine_apply,
             )
@@ -465,6 +562,16 @@ class GatedResidual(HyperConnectionBase):
         if block_output.shape[0] == 0:
             return hyper_input.to(self.params_dtype)

+        if (
+            _is_sail
+            and block_output.is_cuda
+            and partials is not None
+            and partials.ndim == 2
+        ):
+            from sglang.kernels.ops.gemm.hc_gated_mega import apply_prepared_gates
+
+            return apply_prepared_gates(block_output, hyper_input, partials)
+
         if _is_npu:
             from sgl_kernel_npu.operators.hyper_conn import hc_combine

diff --git a/python/sglang/srt/models/qwen2_moe.py b/python/sglang/srt/models/qwen2_moe.py
--- a/python/sglang/srt/models/qwen2_moe.py
+++ b/python/sglang/srt/models/qwen2_moe.py
@@ -455,6 +455,14 @@ class Qwen2MoeSparseMoeBlock(nn.Module):
             config, is_nextn=self.is_nextn, use_mega_moe=self._use_mega_moe
         )
         self.gate._ppu_decode_small_bf16 = self._decode_shared_gate_fusion
+        self._ppu_shared_expert_overlap = (
+            is_sail()
+            and self._use_mega_moe
+            and getattr(config, "model_type", None) == "qwen4_exp_text"
+            and config.hidden_size == 2560
+            and config.num_experts == 512
+            and config.num_experts_per_tok == 10
+        )
         self._mega_top_k = config.num_experts_per_tok + self.num_fused_shared_experts
         self._mega_intermediate_size = config.moe_intermediate_size
         self._mega_hidden_size = config.hidden_size
@@ -686,6 +694,7 @@ class Qwen2MoeSparseMoeBlock(nn.Module):
     ) -> torch.Tensor:
         # Same contract as _forward_deepep: combined rows, no TP all-reduce.
         from sglang.srt.layers.moe.mega_moe import (
+            _mega_moe_mma_type,
             is_mega_moe_experts_ready,
             run_mega_routed_experts,
         )
@@ -713,13 +722,40 @@ class Qwen2MoeSparseMoeBlock(nn.Module):
         shared_output = None
         topk_ids = None
         topk_weights = None
+        overlap = (
+            hidden_states.is_cuda
+            and self._ppu_shared_expert_overlap
+            and envs.SGLANG_SAIL_QWEN_MEGAMOE_OVERLAP.get()
+            and forward_batch is not None
+            and forward_batch.forward_mode.is_target_verify()
+            and 0 < num_tokens <= 192
+            and not self.enable_shared_expert_fusion
+            and self.alt_stream is not None
+            and self.shared_expert is not None
+            and self.shared_expert_gate is not None
+            and hidden_states.dtype == torch.bfloat16
+            and hidden_states.is_contiguous()
+            and self.shared_expert_gate.weight.dtype == torch.bfloat16
+            and self.shared_expert_gate.weight.is_contiguous()
+            and not is_in_breakable_cuda_graph()
+            and not torch.compiler.is_compiling()
+            and _mega_moe_mma_type(self.experts) in ("fp4xfp4", "mxf4xmxf4")
+        )
         if num_tokens > 0:
-            router_logits, _ = self.gate(hidden_states)
-            shared_output = self._forward_shared_experts(
-                hidden_states, apply_gate=not defer_shared_gate
-            )
-            if defer_shared_gate and shared_output is not None:
-                shared_gate = self.shared_expert_gate(hidden_states)
+            if overlap:
+                current_stream = torch.cuda.current_stream()
+                self.alt_stream.wait_stream(current_stream)
+            else:
+                router_logits, _ = self.gate(hidden_states)
+            with torch.cuda.stream(self.alt_stream) if overlap else nullcontext():
+                shared_output = self._forward_shared_experts(
+                    hidden_states, apply_gate=not defer_shared_gate
+                )
+                if defer_shared_gate and shared_output is not None:
+                    shared_gate = self.shared_expert_gate(hidden_states)
+            if overlap:
+                hidden_states.record_stream(self.alt_stream)
+                router_logits, _ = self.gate(hidden_states)
             topk_output = self.topk(
                 hidden_states,
                 router_logits,
@@ -745,6 +781,12 @@ class Qwen2MoeSparseMoeBlock(nn.Module):
             top_k=self._mega_top_k,
             num_tokens=num_tokens,
         )
+        if overlap:
+            current_stream.wait_stream(self.alt_stream)
+            if shared_output is not None:
+                shared_output.record_stream(current_stream)
+            if shared_gate is not None:
+                shared_gate.record_stream(current_stream)
         if shared_output is not None:
             if shared_gate is not None:
                 from sglang.kernels.ops.moe.shared_gate_finalize import (
diff --git a/python/sglang/srt/models/qwen4_exp.py b/python/sglang/srt/models/qwen4_exp.py
--- a/python/sglang/srt/models/qwen4_exp.py
+++ b/python/sglang/srt/models/qwen4_exp.py
@@ -52,6 +52,7 @@ from sglang.srt.layers.hyperconnection import (
     GatedResidual,
     GroupedGemmaRMSNorm,
     HyperConnectionConfig,
+    _HCPreparedMix,
 )
 from sglang.srt.layers.layer_boundary import (
     GatedResidualState,
@@ -110,6 +111,8 @@ from sglang.srt.models.qwen4_exp_ple_table import (
     make_ple_file_rss_trimmer,
 )
 from sglang.srt.runtime_context import (
+    get_disagg,
+    get_exec,
     get_forward,
     get_model,
     get_parallel,
@@ -121,10 +124,12 @@ from sglang.srt.utils import (
     is_gfx95_supported,
     is_hip,
     is_npu,
+    is_sail,
     logger,
 )

 _is_cuda = is_cuda()
+_is_sail = is_sail()
 _is_npu = is_npu()
 _use_aiter = get_bool_env_var("SGLANG_USE_AITER") and is_hip()

@@ -1689,10 +1694,12 @@ class _MixStreams:
 class _HCNorms:
     """Prepared norms for one layer invocation; never carried across PLE or PP."""

-    attn_input: Optional[torch.Tensor]
+    attn_input: Optional[torch.Tensor | _HCPreparedMix]
     next_norm: Optional[GroupedGemmaRMSNorm]
-    ffn_input: Optional[torch.Tensor] = None
-    output: Optional[torch.Tensor] = None
+    next_mixer: Optional[GatedResidual] = None
+    use_mega: bool = False
+    ffn_input: Optional[torch.Tensor | _HCPreparedMix] = None
+    output: Optional[torch.Tensor | _HCPreparedMix] = None


 def _fused_kv_fp4_supported(x: torch.Tensor, head_dim: int) -> bool:
@@ -1880,19 +1887,28 @@ class Qwen4ExpLayerExtensionMixin:
         self._decode_moe_comm = _prepare_decode_moe_comm(self.mlp)

     @contextmanager
-    def hc_norms(self, normalized_input, next_norm):
-        norms = _HCNorms(normalized_input, next_norm)
-        # A prepared norm can only follow its residual without row movement.
+    def hc_norms(self, normalized_input, next_norm, *, use_mega=False, next_mixer=None):
+        parallel = get_parallel()
+        local_rows = (
+            parallel.attn_cp_size == 1 and not get_attn_tp_context().input_scattered
+        )
+        # DP attention with TP1 can keep each rank's HC rows through MegaMoE.
+        # The consumer also checks tensor identity before using a prepared mix.
+        use_mega = use_mega and local_rows and parallel.attn_tp_size == 1
+        norms = _HCNorms(normalized_input, next_norm, next_mixer, use_mega)
         self._hc_norms = (
             norms
-            if get_parallel().attn_dp_size == 1
-            and get_parallel().attn_cp_size == 1
-            and (
-                sail_hc_fusion.enabled()
-                or (
-                    get_parallel().moe_ep_size == 1
-                    and not get_attn_tp_context().input_scattered
-                    and get_moe_a2a_backend().is_none()
+            if use_mega
+            or (
+                parallel.attn_dp_size == 1
+                and parallel.attn_cp_size == 1
+                and (
+                    sail_hc_fusion.enabled()
+                    or (
+                        local_rows
+                        and parallel.moe_ep_size == 1
+                        and get_moe_a2a_backend().is_none()
+                    )
                 )
             )
             else None
@@ -1930,7 +1946,12 @@ class Qwen4ExpLayerExtensionMixin:
             return self.attn_hyper_connection.combine(hidden_states, residuals)
         hidden_states, self._hc_norms.ffn_input = (
             self.attn_hyper_connection.combine_and_normalize(
-                hidden_states, residuals, self.mlp_hyper_connection.hc_norm
+                hidden_states,
+                residuals,
+                self.mlp_hyper_connection.hc_norm,
+                next_mixer=(
+                    self.mlp_hyper_connection if self._hc_norms.use_mega else None
+                ),
             )
         )
         return hidden_states
@@ -1948,7 +1969,12 @@ class Qwen4ExpLayerExtensionMixin:
             return self.mlp_hyper_connection.combine(hidden_states, residuals)
         hidden_states, self._hc_norms.output = (
             self.mlp_hyper_connection.combine_and_normalize(
-                hidden_states, residuals, self._hc_norms.next_norm
+                hidden_states,
+                residuals,
+                self._hc_norms.next_norm,
+                next_mixer=(
+                    self._hc_norms.next_mixer if self._hc_norms.use_mega else None
+                ),
             )
         )
         return hidden_states
@@ -2338,6 +2364,22 @@ ALL_DECODER_LAYER_TYPES = {
 }


+def _hc_mega_devices_supported() -> bool:
+    from sglang.kernels.ops.gemm.hc_gated_mega import gated_hc_device_supported
+
+    supported = gated_hc_device_supported(torch.cuda.current_device())
+    world = get_parallel().world_group
+    if world.world_size == 1:
+        return supported
+
+    # All workers must make the same decision before an online weight update.
+    all_supported = torch.tensor(int(supported), dtype=torch.int32, device="cpu")
+    torch.distributed.all_reduce(
+        all_supported, op=torch.distributed.ReduceOp.MIN, group=world.cpu_group
+    )
+    return bool(all_supported.item())
+
+
 class Qwen4ExpModel(Qwen3_5ForCausalLM):
     decoder_layer_types = ALL_DECODER_LAYER_TYPES

@@ -2361,6 +2403,29 @@ class Qwen4ExpModel(Qwen3_5ForCausalLM):
         super().__init__(config, quant_config, prefix, is_nextn)
         self.hc_count = config.hc_count
         self.hidden_size = config.hidden_size
+        self._use_hc_mega = (
+            _is_sail
+            and not is_nextn
+            and get_exec().moe.elastic_ep_backend is None
+            and envs.SGLANG_SAIL_GATED_HC_MEGA.get()
+            and get_disagg().disaggregation_mode != "prefill"
+            and not get_exec().deterministic.enable_deterministic_inference
+            and not get_exec().features.enable_memory_saver
+            and get_parallel().attn_tp_size == 1
+            and get_parallel().attn_cp_size == 1
+            and self.hc_count == 4
+            and self.hidden_size == 2560
+            and config.hc_lowrank == 320
+            and config.rms_norm_eps == 1e-6
+            and _hc_mega_devices_supported()
+        )
+        if self._use_hc_mega:
+            # Keep this decision independent of per-rank warmup and graph shapes.
+            self._derived_weight_cache_error = (
+                "Online weight updates are unsupported with SAIL Gated HC Mega: "
+                "captured graphs retain packed up-projection weights. Restart with "
+                "SGLANG_SAIL_GATED_HC_MEGA=0 to update weights online."
+            )
         self.has_ple = any(
             self.layers[layer_id].ple is not None
             for layer_id in range(self.start_layer, self.end_layer)
@@ -2450,6 +2515,10 @@ class Qwen4ExpModel(Qwen3_5ForCausalLM):
             )
         aux_hidden_states = AuxHiddenStateList()
         normalized_input = None
+        logical_mode = forward_batch.logical_forward_mode
+        use_hc_mega = self._use_hc_mega and (
+            logical_mode.is_decode() or logical_mode.is_target_verify()
+        )
         for i in range(self.start_layer, self.end_layer):
             layer = self.layers[i]
             if i + 1 < self.end_layer:
@@ -2462,10 +2531,12 @@ class Qwen4ExpModel(Qwen3_5ForCausalLM):
                             batch=ple_batch, forward_batch=forward_batch
                         )
             next_norm = None
+            next_mixer = None
             if i + 1 < self.end_layer:
                 next_layer = self.layers[i + 1]
                 if next_layer.ple is None:
-                    next_norm = next_layer.attn_hyper_connection.hc_norm
+                    next_mixer = next_layer.attn_hyper_connection
+                    next_norm = next_mixer.hc_norm
             elif (
                 self.pp_group.is_last_rank
                 and get_parallel().moe_ep_size == 1
@@ -2474,7 +2545,12 @@ class Qwen4ExpModel(Qwen3_5ForCausalLM):
                 next_norm = self.hyper_connection_mixer.hc_norm
             with (
                 get_global_expert_distribution_recorder().with_current_layer(i),
-                layer.hc_norms(normalized_input, next_norm) as norms,
+                layer.hc_norms(
+                    normalized_input,
+                    next_norm,
+                    use_mega=use_hc_mega,
+                    next_mixer=next_mixer,
+                ) as norms,
             ):
                 hidden_states = layer(
                     positions=positions,
diff --git a/test/registered/kernels/ops/attention/qsa/test_qsa_fa3_fp8.py b/test/registered/kernels/ops/attention/qsa/test_qsa_fa3_fp8.py
new file mode 100644
--- /dev/null
+++ b/test/registered/kernels/ops/attention/qsa/test_qsa_fa3_fp8.py
@@ -0,0 +1,129 @@
+"""Native E4M3 QSA Decode/VERIFY with dynamic Q scaling on SAIL."""
+
+from types import SimpleNamespace
+
+import pytest
+import torch
+
+from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa
+from sglang.srt.utils.device import get_device_sm, is_sail
+from sglang.test.ci.ci_register import register_ppu_ci
+
+register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")
+
+pytestmark = pytest.mark.skipif(
+    not is_sail() or get_device_sm() != 89, reason="requires SAIL FA3 on 890P"
+)
+
+
+def _check_output(result, call, q, k, v, table, lengths, indices, request_rows):
+    kv_heads = k.shape[1]
+    group = q.shape[1] // kv_heads
+    q_heads = q.float().reshape(q.shape[0], kv_heads, group, q.shape[2])
+    descale = (q_heads.abs().amax((2, 3)) / 448).clamp_min(1e-12)
+    assert call["q"].dtype == call["k_cache"].dtype == call["v_cache"].dtype
+    assert call["q"].dtype == torch.float8_e4m3fn
+    assert call["k_cache"].data_ptr() == k.data_ptr()
+    assert call["v_cache"].data_ptr() == v.data_ptr()
+    torch.testing.assert_close(call["q_descale"], descale)
+    torch.testing.assert_close(call["k_descale"], torch.ones_like(descale))
+    torch.testing.assert_close(call["v_descale"], torch.ones_like(descale))
+
+    k_fp32, v_fp32 = k.float(), v.float()
+    dequant_q = call["q"].float().reshape_as(q_heads) * descale[:, :, None, None]
+    expected = torch.zeros_like(q_heads)
+    counts = []
+    for row, (request, length) in enumerate(
+        zip(request_rows.tolist(), lengths.tolist())
+    ):
+        selected = indices[row].long()
+        selected = selected[(selected >= 0) & (selected < min(length, table.shape[1]))]
+        slots = table[request, selected].long()
+        slots = slots[(slots >= 0) & (slots < k.shape[0])]
+        counts.append(slots.numel())
+        torch.testing.assert_close(
+            call["page_table"][row, 0, : slots.numel()].long(), slots
+        )
+        if slots.numel():
+            logits = torch.einsum("hgd,shd->hgs", dequant_q[row], k_fp32[slots])
+            probs = (logits * q.shape[-1] ** -0.5).softmax(dim=-1)
+            expected[row] = torch.einsum("hgs,shd->hgd", probs, v_fp32[slots])
+    assert call["cache_seqlens"].tolist() == counts
+    torch.testing.assert_close(
+        result.float(), expected.flatten(1), rtol=0.03, atol=0.02
+    )
+
+
+@pytest.mark.parametrize("graph_mode", [False, True])
+def test_fp8_paged_attention_scales_compaction_and_live_replay(monkeypatch, graph_mode):
+    native = qsa._resolve_ppu_fa3_qsa_with_kvcache()
+    assert native is not None, "SAIL FlashAttention must be built with QSA"
+    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
+    torch.manual_seed(19)
+    calls = []
+
+    def traced_attention(q_query, k_cache, v_cache, **kwargs):
+        calls.append(dict(q=q_query, k_cache=k_cache, v_cache=v_cache, **kwargs))
+        return native(q_query, k_cache, v_cache, **kwargs)
+
+    monkeypatch.setattr(
+        qsa, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: traced_attention
+    )
+
+    def i32(data):
+        return torch.tensor(data, dtype=torch.int32, device="cuda")
+
+    q = torch.randn(3, 4, 512, dtype=torch.bfloat16, device="cuda")[..., ::2]
+    q[0].zero_()
+    q[1:, :2].mul_(0.125)
+    k, v = [
+        torch.randn(128, 2, 256, device="cuda", dtype=torch.bfloat16)
+        .mul_(0.25)
+        .to(torch.float8_e4m3fn)
+        for _ in range(2)
+    ]
+    indices = i32([[0, -1, 2, 8, 1], [2, 1, 0, -1, 5], [0, 1, 2, 3, 4]])
+    table = i32([[1, 5, 4, 2], [66, -1, 74, 81], [12, 7, 3, 2]])
+    rows = i32([0, 1, 2])
+    request_ids = i32([1, 0, 2])
+    lengths = i32([4, 3, 0])
+    cache = SimpleNamespace(key=lambda: k, value=lambda: v)
+    backend = object.__new__(qsa.QwenSparseAttnBackend)
+    backend.token_to_kv_pool = SimpleNamespace(
+        layer_router=SimpleNamespace(read=lambda _: cache)
+    )
+    backend.forward_metadata = SimpleNamespace(
+        token_to_batch_idx=rows,
+        sequence_lengths=lengths,
+        token_slot_table=table,
+        row_req_pool_indices=request_ids,
+        req_to_token=table,
+        is_cuda_graph=graph_mode,
+        fa2_cu_seqlens_q=i32([0, 1, 2, 3]),
+    )
+    monkeypatch.setattr(backend, "_expand_block_indices", lambda idx, _: idx)
+    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=256, scaling=0.0625)
+
+    def forward():
+        return backend._forward_paged_attention(q, layer, None, indices)
+
+    result = forward()
+    assert len(calls) == 1
+    mapping = request_ids if graph_mode else rows
+    _check_output(result, calls[-1], q, k, v, table, lengths, indices, mapping)
+    if graph_mode:
+        graph = torch.cuda.CUDAGraph()
+        with torch.cuda.graph(graph):
+            result = forward()
+        for change in (3, 11):
+            q.mul_(0.5)
+            request_ids.copy_(request_ids.roll(1))
+            table.copy_((table + change).remainder(k.shape[0]))
+            lengths.copy_(lengths.roll(1))
+            indices.copy_(indices.roll(1, 0))
+            graph.replay()
+            _check_output(result, calls[-1], q, k, v, table, lengths, indices, mapping)
+
+
+if __name__ == "__main__":
+    raise SystemExit(pytest.main([__file__, "-v"]))
diff --git a/test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py b/test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py
--- a/test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py
+++ b/test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py
@@ -12,6 +12,7 @@ from sglang.test.ci.ci_register import register_cuda_ci

 register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

+from sglang.srt.layers.attention.qsa.config import qsa_native_fp8_mqa_supported
 from sglang.srt.layers.attention.qsa.kernel import (
     average_pool_qsa_keys,
     expand_qsa_block_indices,
@@ -371,7 +372,9 @@ def test_prepare_qsa_compacts_mapped_slots():
         dtype=torch.int32,
         device=device,
     )
-    table = torch.tensor([[2, 3, -1, 20, 5], [11, 8, 12, -1, 7]], device=device)
+    table = torch.tensor(
+        [[2, 3, -1, 20, 5, -1], [11, 8, 12, -1, 7, -1]], device=device
+    )[:, :5]
     batches = torch.tensor([0, 1, 0, 1], device=device)
     requests = torch.tensor([1, 0], device=device)
     lengths = torch.tensor([3, 5], device=device)
@@ -387,14 +390,16 @@ def test_prepare_qsa_compacts_mapped_slots():
         None,
         slots,
         counts,
-        1,
-        8,
-        table.shape[1],
-        16,
-        True,
-        False,
-        1,
-        8,
+        QWIDTH=1,
+        WIDTH=8,
+        CONTEXT=table.shape[1],
+        TABLE_STRIDE=table.stride(0),
+        CACHE_ROWS=16,
+        MAPPED=True,
+        LIVE_TABLE=True,
+        CAST_Q=False,
+        QBLOCK=1,
+        IBLOCK=8,
     )
     assert counts.tolist() == [4, 3, 0, 3]
     assert slots.tolist() == [
@@ -458,6 +463,8 @@ def test_tilelang_mqa_matches_torch_reference(dtype):

     if not HAS_TILELANG:
         pytest.skip("tilelang unavailable")
+    if dtype == torch.float8_e4m3fn and not qsa_native_fp8_mqa_supported():
+        pytest.skip("requires native FP8 QSA MQA")
     device = torch.device("cuda")
     torch.manual_seed(3)
     # Decode: paged compressed cache. qsa_fast_topk only supports the production
@@ -549,6 +556,8 @@ def test_relative_prefill_scores_equal_absolute(dtype, lengths, rows_per_block):

     if not HAS_TILELANG:
         pytest.skip("tilelang unavailable")
+    if dtype == torch.float8_e4m3fn and not qsa_native_fp8_mqa_supported():
+        pytest.skip("requires native FP8 QSA MQA")
     q, k, starts, ends, width = _packed_prefill_case(
         lengths, rows_per_block, torch.device("cuda"), dtype, seed=11
     )
diff --git a/test/registered/kernels/ops/attention/qsa/test_qsa_shared_k_verify.py b/test/registered/kernels/ops/attention/qsa/test_qsa_shared_k_verify.py
--- a/test/registered/kernels/ops/attention/qsa/test_qsa_shared_k_verify.py
+++ b/test/registered/kernels/ops/attention/qsa/test_qsa_shared_k_verify.py
@@ -5,6 +5,7 @@ from unittest.mock import patch
 import pytest
 import torch

+from sglang.srt.layers.attention.qsa.config import qsa_native_fp8_mqa_supported
 from sglang.srt.layers.attention.qsa.mqa import tilelang_qsa_mqa_decode
 from sglang.srt.utils.device import is_sail
 from sglang.test.ci.ci_register import register_ppu_ci
@@ -177,6 +178,87 @@ def test_shared_verify_preserves_cache_dtype_conversion(dtype, width):
     _compare((q, cache.to(dtype), table, lens, capacity), width)


+def _fp8_verify_inputs(width, page_size, padded):
+    q, k, table, lens, capacity = _inputs(width, page_size, padded)
+    lens[:width] = torch.arange(511, 511 + width, device=q.device, dtype=lens.dtype)
+    return q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn), table, lens, capacity
+
+
+def _assert_fp8_consumed_scores(actual, expected, lengths, min_scored_len):
+    for row, length in enumerate(lengths.tolist()):
+        if length <= min_scored_len:
+            continue
+        a, b = actual[row, :length], expected[row, :length]
+        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-4)
+        # Compare the scores selected by the top-k consumer, allowing tied IDs.
+        torch.testing.assert_close(
+            a.topk(min(512, length)).values,
+            b.topk(min(512, length)).values,
+            rtol=2e-4,
+            atol=2e-4,
+        )
+
+
+@cuda
+@pytest.mark.skipif(
+    not is_sail() or not qsa_native_fp8_mqa_supported(),
+    reason="requires SAIL SM89 grouped FP8 MQA",
+)
+@pytest.mark.parametrize(
+    "width,page_size,padded",
+    [(3, 8, False), (3, 32, True), (4, 16, False), (4, 64, True)],
+)
+def test_fp8_grouped_dispatch_parity_and_partial_group_fallback(
+    width, page_size, padded
+):
+    from sglang.kernels.ops.attention import qsa_fp8_grouped_mqa as grouped
+
+    args = _fp8_verify_inputs(width, page_size, padded)
+    ref = tilelang_qsa_mqa_decode(*args)
+    with patch.object(
+        grouped,
+        "qsa_fp8_grouped_mqa_decode",
+        wraps=grouped.qsa_fp8_grouped_mqa_decode,
+    ) as launch:
+        actual = tilelang_qsa_mqa_decode(
+            *args, verify_query_group_size=width, min_scored_len=512
+        )
+        assert launch.call_count == 1
+        _assert_fp8_consumed_scores(actual, ref, args[3], min_scored_len=512)
+
+        q, k, table, lens, capacity = args
+        partial = (q[:-1], k, table[:-1], lens[:-1], capacity)
+        fallback = tilelang_qsa_mqa_decode(*partial, verify_query_group_size=width)
+        assert launch.call_count == 1
+        torch.testing.assert_close(fallback, tilelang_qsa_mqa_decode(*partial))
+
+
+@cuda
+@pytest.mark.skipif(
+    not is_sail() or not qsa_native_fp8_mqa_supported(),
+    reason="requires SAIL SM89 grouped FP8 MQA",
+)
+@pytest.mark.parametrize("width", [3, 4])
+def test_fp8_grouped_graph_reads_new_queries_lengths_and_pages(width):
+    args = _fp8_verify_inputs(width, 16, True)
+    q, k, table, lens, capacity = args
+    tilelang_qsa_mqa_decode(*args, verify_query_group_size=width, min_scored_len=512)
+    graph = torch.cuda.CUDAGraph()
+    with torch.cuda.graph(graph):
+        actual = tilelang_qsa_mqa_decode(
+            *args, verify_query_group_size=width, min_scored_len=512
+        )
+    for change in (1, 2):
+        next_q = torch.randn(q.shape, device=q.device, dtype=torch.bfloat16)
+        next_q[:, 4:] = 0
+        q.copy_(next_q.to(q.dtype))
+        table.copy_((table + change) % k.shape[0])
+        lens.add_(change)
+        graph.replay()
+        ref = tilelang_qsa_mqa_decode(q, k, table, lens, capacity)
+        _assert_fp8_consumed_scores(actual, ref, lens, min_scored_len=512)
+
+
 if __name__ == "__main__":
     import sys

diff --git a/test/registered/kernels/ops/gemm/test_hc_gated_mega_ppu.py b/test/registered/kernels/ops/gemm/test_hc_gated_mega_ppu.py
new file mode 100644
--- /dev/null
+++ b/test/registered/kernels/ops/gemm/test_hc_gated_mega_ppu.py
@@ -0,0 +1,152 @@
+"""PPU Gated HC fusion outputs, cold capture, and CUDA graph replay."""
+
+from types import SimpleNamespace
+
+import pytest
+import torch
+import torch.nn.functional as F
+
+from sglang.srt.utils.device import is_sail
+from sglang.test.ci.ci_register import register_ppu_ci
+
+register_ppu_ci(est_time=180, suite="extra-test-1-gpu-ppu")
+
+
+@pytest.fixture
+def fused_hc():
+    if not is_sail():
+        pytest.skip("requires SAIL")
+    from sglang.kernels.ops.gemm import hc_gated_mega
+    from sglang.srt.layers.hyperconnection import _gated_hc_workspace
+
+    if not hc_gated_mega.gated_hc_device_supported(torch.cuda.current_device()):
+        pytest.skip("requires PPU SM89 with 39 SMs")
+
+    def run(block, *args):
+        workspace = _gated_hc_workspace(block.device, block.shape[0])
+        return hc_gated_mega.run_gated_hc(block, *args, workspace=workspace)
+
+    return run
+
+
+def _inputs(rows):
+    torch.manual_seed(37)
+
+    def randn(*shape, std=1.0):
+        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * std
+
+    return (
+        randn(rows, 2560, std=0.5),
+        randn(rows, 10240, std=0.5),
+        torch.rand((rows, 4), device="cuda", dtype=torch.float32) + 0.5,
+        randn(10240, std=0.01),
+        randn(320, 10240, std=0.015),
+        randn(4, 10240, std=0.015),
+        randn(10240, 320, std=0.025),
+    )
+
+
+def _reference(block, residual, old_gates, norm, down, gate, up):
+    updated = (
+        residual.float().unflatten(-1, (4, 2560))
+        + block.float()[:, None] * old_gates[:, :, None]
+    ).to(torch.bfloat16)
+    x = updated.float()
+    x = (x * (x.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()).flatten(1)
+    normed = (x * (1 + norm.float())).to(torch.bfloat16)
+    hidden = F.linear(normed.float(), down.float()).to(torch.bfloat16)
+    hidden = F.silu((hidden.float() / 4).to(torch.bfloat16).float()).to(torch.bfloat16)
+    mix = F.linear(hidden.float(), up.float()).sigmoid() * normed.float()
+    mixed = mix.unflatten(-1, (4, 2560)).mean(dim=-2).to(torch.bfloat16)
+    gates = 2 * (F.linear(normed.float(), gate.float()) / 4).sigmoid()
+    return updated.flatten(1), normed, mixed, gates
+
+
+def _check(actual, args):
+    assert actual is not None
+    expected = _reference(*args)
+    for observed, ref in zip(actual, expected):
+        torch.testing.assert_close(observed, ref, rtol=0.02, atol=0.007)
+
+
+@pytest.mark.parametrize("rows", [1, 32, 33, 64, 65, 117, 118, 128])
+@torch.inference_mode()
+def test_gated_hc_all_outputs(fused_hc, rows):
+    args = _inputs(rows)
+    owner = SimpleNamespace()
+    for _ in range(2):
+        _check(fused_hc(*args, owner), args)
+        args[0].neg_()
+
+
+@torch.inference_mode()
+def test_gated_hc_cold_capture_fallback_and_warm_replay(fused_hc):
+    args = _inputs(33)
+    owner = SimpleNamespace()
+    stream = torch.cuda.Stream()
+    stream.wait_stream(torch.cuda.current_stream())
+    cold = torch.cuda.CUDAGraph()
+    with torch.cuda.graph(cold, stream=stream):
+        assert fused_hc(*args, owner) is None
+        # Capture a small operation even when the fused path declines.
+        cold_output = args[0] + 1
+    cold.replay()
+    torch.testing.assert_close(cold_output, args[0] + 1)
+
+    with torch.cuda.stream(stream):
+        assert fused_hc(*args, owner) is not None
+    torch.cuda.current_stream().wait_stream(stream)
+    graph = torch.cuda.CUDAGraph()
+    with torch.cuda.graph(graph, stream=stream):
+        actual = fused_hc(*args, owner)
+    for _ in range(3):
+        args[0].neg_()
+        args[1].mul_(0.75)
+        graph.replay()
+        _check(actual, args)
+
+
+@torch.inference_mode()
+def test_sail_combine_fallback_reuses_prepared_gates(fused_hc):
+    from sglang.srt.layers.hyperconnection import (
+        GatedResidual,
+        HyperConnectionConfig,
+        _HCPreparedMix,
+    )
+
+    mixer = GatedResidual(
+        HyperConnectionConfig(hidden_size=2560), use_mix=False, use_combine=False
+    )
+    block = torch.randn((3, 5120), device="cuda", dtype=torch.bfloat16)[:, ::2]
+    residual = torch.randn((3, 10240), device="cuda", dtype=torch.bfloat16)
+    gates = torch.tensor([0.0, 0.5, 1.0, 2.0], device="cuda", dtype=torch.float32)
+    gates = gates.repeat(3, 1)
+    _, state = mixer.mix(
+        residual, _HCPreparedMix(mixer, residual, residual, block, gates)
+    )
+
+    def combine():
+        result, normalized = mixer.combine_and_normalize(block, state, None)
+        assert normalized is None
+        return result
+
+    def reference():
+        result = torch.addcmul(
+            residual.float().view(3, 4, 2560),
+            block.float()[:, None],
+            gates[:, :, None],
+        )
+        return result.flatten(1).to(torch.bfloat16)
+
+    torch.testing.assert_close(combine(), reference(), rtol=0, atol=0)
+    graph = torch.cuda.CUDAGraph()
+    with torch.cuda.graph(graph):
+        actual = combine()
+    block.neg_()
+    gates.mul_(0.5)
+    graph.replay()
+    torch.testing.assert_close(actual, reference(), rtol=0, atol=0)
+
+
+if __name__ == "__main__":
+    raise SystemExit(pytest.main([__file__, "-v"]))
diff --git a/test/registered/unit/kernels/test_kernels_namespace.py b/test/registered/unit/kernels/test_kernels_namespace.py
--- a/test/registered/unit/kernels/test_kernels_namespace.py
+++ b/test/registered/unit/kernels/test_kernels_namespace.py
@@ -51,6 +51,97 @@ def test_decode_state_and_gate_kernels_are_discoverable(op, target):
     assert attr in _module_level_names(module)


+@pytest.mark.parametrize(
+    "op,backend,target,available_with_40_sms",
+    [
+        (
+            "attention.sparse_qsa_flashattn",
+            KernelBackend.AOT,
+            "sglang.kernels.ops.attention.qsa_flashattn:sparse_qsa_flashattn",
+            True,
+        ),
+        (
+            "attention.qsa_fp8_grouped_mqa_decode",
+            KernelBackend.TILELANG,
+            (
+                "sglang.kernels.ops.attention.qsa_fp8_grouped_mqa:"
+                "qsa_fp8_grouped_mqa_decode"
+            ),
+            True,
+        ),
+        (
+            "gemm.run_gated_hc",
+            KernelBackend.TRITON,
+            "sglang.kernels.ops.gemm.hc_gated_mega:run_gated_hc",
+            False,
+        ),
+    ],
+)
+def test_sail_decode_kernel_inventory(op, backend, target, available_with_40_sms):
+    devices = [
+        PlatformInfo(
+            device_type="cuda",
+            cuda_arch_major=8,
+            cuda_arch_minor=9,
+            cuda_device_name=name,
+            cuda_sm_count=sms,
+        )
+        for name, sms in (("ZW PPU", 39), ("ZW PPU", 40), ("NVIDIA", 39))
+    ]
+    spec = K.select_kernel(op, backend)
+    assert spec.target == target
+    assert spec.is_available(devices[0])
+    assert spec.is_available(devices[1]) is available_with_40_sms
+    assert not spec.is_available(devices[2])
+    assert not spec.is_available(
+        PlatformInfo(
+            device_type="cuda",
+            cuda_arch_major=8,
+            cuda_arch_minor=0,
+            cuda_device_name="ZW PPU",
+            cuda_sm_count=39,
+        )
+    )
+    assert not spec.is_available(_CPU)
+    module, attr = target.split(":")
+    assert attr in _module_level_names(module)
+
+
+@pytest.mark.parametrize(
+    "is_sail,device_sm,is_sm90,expected",
+    [
+        (False, 80, False, False),
+        (True, 80, False, False),
+        (True, 89, False, True),
+        (False, 90, True, True),
+    ],
+)
+def test_qsa_native_fp8_scoring_requires_supported_device(
+    is_sail, device_sm, is_sm90, expected
+):
+    import torch
+
+    from sglang.srt.layers.attention.qsa.mqa import _tilelang_scoring_dtype
+    from sglang.srt.runtime_context import override_platform
+
+    fp8 = SimpleNamespace(dtype=torch.float8_e4m3fn)
+    bf16 = SimpleNamespace(dtype=torch.bfloat16)
+    with override_platform(
+        is_sail=is_sail,
+        is_cuda=True,
+        device_sm=device_sm,
+        is_sm90=is_sm90,
+        is_sm100=False,
+        is_sm120=False,
+    ):
+        assert _tilelang_scoring_dtype(bf16, bf16) == torch.bfloat16
+        if expected:
+            assert _tilelang_scoring_dtype(fp8, fp8) == torch.float8_e4m3fn
+        else:
+            with pytest.raises(ValueError, match="Native FP8 QSA MQA requires"):
+                _tilelang_scoring_dtype(fp8, fp8)
+
+
 def test_single_backend_resolves_without_backend():
     assert (
         K.select_kernel("kvcache.reshape_and_cache_flash").backend
diff --git a/test/registered/unit/models/test_qwen4_exp_pipeline_parallel.py b/test/registered/unit/models/test_qwen4_exp_pipeline_parallel.py
--- a/test/registered/unit/models/test_qwen4_exp_pipeline_parallel.py
+++ b/test/registered/unit/models/test_qwen4_exp_pipeline_parallel.py
@@ -4,6 +4,7 @@ from unittest.mock import Mock, patch

 import torch

+from sglang.srt.model_executor.forward_mode import ForwardMode
 from sglang.srt.models import qwen4_exp, qwen4_exp_mtp
 from sglang.test.ci.ci_register import register_cpu_ci
 from sglang.test.test_utils import CustomTestCase
@@ -15,10 +16,13 @@ class TestQwenExpContextParallelRows(CustomTestCase):
     def setUp(self):
         self.hidden = torch.arange(8).reshape(4, 2)
         self.positions = torch.arange(4)
-        self.batch = SimpleNamespace(mm_input_embeds=None)
+        self.batch = SimpleNamespace(
+            mm_input_embeds=None, logical_forward_mode=ForwardMode.EXTEND
+        )
         self.model = SimpleNamespace(
             pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=False),
             has_ple=False,
+            _use_hc_mega=False,
             start_layer=0,
             end_layer=0,
         )
diff --git a/test/registered/unit/models/test_qwen4_exp_ppu_decode_moe.py b/test/registered/unit/models/test_qwen4_exp_ppu_decode_moe.py
--- a/test/registered/unit/models/test_qwen4_exp_ppu_decode_moe.py
+++ b/test/registered/unit/models/test_qwen4_exp_ppu_decode_moe.py
@@ -6,10 +6,11 @@ from unittest.mock import patch
 import pytest
 import torch

-from sglang.srt.runtime_context import get_context, get_disagg
-from sglang.test.ci.ci_register import register_cpu_ci
+from sglang.srt.runtime_context import get_context, get_disagg, get_exec
+from sglang.test.ci.ci_register import register_cpu_ci, register_ppu_ci

 register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


 @pytest.fixture(autouse=True)
@@ -97,6 +98,231 @@ def test_mega_moe_model_forward_applies_shared_gate_once(mode, has_shared, rows)
     torch.testing.assert_close(actual, expected, rtol=0, atol=0)


+@pytest.mark.parametrize(
+    "ppu,role,enabled,memory_saver,attn_tp,attn_cp,device_supported,expected",
+    [
+        (True, "decode", True, False, 1, 1, True, True),
+        (True, "null", True, False, 1, 1, True, True),
+        (True, "prefill", True, False, 1, 1, True, False),
+        (True, "decode", False, False, 1, 1, True, False),
+        (False, "decode", True, False, 1, 1, True, False),
+        (True, "decode", True, True, 1, 1, True, False),
+        (True, "decode", True, False, 2, 1, True, False),
+        (True, "decode", True, False, 1, 2, True, False),
+        (True, "decode", True, False, 1, 1, False, False),
+    ],
+)
+def test_qwen4_mega_hc_declares_startup_weight_update_guard(
+    monkeypatch,
+    ppu,
+    role,
+    enabled,
+    memory_saver,
+    attn_tp,
+    attn_cp,
+    device_supported,
+    expected,
+):
+    from sglang.srt.model_executor.model_runner_components.weight_updater import (
+        _unsupported_derived_weight_cache_error,
+    )
+    from sglang.srt.models import qwen4_exp as qwen
+
+    def bare_model(model, *args):
+        torch.nn.Module.__init__(model)
+        model.layers = torch.nn.ModuleList([])
+        model._start_layer = model._end_layer = 0
+        model.pp_group = NS(is_last_rank=False)
+
+    monkeypatch.setattr(qwen.Qwen4ExpModel.__bases__[0], "__init__", bare_model)
+    monkeypatch.setattr(qwen, "_is_sail", ppu)
+    monkeypatch.setattr(qwen, "_hc_mega_devices_supported", lambda: device_supported)
+    monkeypatch.setattr(
+        qwen, "get_parallel", lambda: NS(attn_tp_size=attn_tp, attn_cp_size=attn_cp)
+    )
+    monkeypatch.setenv("SGLANG_SAIL_GATED_HC_MEGA", str(int(enabled)))
+    config = NS(hc_count=4, hidden_size=2560, hc_lowrank=320, rms_norm_eps=1e-6)
+    with (
+        get_disagg().override(disaggregation_mode=role),
+        get_exec().features.override(enable_memory_saver=memory_saver),
+    ):
+        model = qwen.Qwen4ExpModel(config)
+    reason = _unsupported_derived_weight_cache_error(model)
+    assert model._use_hc_mega is expected
+    assert bool(reason and "SAIL Gated HC Mega" in reason) is expected
+
+
+@pytest.mark.parametrize(
+    "local_supported,peer_supported", [(True, True), (True, False), (False, True)]
+)
+def test_hc_mega_disables_uniformly_when_any_device_is_unsupported(
+    monkeypatch, local_supported, peer_supported
+):
+    from sglang.kernels.ops.gemm import hc_gated_mega
+    from sglang.srt.models import qwen4_exp as qwen
+
+    cpu_group = object()
+    monkeypatch.setattr(
+        qwen,
+        "get_parallel",
+        lambda: NS(world_group=NS(world_size=2, cpu_group=cpu_group)),
+    )
+    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
+    monkeypatch.setattr(
+        hc_gated_mega, "gated_hc_device_supported", lambda _: local_supported
+    )
+
+    def all_reduce(flag, *, op, group):
+        assert flag.device.type == "cpu"
+        assert op == torch.distributed.ReduceOp.MIN
+        assert group is cpu_group
+        if not peer_supported:
+            flag.zero_()
+
+    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
+    assert qwen._hc_mega_devices_supported() is (local_supported and peer_supported)
+
+
+def test_hc_mega_checks_device_before_preparing_gate(monkeypatch):
+    from sglang.kernels.ops.gemm import hc_gated_mega
+    from sglang.srt.layers import hyperconnection as hc
+
+    norm = NS(variance_epsilon=1e-6, group_size=2560)
+    next_mixer = NS(hc_norm=norm, config=NS(hc_lowrank=320), hc_count=4)
+    block = NS(
+        shape=(1, 2560),
+        is_cuda=True,
+        dtype=torch.bfloat16,
+        device=NS(index=0),
+    )
+    residual = torch.empty((1, 10240), dtype=torch.bfloat16)
+    combined = object()
+    mixer = NS(
+        hc_count=4,
+        hidden_size=2560,
+        block_inject_weight=NS(weight=torch.empty(4, 10240)),
+        _gate_stream=None,
+        _scattered_comm=None,
+        combine=lambda *_: combined,
+    )
+
+    def unexpected_launch(*args, **kwargs):
+        raise AssertionError("unsupported device reached the fused HC path")
+
+    monkeypatch.setattr(hc, "_is_sail", True)
+    monkeypatch.setattr(hc.F, "linear", unexpected_launch)
+    monkeypatch.setattr(hc_gated_mega, "run_gated_hc", unexpected_launch)
+    with (
+        torch.inference_mode(),
+        patch.object(
+            hc_gated_mega, "gated_hc_device_supported", return_value=False
+        ) as supported,
+    ):
+        actual = hc.GatedResidual.combine_and_normalize(
+            mixer, block, (residual, residual, None), norm, next_mixer=next_mixer
+        )
+    supported.assert_called_once_with(0)
+    assert actual == (combined, None)
+
+
+def test_hc_prepared_mix_requires_owner_and_residual_identity(monkeypatch):
+    from sglang.srt.layers.hyperconnection import (
+        GatedResidual,
+        HyperConnectionConfig,
+        _HCPreparedMix,
+    )
+
+    config = HyperConnectionConfig(hidden_size=2)
+    mixer, other = (GatedResidual(config, use_combine=False) for _ in range(2))
+    residual = torch.zeros((1, 8), dtype=torch.bfloat16)
+    mixed = torch.ones((1, 2), dtype=torch.bfloat16)
+    gates = torch.ones((1, 4), dtype=torch.float32)
+    prepared = _HCPreparedMix(mixer, residual, residual, mixed, gates)
+    fallback = torch.zeros_like(mixed)
+    for owner in (mixer, other):
+        monkeypatch.setattr(owner, "_mix_compute", lambda *args: fallback)
+    actual, (_, normed, reused_gates) = mixer.mix(residual, prepared)
+    assert actual is mixed and normed is residual and reused_gates is gates
+    assert other.mix(residual, prepared)[0] is fallback
+    assert mixer.mix(residual.clone(), prepared)[0] is fallback
+
+
+@pytest.mark.parametrize("rows", [0, 16, 192, 193])
+@torch.inference_mode()
+def test_ppu_verify_shared_expert_stream_gate_and_replay(monkeypatch, rows):
+    from sglang.kernels.ops.moe import shared_gate_finalize
+    from sglang.srt.layers.moe import mega_moe
+    from sglang.srt.layers.moe.topk import StandardTopKOutput
+    from sglang.srt.model_executor.forward_mode import ForwardMode
+    from sglang.srt.models import qwen2_moe as qwen
+    from sglang.srt.utils.device import is_sail
+
+    if not is_sail():
+        pytest.skip("requires SAIL PPU streams")
+
+    torch.manual_seed(29)
+    block = qwen.Qwen2MoeSparseMoeBlock.__new__(qwen.Qwen2MoeSparseMoeBlock)
+    torch.nn.Module.__init__(block)
+    block.experts = NS()
+    block.shared_expert = torch.nn.Identity()
+    block.shared_expert_gate = torch.nn.Linear(
+        16, 1, bias=False, device="cuda", dtype=torch.bfloat16
+    )
+    block.alt_stream = torch.cuda.Stream()
+    block.enable_shared_expert_fusion = False
+    block._ppu_shared_expert_overlap = block._decode_shared_gate_fusion = True
+    block._mega_hidden_size = block._mega_intermediate_size = 16
+    block._mega_top_k = 1
+    block.gate = lambda x: (x, None)
+    block.topk = lambda x, logits: StandardTopKOutput(
+        x.new_ones((rows, 1)), x.new_zeros((rows, 1), dtype=torch.int32), logits
+    )
+    hidden = torch.randn(rows, 16, device="cuda", dtype=torch.bfloat16)
+    batch = NS(forward_mode=ForwardMode.TARGET_VERIFY)
+    shared_on_aux = []
+    gate_finalized_on_aux = []
+    finalize = shared_gate_finalize.sigmoid_gate_mul_add_bf16
+
+    def shared(x, *, apply_gate):
+        assert not apply_gate
+        shared_on_aux.append(torch.cuda.current_stream() == block.alt_stream)
+        return x + 0.25
+
+    def finalize_once(main, shared_out, gate):
+        gate_finalized_on_aux.append(torch.cuda.current_stream() == block.alt_stream)
+        return finalize(main, shared_out, gate)
+
+    block._forward_shared_experts = shared
+    monkeypatch.setattr(mega_moe, "is_mega_moe_experts_ready", lambda _: True)
+    monkeypatch.setattr(mega_moe, "_mega_moe_mma_type", lambda _: "fp4xfp4")
+    monkeypatch.setattr(
+        mega_moe, "run_mega_routed_experts", lambda _, x, *a, **kw: x * 0.5 + 1
+    )
+    monkeypatch.setattr(
+        shared_gate_finalize, "sigmoid_gate_mul_add_bf16", finalize_once
+    )
+
+    def forward(enable):
+        monkeypatch.setenv("SGLANG_SAIL_QWEN_MEGAMOE_OVERLAP", str(int(enable)))
+        shared_on_aux.clear()
+        gate_finalized_on_aux.clear()
+        result = block._forward_mega_moe(hidden, batch)
+        assert shared_on_aux == ([enable and rows <= 192] if rows else [])
+        assert gate_finalized_on_aux == ([False] if rows else [])
+        return result
+
+    reference = forward(False)
+    torch.testing.assert_close(forward(True), reference, rtol=0, atol=0)
+    if rows == 16:
+        graph = torch.cuda.CUDAGraph()
+        with torch.cuda.graph(graph):
+            actual = forward(True)
+        for _ in range(3):
+            hidden.neg_()
+            graph.replay()
+            torch.testing.assert_close(actual, forward(False), rtol=0, atol=0)
+
+
 if __name__ == "__main__":
     import sys
~~~~~~
