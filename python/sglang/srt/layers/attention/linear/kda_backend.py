import importlib.util
import os
from typing import Optional, Tuple, Union

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention import kda_fused_decode
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_fn,
    causal_conv1d_update,
    gather_verify_output,
    pad_verify_input,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    ragged_verify_dense_scatter_indices as ragged_verify_dense_scatter_indices,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear.kda_prefill_graph import (
    KDAPrefillGraphMetadata,
    KDAPrefillTrackRows,
    build_track_rows,
    kda_extend_in_graph,
)
from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
    build_fused_accept_indices,
)
from sglang.srt.layers.attention.linear.kernels.kda_flashkda import (
    _IS_SAIL,
    FlashKDAKernel,
    _pla_flashkda_fwd,
    _pla_fused_conv_forward,
    _pla_fused_conv_packed,
    _pla_prefill_offsets,
    _pla_tc03_load,
    _pla_try_fused_conv_packed,
    _prefill_history_mode,
    _tc03_split_indexed,
    ppu_pla_prefill_gate_open,
)
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnKernelBackend,
    build_verify_intermediate_state_indices,
    select_verify_intermediate_state_indices,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.layers.dp_attention import get_cuda_graph_max_batch_size
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.utils import (
    get_pla_op,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_npu,
    is_sail,
    print_info_once,
    rank0_log,
)

# KDA always uses the triton causal_conv1d_fn (no CUDA override).
# Only causal_conv1d_update needs platform-specific overrides for decode.
if is_npu():
    from sgl_kernel_npu.mamba.causal_conv1d import causal_conv1d_update_npu

    causal_conv1d_update = causal_conv1d_update_npu
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_update_cpu

    causal_conv1d_update = causal_conv1d_update_cpu

from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_platform,
    get_spec,
    mamba_cache_chunk_size,
)

_fused_conv1d_route = None
if _pla_fused_conv_forward is not None:
    try:
        from pla.prefill.flashkdapro._tc03 import (
            _fused_conv1d_route,
            _is_tc03_device,
            _supports_fused_conv1d_offsets,
        )
    except ImportError:
        # Older PLA builds still use the original eligibility helper.
        _fused_conv1d_route = None

_fused32_shape_allows_conv = None
if _fused_conv1d_route is not None and _pla_tc03_load is not None:
    try:
        from pla.prefill.flashkdapro._tc03 import _fused32_shape_allows_conv
    except ImportError:
        pass


def _validate_flashinfer_kda_prefill(
    *,
    chunk_size: int,
    enable_two_batch_overlap: bool,
    prefill_cuda_graph_backend: CudaGraphBackend,
) -> None:
    if chunk_size <= 0 or chunk_size % 32:
        raise ValueError(
            "FlashInfer KDA checkpoint interval must be positive and divisible by 32"
        )
    if enable_two_batch_overlap:
        raise ValueError("FlashInfer KDA prefill does not support two-batch overlap")
    if prefill_cuda_graph_backend == CudaGraphBackend.FULL:
        raise ValueError(
            "FlashInfer KDA prefill requires eager linear attention; use disabled or breakable prefill CUDA graphs"
        )


def flashinfer_kda_prefill_default(model_runner: ModelRunner) -> Optional[str]:
    """Default safe-gate KDA prefill to FlashInfer on SM100/SM103."""
    from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
    from sglang.srt.configs.hybrid_arch import hybrid_kda_config

    config = hybrid_kda_config(model_runner.model_config)
    lower_bound = (
        config.kda_lower_bound
        if isinstance(config, BailingHybridConfig)
        else config.linear_attn_config.get("gate_lower_bound")
    )
    execution = get_exec()
    if (
        lower_bound is not None
        and execution.mamba.linear_attn_backend == "triton"
        and not execution.deterministic.enable_deterministic_inference
        and not execution.overlap.enable_two_batch_overlap
        and execution.graph.cuda_graph_config.prefill.backend != CudaGraphBackend.FULL
        and is_cuda()
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    ):
        return "flashinfer"
    return None


def needs_intermediate_states(
    track_ssm: bool, track_ssm_h_src: Optional[torch.Tensor]
) -> bool:
    """Whether an extend batch must run a kernel that emits per-chunk states.

    ``track_ssm_h_src`` carries one row per chunk-unaligned tracked sequence
    (see ``MambaAttnBackendBase._init_track_ssm_indices``). Chunk-aligned
    tracked sequences snapshot the final state from ``ssm_states`` instead, so
    for them the intermediate states are never read and must not be requested
    -- asking for them forces kernels that cannot emit ``h`` (e.g. the PPU PLA
    FlashKDA path) onto the Triton fallback.
    """
    return bool(
        track_ssm and track_ssm_h_src is not None and track_ssm_h_src.numel() > 0
    )


def ppu_pla_prefill_default(model_config) -> Optional[str]:
    """This runner's PPU prefill default: the SAIL PLA kernel for KDA models.

    Returned as a *per-runner default* (fed into
    ``resolve_linear_attn_backends(prefill_default=...)``) rather than written
    into the process-wide ``--linear-attn-prefill-backend`` value, because a
    target and its speculative draft coexist in one process and can want
    different prefill kernels. KDA target models opt in here; a draft runner
    whose model is GDN keeps its own backend (GDNKernelDispatcher has no
    FlashKDA prefill kernel and rejects it). An explicit
    ``--linear-attn-prefill-backend`` still wins over this default.
    """
    if not is_sail():
        return None
    # The SAIL PLA master gate guards the PLA kernels (same gate as decode).
    if get_pla_op("pla.prefill.flashkdapro", "flashkda_fwd") is None:
        return None
    try:
        hf_config = model_config.hf_config
    except Exception:  # noqa: BLE001 - resolution must not fail on this probe
        return None
    from sglang.srt.configs.model_config import uses_kda_attention

    if not uses_kda_attention(hf_config):
        return None
    return "flashkda"


class KDAKernelDispatcher:
    """Dispatches KDA kernel calls to the appropriate backend per mode."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
        verify_backend: LinearAttnKernelBackend,
    ):
        if is_sail():
            if (
                not decode_backend.is_triton()
                or not (prefill_backend.is_triton() or prefill_backend.is_flashkda())
                or not verify_backend.is_triton()
            ):
                rank0_log(
                    "SAIL KDA only supports fused decode and FlashKDA prefill; "
                    "using Triton for unsupported backends."
                )
            decode_backend = LinearAttnKernelBackend.TRITON
            if not prefill_backend.is_flashkda():
                prefill_backend = LinearAttnKernelBackend.TRITON
            verify_backend = LinearAttnKernelBackend.TRITON

        self.verify_backend = verify_backend
        self.prefill_backend = prefill_backend
        triton_kernel = TritonKDAKernel()
        self.triton_kernel = triton_kernel
        helion_kernel = None
        if (
            decode_backend.is_helion()
            or prefill_backend.is_helion()
            or verify_backend.is_helion()
        ):
            if not is_cuda():
                raise ValueError("KDA Helion backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_helion import (
                HelionKDAKernel,
            )

            helion_kernel = HelionKDAKernel(
                triton_fallback=triton_kernel,
                enable_decode=decode_backend.is_helion(),
                enable_prefill=prefill_backend.is_helion(),
            )

        if decode_backend.is_triton():
            self.decode_kernel = triton_kernel
        elif decode_backend.is_helion():
            assert helion_kernel is not None
            self.decode_kernel = helion_kernel
        elif decode_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("KDA CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_cutedsl import (
                CuteDSLKDAKernel,
            )

            self.decode_kernel = CuteDSLKDAKernel()
        elif decode_backend.is_flashinfer():
            # FlashInfer recurrent_kda: SM100 decode + MTP (target_verify).
            if not is_cuda():
                raise ValueError("KDA FlashInfer backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
                FlashInferKDAKernel,
            )

            self.decode_kernel = FlashInferKDAKernel()
        else:
            raise ValueError(
                f"Unsupported KDA decode backend: {decode_backend}. "
                "KDA supports 'triton', 'helion', 'cutedsl', or 'flashinfer'."
            )

        # target_verify kernel, selected via --linear-attn-verify-backend (defaults
        # to follow decode: flashinfer -> recurrent_kda, else triton).
        #   triton: fused chain + tree (retrieve_parent_token) verify; the reference
        #     the KDA correctness tests assert against.
        #   flashinfer: recurrent_kda (SM100, chain only); reuses the decode kernel
        #     when decode is also flashinfer.
        #   helion: recurrent chain + tree verify with per-candidate snapshots.
        #   nv_cutedsl: fused Kimi-K3/DSpARK dense verify.
        if verify_backend.is_triton():
            self.verify_kernel = triton_kernel
        elif verify_backend.is_helion():
            assert helion_kernel is not None
            self.verify_kernel = helion_kernel
        elif verify_backend.is_flashinfer():
            if decode_backend.is_flashinfer():
                self.verify_kernel = self.decode_kernel
            else:
                if not is_cuda():
                    raise ValueError("KDA FlashInfer verify backend requires CUDA")
                from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
                    FlashInferKDAKernel,
                )

                self.verify_kernel = FlashInferKDAKernel()
        elif verify_backend.is_nv_cutedsl():
            self.verify_kernel = triton_kernel
        elif verify_backend.is_custom():
            # Future custom KDA verify kernel plugs in here.
            raise NotImplementedError(
                "--linear-attn-verify-backend custom: no custom KDA verify kernel "
                "is registered yet."
            )
        else:
            raise ValueError(
                f"Unsupported KDA verify backend: {verify_backend}. "
                "KDA verify supports 'triton', 'helion', 'nv_cutedsl', or 'flashinfer'."
            )

        if prefill_backend.is_triton():
            self.extend_kernel = triton_kernel
        elif prefill_backend.is_helion():
            assert helion_kernel is not None
            self.extend_kernel = helion_kernel
        elif prefill_backend.is_flashkda():
            self.extend_kernel = FlashKDAKernel()
        elif prefill_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("KDA FlashInfer prefill backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill import (
                FlashInferKDAPrefillKernel,
            )

            self.extend_kernel = FlashInferKDAPrefillKernel()
        elif prefill_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("KDA CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_cutedsl import (
                CuteDSLKDAKernel,
            )

            cutedsl_kernel = CuteDSLKDAKernel()
            if cutedsl_kernel.supports_prefill:
                # SM100 chunk prefill pipeline.
                self.extend_kernel = cutedsl_kernel
            else:
                # CuTe DSL prefill kernels need SM10x (tcgen05); elsewhere
                # fall back to the Triton chunk kernel.
                self.extend_kernel = triton_kernel
                rank0_log(
                    "KDA cutedsl prefill needs SM100; falling back to Triton extend."
                )
        elif prefill_backend.is_ptx_kda():
            if not is_cuda():
                raise ValueError("PTX KDA prefill backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_ptx import PtxKDAKernel

            ptx_kda_kernel = PtxKDAKernel()
            if ptx_kda_kernel.supports_prefill:
                self.extend_kernel = ptx_kda_kernel
            else:
                self.extend_kernel = triton_kernel
                rank0_log(
                    "PTX KDA prefill needs SM100 or SM103; falling back to Triton "
                    "extend."
                )
        elif prefill_backend.is_nvidia_kda():
            if not is_cuda():
                raise ValueError("NVIDIA KDA prefill backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_nvidia import (
                NvidiaKDAKernel,
            )

            nvidia_kda_kernel = NvidiaKDAKernel()
            if nvidia_kda_kernel.supports_prefill:
                self.extend_kernel = nvidia_kda_kernel
            else:
                self.extend_kernel = triton_kernel
                rank0_log(
                    "NVIDIA KDA prefill needs SM100; falling back to Triton extend."
                )
        else:
            raise ValueError(
                f"Unsupported KDA prefill backend: {prefill_backend}. "
                "KDA supports 'triton', 'helion', 'flashinfer', 'flashkda', 'cutedsl', "
                "'nvidia_kda', or 'ptx_kda' (cutedsl/nvidia_kda prefill need "
                "SM100, ptx_kda SM100 or SM103)."
            )

        self.supports_packed_decode = getattr(
            self.decode_kernel, "supports_packed_decode", False
        )
        self.supports_packed_decode_safe_gate = getattr(
            self.decode_kernel, "supports_packed_decode_safe_gate", False
        )

        extend_name = self.extend_kernel.__class__.__name__
        if is_sail() and extend_name == "FlashKDAKernel":
            # On PPU the FlashKDA backend interface is served by SAIL PLA.
            extend_name += "(PLA)"
        rank0_log(
            f"KDA kernel dispatcher: decode={self.decode_kernel.__class__.__name__}, "
            f"verify={self.verify_kernel.__class__.__name__}, "
            f"extend={extend_name} "
            f"packed_decode={self.supports_packed_decode}"
        )

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """Attempt packed decode. Returns output tensor or None if the decode
        kernel does not support packed decode."""
        if not self.supports_packed_decode:
            return None
        return self.decode_kernel.packed_decode(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            **kwargs,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        if lower_bound is not None and not isinstance(
            self.decode_kernel, TritonKDAKernel
        ):
            raise NotImplementedError(
                f"lower_bound (safe gate) is only supported by TritonKDAKernel; "
                f"got {self.decode_kernel.__class__.__name__}."
            )
        return self.decode_kernel.decode(
            q,
            k,
            v,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            lower_bound=lower_bound,
            **kwargs,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: Optional[torch.Tensor],
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        """MTP verification routed to the explicitly selected verify backend."""
        if (
            lower_bound is not None
            and not isinstance(self.verify_kernel, TritonKDAKernel)
            and not getattr(self.verify_kernel, "supports_safe_gate_verify", False)
        ):
            raise NotImplementedError(
                "lower_bound (safe gate) target verify is not supported by "
                f"{self.verify_kernel.__class__.__name__}."
            )
        return self.verify_kernel.target_verify(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
            lower_bound=lower_bound,
            # Forward extras (e.g. the fused ring-write cache_ring/replayssm_*).
            **kwargs,
        )

    def effective_extend_kernel(
        self, lower_bound: Optional[float], num_tokens: int, num_seqs: int = 1
    ):
        """The packed FlashInfer prefill kernel requires more than one token per
        sequence. A batch where every sequence extends exactly one token (e.g.
        retracted requests re-entering with a fully cached prefix) would fall to
        FlashInfer's grouped recurrent kernel, which only accepts a bf16 state
        pool; the KDA pool is fp32, so route those batches to Triton."""
        kernel = self.extend_kernel
        if self.prefill_backend.is_flashinfer() and num_tokens <= max(num_seqs, 1):
            return self.triton_kernel
        if lower_bound is not None and not getattr(kernel, "supports_safe_gate", True):
            kernel = self.triton_kernel
        return kernel

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        kernel = self.effective_extend_kernel(
            kwargs.get("lower_bound"), q.shape[1], query_start_loc.numel() - 1
        )
        result = kernel.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )
        # Backends disagree on the "no intermediate states" contract: Triton and
        # FlashKDA return a bare output tensor, while CuteDSL always returns
        # ``(out, None)`` even when ``return_intermediate_states`` is False.
        # Normalize here so callers never have to know which kernel ran (an
        # un-normalized tuple used to leak into tensor ops on the CuteDSL path).
        if isinstance(result, tuple):
            return result
        return result, None


def _probe_pla_kda_mtp():
    """Probe optional TC03 KDA MTP verify helpers via `get_pla_op` and warm up `_C`."""
    onorm_fn = get_pla_op("pla.decode.kda", "fuse_kda_mtp_verify_onorm_out")
    varlen_fn = get_pla_op("pla.decode.kda", "fuse_kda_mtp_varlen_verify_out")
    if (
        onorm_fn is not None
        and get_pla_op("pla.decode._C", "kda_onorm_verify_forward") is None
    ):
        onorm_fn = None
    if (
        varlen_fn is not None
        and get_pla_op("pla.decode._C", "kda_varlen_verify_tc03") is None
    ):
        varlen_fn = None
    return onorm_fn, varlen_fn


class KDAAttnBackend(MambaAttnBackendBase):
    """Attention backend for KDA (Kimi Delta Attention) linear attention."""

    # The verify kernel is varlen and the conv path scatters ragged tokens
    # to its dense layout, so ragged verify graphs are supported.
    supports_ragged_verify_graph: bool = True

    # KDA gets graph padding explicitly and never uses ReplaySSM's host-seqlen
    # force-flush path.
    needs_cpu_seq_lens: bool = False

    # Set while a breakable prefill CUDA graph captures or replays a bucket:
    # forward_extend then runs the graph-safe chain on these static tables.
    prefill_graph_metadata: Optional[KDAPrefillGraphMetadata] = None

    # gfx950's one-kernel chain verify (kda_backend_hip), set in __init__.
    _hip_chain_verify_fn = None

    def _create_kernel_dispatcher(self, backends):
        return KDAKernelDispatcher(backends.decode, backends.prefill, backends.verify)

    # Class-level defaults keep __new__-constructed test fixtures valid.
    _pla_kda_onorm_verify = None
    _pla_kda_varlen_verify = None
    _pla_kda_onorm_graph_max_bs: int = 0
    _pla_kda_onorm_graph_verify_steps: int = 0
    _pla_kda_onorm_in_graph: bool = False
    _pla_kda_onorm_in_capture: bool = False
    _pla_kda_onorm_ws_counters: Optional[torch.Tensor] = None
    _pla_kda_onorm_ws_sums: Optional[torch.Tensor] = None
    _pla_kda_onorm_warmup_slots: Optional[torch.Tensor] = None

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.prefill_graph_max_seqs = envs.SGLANG_KDA_PREFILL_GRAPH_MAX_SEQS.get()
        # Needed by the extra_buffer track path: _init_track_conv_indices reads
        # conv_states_shape[-1] as the conv window length (kernel_size - 1).
        # The KDA pool stores conv states as [kernel-1, dim] — transposed vs
        # Mamba2/GDN's [dim, kernel-1] — so expose the transposed shape here.
        self.conv_states_shape = (
            self.state_pool.mamba_cache.conv[0].transpose(-1, -2).shape
        )
        backends = model_runner.linear_attn_backends
        decode_backend = backends.decode
        prefill_backend = backends.prefill
        verify_backend = backends.verify
        # KDA FlashInfer target_verify (recurrent_kda) is chain-only (no tree-ancestor
        # traversal). Reject EAGLE tree verify (topk > 1) early at setup, keyed on the
        # verify backend (not decode). The kernel keeps a per-call
        # retrieve_parent_token backstop that also covers ngram tree.
        speculative_topk = get_spec().speculative_eagle_topk or 1
        if verify_backend.is_flashinfer() and speculative_topk > 1:
            raise ValueError(
                "KDA FlashInfer speculative decoding only supports topk=1 "
                "(EAGLE tree verify / retrieve_parent_token is unsupported)."
            )
        self.kernel_dispatcher = self._create_kernel_dispatcher(backends)
        if prefill_backend.is_flashinfer():
            _validate_flashinfer_kda_prefill(
                chunk_size=self.mamba_chunk_size,
                enable_two_batch_overlap=get_exec().overlap.enable_two_batch_overlap,
                prefill_cuda_graph_backend=get_exec().graph.cuda_graph_config.prefill.backend,
            )
        # One-shot; emitted at the first fused-decode interception below.
        self._fused_override_notice = (
            "K3 fused KDA decode engaged: --linear-attn-decode-backend "
            f"{decode_backend} only picks the fallback kernel for shapes "
            "the fused kernel does not cover."
        )
        self._fused_chain_verify_fn = None
        if (
            envs.SGLANG_OPT_FUSED_KDA_VERIFY.get()
            and verify_backend.is_triton()
            and self.kernel_dispatcher.verify_kernel.supports_fused_chain_verify
        ):
            from sglang.kernels.ops.attention.linear.fused_kda_conv_recurrent_verify import (
                fused_kda_conv_gating_verify,
            )

            self._fused_chain_verify_fn = fused_kda_conv_gating_verify
            rank0_log("KDA fused chain-verify kernel enabled (topk==1 path).")
        if is_gfx95_supported() and verify_backend.is_triton():
            from sglang.srt.layers.attention.linear.kda_backend_hip import (
                kda_chain_verify_gfx950,
            )

            self._hip_chain_verify_fn = kda_chain_verify_gfx950
        if is_gfx95_supported():
            from sglang.kernels.ops.attention.linear import kda_gfx950_prefill

            # Breakable prefill graphs capture the HIP extend; load it before capture.
            kda_gfx950_prefill.preload()
        # Per-request row index into the speculative `intermediate_ssm` scratch,
        # used by the MTP / target_verify path (mirrors GDNAttnBackend). Sized
        # past the pool for attn_tp-padded warmup/MLP-sync batches (see helper).
        self.verify_intermediate_state_indices = (
            build_verify_intermediate_state_indices(
                self.req_to_token_pool.size,
                model_runner.device,
            )
        )
        # Fused-accept spec path (flashinfer recurrent_kda): the next verify
        # seeds itself in-kernel from the accepted checkpoint slot
        # (num_accepted_tokens), so the per-round SSM commit scatter is skipped.
        # accept_lens_pool holds last round's accept length per mamba slot;
        # extend stages fresh requests with 1 (read slot 0). Its presence is the
        # signal that switches the post-verify commit to conv-only.
        if self._can_fuse_accept_state(verify_backend):
            self.accept_lens_pool = torch.ones(
                self.req_to_token_pool.size + 1,
                dtype=torch.int32,
                device=model_runner.device,
            )
        self._pla_kda_onorm_verify, self._pla_kda_varlen_verify = _probe_pla_kda_mtp()
        self._pla_kda_onorm_graph_max_bs = 0
        self._pla_kda_onorm_graph_verify_steps = 0
        self._pla_kda_onorm_in_graph = False
        self._pla_kda_onorm_in_capture = False
        self._pla_kda_onorm_ws_counters = None
        self._pla_kda_onorm_ws_sums = None
        self._pla_kda_onorm_warmup_slots = None

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        self._pla_kda_onorm_graph_max_bs = max(self._pla_kda_onorm_graph_max_bs, max_bs)
        self._pla_kda_onorm_graph_verify_steps = max_num_tokens // max_bs

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self._pla_kda_onorm_in_graph = True
        self._pla_kda_onorm_in_capture = bool(in_capture)

    @staticmethod
    def _can_fuse_accept_state(verify_backend) -> bool:
        """Whether the verify kernel can seed itself from the accepted checkpoint.

        The seed comes from recurrent_kda's ``num_accepted_tokens``, which makes
        the previous round's accepted state addressable in-kernel so the SSM
        state never has to round-trip through the committed pool (`temporal`).
        Hence the keying on the verify backend -- the one that selects the
        target_verify kernel -- and not on decode, which is set separately.

        `temporal` then goes stale between verifies, which is what the remaining
        conditions rule out: each is a reader of the committed state that the
        skipped scatter would starve. Falling short of the contract falls back to
        the commit scatter rather than raising -- this is a capability, not a
        mode. Every condition reads its namespace bag rather than the record:
        these are fields resolution decides, so the record would answer with
        what the operator typed instead of what was decided.
        """
        if not verify_backend.is_flashinfer():
            return False  # only recurrent_kda takes num_accepted_tokens
        if get_spec().speculative_algorithm is None:
            return False  # no verify round, and no intermediate scratch
        if not get_memory().disable_radix_cache:
            return False  # mamba radix tracking snapshots `temporal`
        if get_exec().mamba.enable_linear_replayssm_spec:
            return False  # the ring already owns the verify-round commitment
        if get_disagg().disaggregation_mode != "null":
            return False  # the PD hand-off transfers `temporal`
        return True

    def _fused_accept_indices(
        self,
        *,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        draft_token_num: int,
    ):
        """Slot-indexed verify rows + accept lengths for this forward.

        Every KDA layer of a forward verifies the same requests over the same
        draft window, so the build is hoisted onto the shared forward metadata:
        layer 0 builds, the rest reuse. Under cuda graph the capture then holds
        a single build reading the static slot buffer, instead of one per layer.
        """
        metadata = self.forward_metadata
        if metadata.fused_accept_state_indices is None:
            batch_size = query_start_loc.shape[0] - 1
            (
                metadata.fused_accept_state_indices,
                metadata.fused_accept_num_accepted,
            ) = build_fused_accept_indices(
                slots=cache_indices[:batch_size],
                scratch_steps=intermediate_state_cache.shape[1],
                draft_token_num=draft_token_num,
                accept_lens_pool=self.accept_lens_pool,
            )
        return (
            metadata.fused_accept_state_indices,
            metadata.fused_accept_num_accepted,
        )

    def supports_prefill_graph_extend(self) -> bool:
        return (
            not envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.get()
            and (
                isinstance(self.kernel_dispatcher.extend_kernel, TritonKDAKernel)
                or getattr(
                    self.kernel_dispatcher.extend_kernel,
                    "prefill_graph_wrapper_cls",
                    None,
                )
                is not None
            )
            # Fused-accept staging (flashinfer verify) writes per extend.
            and self.accept_lens_pool is None
        )

    def prefill_graph_extend_active(self) -> bool:
        return self.prefill_graph_metadata is not None

    def init_prefill_graph_metadata(
        self, forward_batch: ForwardBatch
    ) -> KDAPrefillGraphMetadata:
        cache_indices = self._prefill_graph_cache_indices(forward_batch)
        meta = KDAPrefillGraphMetadata.allocate(
            # KDA sees global sequence order, even when CP positions are local.
            num_tokens=forward_batch.extend_num_tokens,
            max_seqs_cap=self.prefill_graph_max_seqs,
            # Any replay of this bucket may carry prefix-cache snapshots (the
            # extra buffer is only on with the radix cache).
            track=get_exec().mamba.enable_mamba_extra_buffer,
            cache_index_dtype=cache_indices.dtype,
            device=self.device,
            flashinfer_wrapper_cls=getattr(
                self.kernel_dispatcher.extend_kernel, "prefill_graph_wrapper_cls", None
            ),
        )
        self._fill_prefill_graph_metadata(
            meta=meta, forward_batch=forward_batch, cache_indices=cache_indices
        )
        return meta

    def refresh_prefill_graph_metadata(
        self, meta: KDAPrefillGraphMetadata, forward_batch: ForwardBatch
    ) -> None:
        self._fill_prefill_graph_metadata(
            meta=meta,
            forward_batch=forward_batch,
            cache_indices=self._prefill_graph_cache_indices(forward_batch),
        )

    def _prefill_graph_cache_indices(self, forward_batch: ForwardBatch):
        # Same slot resolution as MambaAttnBackendBase._forward_metadata.
        cache_indices = self._translate_mamba_indices(
            self.req_to_token_pool.get_mamba_indices(forward_batch.req_pool_indices)
        )
        real_bs = forward_batch._original_batch_size
        if real_bs is not None and real_bs < cache_indices.shape[0]:
            cache_indices = cache_indices.clone()
            cache_indices[real_bs:] = -1
        return cache_indices

    def _fill_prefill_graph_metadata(
        self,
        *,
        meta: KDAPrefillGraphMetadata,
        forward_batch: ForwardBatch,
        cache_indices: torch.Tensor,
    ) -> None:
        if forward_batch.mamba_track_indices is not None:
            # Same one-time in-place translation as the eager metadata path.
            forward_batch.mamba_track_indices = self._translate_mamba_indices(
                forward_batch.mamba_track_indices
            )
        track_rows = None
        if forward_batch.mamba_track_mask is not None:
            assert meta.track, (
                "prefix-cache track batch replayed on a bucket captured without "
                "track tables"
            )
            track_rows = self._prefill_graph_track_rows(forward_batch)
        meta.fill(
            extend_seq_lens=list(forward_batch.extend_seq_lens_cpu),
            cache_indices=cache_indices,
            extend_prefix_lens=forward_batch.extend_prefix_lens,
            track_rows=track_rows,
        )
        if track_rows is None and forward_batch.mamba_track_indices is not None:
            meta.track_dst[: forward_batch.batch_size].copy_(
                forward_batch.mamba_track_indices
            )
        self.prefill_graph_metadata = meta
        self.forward_metadata = ForwardMetadata(
            query_start_loc=meta.cu_seqlens,
            mamba_cache_indices=meta.cache_indices,
            mamba_track_indices=None
            if forward_batch.mamba_track_indices is None
            else meta.track_dst[: forward_batch.batch_size],
        )

    def _prefill_graph_track_rows(
        self, forward_batch: ForwardBatch
    ) -> Optional[KDAPrefillTrackRows]:
        bs = forward_batch.batch_size
        if self._has_cpu_prefill_track_metadata(forward_batch):
            track_mask = list(forward_batch.mamba_prefill_track_mask_cpu)
            track_seq_lens = list(forward_batch.mamba_track_seqlens_cpu)
            extend_prefix_lens = list(forward_batch.extend_prefix_lens_cpu)
        else:
            # The same host copies the eager path takes without CPU metadata.
            track_mask = forward_batch.mamba_track_mask[:bs].tolist()
            track_seq_lens = forward_batch.mamba_track_seqlens[:bs].tolist()
            extend_prefix_lens = forward_batch.extend_prefix_lens[:bs].tolist()
        return build_track_rows(
            track_mask=track_mask,
            track_seq_lens=track_seq_lens,
            extend_seq_lens=list(forward_batch.extend_seq_lens_cpu),
            extend_prefix_lens=extend_prefix_lens,
            state_chunk_size=self.mamba_chunk_size,
            cache_chunk_size=mamba_cache_chunk_size(),
            conv_len=self.conv_states_shape[-1],
            dst=forward_batch.mamba_track_indices,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        # An eager forward never runs on a graph bucket's tables.
        self.prefill_graph_metadata = None
        self._pla_kda_onorm_in_graph = False
        self._pla_kda_onorm_in_capture = False
        super().init_forward_metadata(forward_batch)
        if (
            self.kernel_dispatcher.extend_kernel.wants_int64_query_start_loc
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            self.forward_metadata.query_start_loc_i64 = (
                self.forward_metadata.query_start_loc.to(torch.int64)
            )
        if self.forward_metadata.has_mamba_track_mask:
            if self.forward_metadata.mamba_track_mask_indices is None:
                self.forward_metadata.mamba_track_mask_indices = (
                    forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
                )
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[
                    self.forward_metadata.mamba_track_mask_indices
                ]
            )
            if (
                self.kernel_dispatcher.extend_kernel.uses_state_checkpoints
                and forward_batch.forward_mode.is_extend_without_speculative()
                and self.forward_metadata.track_ssm_h_src is not None
                and self.forward_metadata.track_ssm_h_src.numel() > 0
            ):
                from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill import (
                    build_flashinfer_kda_checkpoint_plan,
                )

                assert self._has_cpu_prefill_track_metadata(forward_batch), (
                    "FlashInfer KDA checkpoints require host prefill tracking metadata"
                )
                build_flashinfer_kda_checkpoint_plan(
                    forward_batch,
                    self.forward_metadata,
                    self.device,
                    self.mamba_chunk_size,
                )

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        # ReplaySSM is mostly a GDN bandwidth optimization. It remains wired for
        # KDA correctness paths, but packed decode is faster for KDA today.
        replayssm_write_pos = getattr(
            self.forward_metadata, "replayssm_write_pos", None
        )
        replayssm_force_flush = getattr(
            self.forward_metadata, "replayssm_force_flush", None
        )
        replayssm_d = layer_cache.replayssm_d
        replayssm_k = layer_cache.replayssm_k
        replayssm_g = layer_cache.replayssm_g

        deferred_f_b = bool(getattr(layer, "_k3_deferred_f_b", False))
        if replayssm_d is None and deferred_f_b and is_gfx95_supported():
            fused_static = getattr(layer, "_k3_hip_fused_decode_args", None)
            fused_backend = getattr(layer, "_k3_hip_fused_decode_backend", "")
            fused_ops = getattr(layer, "_k3_hip_fused_decode_ops", None)
            onorm_gate = getattr(layer, "_k3_onorm_gate", None)
            if fused_static is not None and onorm_gate is not None:
                f_b_weight, norm_weight, norm_eps, a_log = fused_static
                conv_state_view = conv_states.transpose(-1, -2)
                output_gate = onorm_gate.view(
                    onorm_gate.shape[0], layer.num_v_heads, layer.head_v_dim
                )
                out = mixed_qkv.new_empty(
                    (1, mixed_qkv.shape[0], layer.num_v_heads, layer.head_v_dim)
                )
                if fused_ops is not None and fused_ops.covered(
                    a,
                    f_b_weight,
                    mixed_qkv,
                    b,
                    conv_state_view,
                    ssm_states,
                    cache_indices,
                    output_gate,
                    norm_weight,
                ):
                    core_attn_out = fused_ops.run(
                        f_a=a,
                        f_b_weight=f_b_weight,
                        mixed_qkv=mixed_qkv,
                        conv_weight=layer.conv_weights,
                        conv_state=conv_state_view,
                        raw_beta=b,
                        A_log=a_log,
                        dt_bias=layer.dt_bias,
                        lower_bound=float(layer.lower_bound),
                        state=ssm_states,
                        state_indices=cache_indices,
                        output_gate=output_gate,
                        norm_weight=norm_weight,
                        norm_eps=norm_eps,
                        out=out,
                    )
                else:
                    core_attn_out = None
                    if not getattr(KDAAttnBackend, "_hip_fused_reject_logged", False):
                        KDAAttnBackend._hip_fused_reject_logged = True
                        rank0_log(
                            "K3 HIP fused KDA rejected: "
                            f"backend={fused_backend}, "
                            f"f_a={tuple(a.shape)}/{a.dtype}/{a.stride()}, "
                            f"mixed={tuple(mixed_qkv.shape)}/{mixed_qkv.dtype}/"
                            f"{mixed_qkv.stride()}, beta={tuple(b.shape)}/{b.dtype}/"
                            f"{b.stride()}, conv={tuple(conv_state_view.shape)}/"
                            f"{conv_state_view.dtype}/{conv_state_view.stride()}, "
                            f"state={tuple(ssm_states.shape)}/{ssm_states.dtype}/"
                            f"{ssm_states.stride()}, indices={cache_indices.dtype}/"
                            f"{cache_indices.stride()}, gate={tuple(output_gate.shape)}/"
                            f"{output_gate.dtype}/{output_gate.stride()}, "
                            f"norm={norm_weight.dtype}/{norm_weight.stride()}"
                        )

                if core_attn_out is not None:
                    layer._k3_onorm_consumed = True
                    self._track_mamba_state_decode(
                        forward_batch,
                        conv_states,
                        ssm_states,
                        cache_indices,
                        layer.layer_id,
                    )
                    return core_attn_out

            # The model deferred f_b only after publishing static fallback
            # weights. Materialize the original gate before entering the
            # unchanged conv + packed-KDA fallback chain.
            from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm

            if fused_static is None:
                raise RuntimeError("K3 deferred f_b is missing fallback weights")
            a = kimi_k3_tiny_gemm(
                a,
                fused_static[0].view(
                    layer.num_v_heads * layer.head_v_dim, layer.head_v_dim
                ),
            )

        # Fully fused decode step: conv1d update + delta-rule recurrence +
        # gated RMSNorm in one kernel. Engages only when the model handed off
        # the output-norm gate for this forward (attempt-and-verify stash,
        # see kimi_k3.py) and the shapes are covered; the model applies the
        # norm itself whenever the stash is left unconsumed.
        # Spec-only rings fold into temporal on every commit. They don't
        # buffer decode updates, so PLA can read the committed state directly.
        if replayssm_d is None or (
            is_sail() and get_exec().mamba.enable_linear_replayssm_spec
        ):
            fused_static = getattr(layer, "_k3_fused_decode_args", None)
            onorm_gate = getattr(layer, "_k3_onorm_gate", None)
            if (
                fused_static is not None
                and onorm_gate is not None
                and mixed_qkv.shape[0] == cache_indices.shape[0]
                and b.ndim == 3
                and kda_fused_decode.covered(
                    mixed_qkv,
                    a,
                    b[0],
                    conv_states,
                    ssm_states,
                    cache_indices,
                    onorm_gate,
                )
            ):
                if self._fused_override_notice is not None:
                    rank0_log(self._fused_override_notice)
                    self._fused_override_notice = None
                w_q_t, w_k_t, w_v_t, conv_bias, a_log, onorm_w, onorm_eps = fused_static
                core_attn_out = kda_fused_decode.kda_fused_decode(
                    mixed_qkv,
                    a,
                    b[0],
                    conv_states,
                    w_q_t,
                    w_k_t,
                    w_v_t,
                    conv_bias,
                    a_log,
                    layer.dt_bias,
                    onorm_gate,
                    onorm_w,
                    ssm_states,
                    cache_indices,
                    scale=layer.head_k_dim**-0.5,
                    onorm_eps=onorm_eps,
                    lower_bound=layer.lower_bound,
                    fused_weight=getattr(layer, "_k3_fused_decode_weight", None),
                    actual_batch_size=getattr(
                        forward_batch, "_original_batch_size", None
                    ),
                )
                layer._k3_onorm_consumed = True
                self._track_mamba_state_decode(
                    forward_batch,
                    conv_states,
                    ssm_states,
                    cache_indices,
                    layer.layer_id,
                )
                return core_attn_out
            elif fused_static is not None and onorm_gate is not None:
                # One-shot diagnostics: the model offered the handoff but the
                # runtime shapes were rejected (decode stays on the unfused
                # chain, which is correct but slower).
                if not getattr(KDAAttnBackend, "_fused_reject_logged", False):
                    KDAAttnBackend._fused_reject_logged = True
                    rank0_log(
                        "KDA fused decode rejected by covered(): "
                        f"mixed_qkv {tuple(mixed_qkv.shape)}/{mixed_qkv.dtype} "
                        f"stride {mixed_qkv.stride()}, "
                        f"conv_states {tuple(conv_states.shape)} "
                        f"stride {conv_states.stride()}, "
                        f"ssm_states {tuple(ssm_states.shape)}/{ssm_states.dtype}, "
                        f"b {tuple(b.shape)}, indices {cache_indices.dtype}"
                    )

        qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states.transpose(-1, -2),
            layer.conv_weights,
            layer.bias,
            activation="silu",
            conv_state_indices=cache_indices,
        )

        # The packed kernel assumes one token per request.
        # The packed KDA kernel has no PLA implementation. Prefer PLA's
        # recurrent update unless buffered decode owns pending state.
        pla_recurrent = (
            ssm_states.dtype == torch.float32
            and replayssm_write_pos is None
            and get_pla_op(
                "pla.decode", "fused_sigmoid_gating_delta_rule_forward_k_last"
            )
            is not None
        )
        if (
            not pla_recurrent
            and self.kernel_dispatcher.supports_packed_decode
            and (
                getattr(layer, "lower_bound", None) is None
                or self.kernel_dispatcher.supports_packed_decode_safe_gate
            )
        ):
            assert qkv.shape[0] == cache_indices.shape[0], (
                "KDA packed decode requires one token per sequence (T=1): "
                f"got {qkv.shape[0]} tokens for {cache_indices.shape[0]} requests."
            )
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                lower_bound=layer.lower_bound,
                replayssm_d=replayssm_d,
                replayssm_k=replayssm_k,
                replayssm_g=replayssm_g,
                replayssm_write_pos=replayssm_write_pos,
                replayssm_force_flush=replayssm_force_flush,
            )
            self._track_mamba_state_decode(
                forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
            )
            return core_attn_out

        q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)  # n (h d) -> 1 n h d

        core_attn_out = self.kernel_dispatcher.decode(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            lower_bound=layer.lower_bound,
        )

        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )

        return core_attn_out

    def _fused_conv_offsets(
        self, kernel, forward_batch, metadata, t, h, n, lower_bound, ssm_states
    ):
        # Return (fused offsets, capture status, geometry-only split rejection).
        # None capture status means no probe was made in this call.
        state_dtype = ssm_states.dtype
        env_get = os.environ.get
        is_flash = type(kernel) is FlashKDAKernel
        adapter_raw = None if is_flash else getattr(kernel, "_raw_cu_seqlens", None)
        is_pla_adapter = (
            type(adapter_raw) is tuple
            and getattr(kernel, "_flashkda_fwd", None) is _pla_flashkda_fwd
        )
        if _fused_conv1d_route is None or (not is_flash and not is_pla_adapter):
            # Older PLA and adapter kernels keep their original eligibility path.
            if env_get("PLA_FLASHKDA_FUSED_CONV") == "0":
                return None, None, False
            if torch.cuda.is_current_stream_capturing():
                return None, True, False
            raw = FlashKDAKernel.fused_conv_offsets(
                kernel, forward_batch, metadata, t, h, state_dtype, lower_bound
            )
            return raw, False, False

        # The runner's mode/scope does not rule out a caller capturing directly.
        if torch.cuda.is_current_stream_capturing():
            return None, True, False

        eager = (
            not torch.compiler.is_compiling()
            and not is_in_prefill_graph_scope()
            and type(t) is int
            and type(h) is int
            and type(n) is int
            and type(lower_bound) in (int, float)
        )
        # Only the force knobs can make geometry rejected by auto eligible again.
        if (
            eager
            and _fused32_shape_allows_conv is not None
            and t > 0
            and h > 0
            and n > 0
            and not _fused32_shape_allows_conv(t, h, n)
            and env_get("PLA_FLASHKDA_FUSED_CONV") != "1"
            and env_get("PLA_FLASHKDA_TC03_FUSED32") != "1"
        ):
            return None, False, True

        cu = metadata.query_start_loc
        cu_device = cu.device
        key = cached = None
        if eager and (
            not is_flash
            or forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        ):
            key = (
                t,
                h,
                n,
                lower_bound,
                state_dtype,
                ssm_states.device,
                cu_device,
                cu.data_ptr(),
                adapter_raw,
                # Include every live veto in the PLA route and both gate names.
                env_get("PLA_FLASHKDA_FUSED_CONV"),
                env_get("PLA_FLASHKDA_TC03_FUSED32"),
                env_get("PLA_FLASHKDA_TC03_WS32"),
                env_get("PLA_FLASHKDA_TC03_CP"),
                env_get("PLA_FLASHKDA_TC03_FUSED32_WAVETRIM"),
                env_get("PLA_FLASHKDA_TC03_IMPL"),
                env_get("PLA_FLASHKDA_TC03_NSEG"),
                env_get("SGLANG_SAIL_PLA_CUDA"),
                env_get("SGLANG_SAIL_FLA_CUDA"),
            )
            cached = getattr(metadata, "_kda_fused_conv_fast", None)

        if cached is not None:
            cached_key, cached_kernel, trusted_offsets, result = cached
            if (
                cached_key == key
                and cached_kernel is kernel
                and (
                    trusted_offsets is None
                    or trusted_offsets
                    is (metadata.pla_prefill_host_offsets if is_flash else adapter_raw)
                )
            ):
                return result, False, False

        route = _fused_conv1d_route(t, h, n, lower_bound, state_dtype)
        if route is None:
            if key is not None:
                metadata._kda_fused_conv_fast = (key, kernel, None, None)
            return None, False, False
        indexed = is_flash and ppu_pla_prefill_gate_open()
        if (
            not indexed
            and getattr(kernel, "_flashkda_fwd", None) is not _pla_flashkda_fwd
        ) or not _is_tc03_device(cu_device):
            return None, False, False
        if indexed:
            _, raw = _pla_prefill_offsets(
                cu,
                t,
                forward_batch.extend_seq_lens_cpu,
                forward_batch.req_pool_indices_cpu,
                metadata,
            )
        else:
            raw = getattr(kernel, "_raw_cu_seqlens", None)
        if not raw or raw[-1] != t:
            return None, False, False

        eligible = _supports_fused_conv1d_offsets(t, h, n, lower_bound, raw, route)
        result = raw if eligible else None
        # Cache both verdicts on trusted, immutable indexed/adapter tuple offsets.
        if key is not None and type(raw) is tuple and (indexed or is_pla_adapter):
            metadata._kda_fused_conv_fast = (key, kernel, raw, result)
        return result, False, False

    def _prefill_has_initial_state(self, forward_batch: ForwardBatch) -> torch.Tensor:
        mask = getattr(self.forward_metadata, "prefill_has_initial_state", None)
        if mask is None:
            mask = forward_batch.extend_prefix_lens > 0
            if _IS_SAIL:
                self.forward_metadata.prefill_has_initial_state = mask
        return mask

    def _convolve_prefill(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
    ) -> torch.Tensor:
        # Depthwise conv is channel-independent, so one packed call over the
        # full qkv width matches the decode path and saves two kernel launches.
        return causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            layer.conv_weights,
            layer.bias,
            activation="silu",
            conv_states=conv_states,
            has_initial_state=self._prefill_has_initial_state(forward_batch),
            cache_indices=cache_indices,
            query_start_loc=self.forward_metadata.query_start_loc,
            seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
        ).transpose(0, 1)

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        forward_mode = forward_batch.forward_mode
        # MTP / speculative-decode verify is a multi-token-per-seq path with
        # per-step state checkpointing + central rollback; handled separately.
        if forward_mode.is_target_verify():
            return self._forward_target_verify(layer, forward_batch, mixed_qkv, a, b)

        if self.prefill_graph_metadata is not None:
            # Breakable prefill CUDA graph bucket: host-free chain on static
            # tables refreshed before each replay.
            from sglang.srt.model_executor.runner_backend_utils.hicache_graph_events import (
                capture_layer_wait,
            )

            capture_layer_wait(layer.layer_id)
            layer_cache = self.state_layer_cache(layer.layer_id)
            return kda_extend_in_graph(
                layer=layer,
                meta=self.prefill_graph_metadata,
                conv_pool=layer_cache.conv[0],
                ssm_states=layer_cache.temporal,
                kernel_dispatcher=self.kernel_dispatcher,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
            )

        metadata = self.forward_metadata
        query_start_loc = metadata.query_start_loc
        cache_indices = metadata.mamba_cache_indices

        mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_pool = mamba_cache_params.conv[0]

        ssm_states = mamba_cache_params.temporal

        # Normal extend path
        if forward_batch.extend_prefix_lens is None:
            raise RuntimeError(
                "extend_prefix_lens cannot be None in non-TARGET_VERIFY mode."
            )

        physical_num_tokens = mixed_qkv.shape[0]
        logical_num_tokens = metadata.logical_num_tokens
        if logical_num_tokens is None:
            logical_num_tokens = int(query_start_loc[-1])
        if logical_num_tokens < physical_num_tokens:
            mixed_qkv = mixed_qkv[:logical_num_tokens]
            a = a[:, :logical_num_tokens]
            b = b[:, :logical_num_tokens]

        track_ssm = metadata.has_mamba_track_mask
        if track_ssm:
            # Snapshot the conv sliding window at the last track-aligned chunk
            # boundary into the ping-pong track slots (the prefix-cache restore
            # source). The KDA pool stores conv states as [kernel-1, dim], so
            # rows of the raw [tokens, dim] pre-conv input index in directly
            # (GDN needs a transpose here; KDA does not).
            conv_pool[metadata.conv_states_mask_indices] = mixed_qkv[
                metadata.track_conv_indices
            ]

        lower_bound = layer.lower_bound
        is_spec_decode = forward_mode.is_draft_extend_v2()
        # is_extend() excludes draft_extend_v2. Target verify returned above.
        pla_prefill = (
            _IS_SAIL
            and forward_batch.tbo_parent_token_range is None
            and forward_mode.is_extend()
        )
        can_fuse_conv = (
            pla_prefill
            and _pla_fused_conv_forward is not None
            and not track_ssm
            and self.accept_lens_pool is None
            and physical_num_tokens == logical_num_tokens
            and lower_bound == -5.0
            and layer.head_q_dim == layer.head_k_dim == layer.head_v_dim == 128
        )
        if can_fuse_conv:
            t, h = logical_num_tokens, layer.num_v_heads
            n = query_start_loc.numel() - 1
            kernel = self.kernel_dispatcher.effective_extend_kernel(lower_bound, t, n)
        if can_fuse_conv and _pla_try_fused_conv_packed is not None:
            is_flash = type(kernel) is FlashKDAKernel
            raw_fast = None
            if is_flash and ppu_pla_prefill_gate_open():
                cached_fast = getattr(metadata, "_kda_packed_fast", None)
                cu_ptr = query_start_loc.data_ptr()
                if (
                    cached_fast is not None
                    and cached_fast[0] == cu_ptr
                    and cached_fast[1] is kernel
                ):
                    raw_fast = cached_fast[2]
                else:
                    _, raw_fast = _pla_prefill_offsets(
                        query_start_loc,
                        t,
                        forward_batch.extend_seq_lens_cpu,
                        forward_batch.req_pool_indices_cpu,
                        metadata,
                    )
                    if type(raw_fast) is tuple and raw_fast and raw_fast[-1] == t:
                        metadata._kda_packed_fast = (cu_ptr, kernel, raw_fast)
                    else:
                        raw_fast = None
            elif (
                not is_flash
                and getattr(kernel, "_flashkda_fwd", None) is _pla_flashkda_fwd
            ):
                cand = getattr(kernel, "_raw_cu_seqlens", None)
                if type(cand) is tuple and cand and cand[-1] == t:
                    raw_fast = cand
            if raw_fast is not None:
                mode = _prefill_history_mode(
                    getattr(forward_batch, "extend_prefix_lens_cpu", None), n
                )
                mask = (
                    self._prefill_has_initial_state(forward_batch)
                    if mode == 2
                    else None
                )
                out = _pla_try_fused_conv_packed(
                    mixed_qkv,
                    a,
                    b,
                    layer.A_log,
                    layer.dt_bias,
                    ssm_states,
                    cache_indices,
                    query_start_loc,
                    raw_fast,
                    layer.conv_weights,
                    layer.bias,
                    conv_pool,
                    128**-0.5,
                    lower_bound,
                    mode,
                    mask,
                )
                if out is not None:
                    return out
        raw = capturing = None
        split_eager = False
        if can_fuse_conv and mixed_qkv.is_cuda and query_start_loc.is_cuda:
            raw, capturing, split_eager = self._fused_conv_offsets(
                kernel, forward_batch, metadata, t, h, n, lower_bound, ssm_states
            )
            if raw is not None or split_eager:
                channels = 3 * h * 128
                # Both native routes read packed QKV, indices and state directly.
                if not (
                    layer.q_dim == layer.k_dim == layer.v_dim == h * 128
                    and mixed_qkv.shape == (t, channels)
                    and mixed_qkv.dtype == torch.bfloat16
                    and mixed_qkv.is_contiguous()
                    and cache_indices.dtype == query_start_loc.dtype == torch.int32
                    and cache_indices.is_contiguous()
                    and query_start_loc.is_contiguous()
                    and ssm_states.is_contiguous()
                ):
                    raw = None
                    split_eager = False
            if raw is not None:
                conv_weight, conv_bias = layer.conv_weights, layer.bias
                if not (
                    conv_pool.dtype == torch.bfloat16
                    and mixed_qkv.storage_offset() == 0
                    and ssm_states.shape[1:] == (h, 128, 128)
                    and conv_pool.is_contiguous()
                    and conv_pool.shape == (ssm_states.shape[0], 3, channels)
                    and cache_indices.numel() == n
                    and isinstance(conv_weight, torch.Tensor)
                    and conv_weight.shape == (channels, 4)
                    and conv_weight.is_contiguous()
                    and conv_weight.dtype in (torch.float32, torch.bfloat16)
                    and (
                        conv_bias is None
                        or (
                            isinstance(conv_bias, torch.Tensor)
                            and conv_bias.shape == (channels,)
                            and conv_bias.is_contiguous()
                            and conv_bias.dtype in (torch.float32, torch.bfloat16)
                        )
                    )
                ):
                    raw = None
        if raw is not None:
            if (
                _pla_fused_conv_packed is not None
                and a.shape in ((1, t, h * 128), (1, t, h, 128), (t, h, 128))
                and b.shape in ((1, t, h), (t, h))
            ):
                mode = _prefill_history_mode(
                    getattr(forward_batch, "extend_prefix_lens_cpu", None), n
                )
                mask = (
                    self._prefill_has_initial_state(forward_batch)
                    if mode == 2
                    else None
                )
                return _pla_fused_conv_packed(
                    mixed_qkv,
                    a,
                    b,
                    layer.A_log,
                    layer.dt_bias,
                    ssm_states,
                    cache_indices,
                    query_start_loc,
                    raw,
                    conv_weight,
                    conv_bias,
                    conv_pool,
                    128**-0.5,
                    lower_bound,
                    mode,
                    mask,
                )
            q, k, v = mixed_qkv.view(t, 3, h, 128).unbind(1)
            g = a.reshape(t, h, 128).contiguous()
            beta = b.reshape(t, h)
            if beta.dtype != torch.bfloat16:
                beta = beta.to(torch.bfloat16)
            a_log = layer.A_log
            if a_log.ndim != 1:
                a_log = a_log.reshape(-1)
            if a_log.dtype != torch.float32:
                a_log = a_log.float()
            if not a_log.is_contiguous():
                a_log = a_log.contiguous()
            dt_bias = layer.dt_bias
            if dt_bias.shape != (h, 128):
                dt_bias = dt_bias.reshape(h, 128)
            if dt_bias.dtype != torch.float32:
                dt_bias = dt_bias.float()
            if not dt_bias.is_contiguous():
                dt_bias = dt_bias.contiguous()
            out = v.new_empty((1, t, h, 128))
            mode = _prefill_history_mode(
                getattr(forward_batch, "extend_prefix_lens_cpu", None), n
            )
            mask = self._prefill_has_initial_state(forward_batch) if mode == 2 else None
            _pla_fused_conv_forward(
                q,
                k,
                v,
                g,
                beta,
                a_log,
                dt_bias,
                out[0],
                128**-0.5,
                lower_bound,
                ssm_states,
                cache_indices,
                query_start_loc,
                raw,
                conv_weight,
                conv_bias,
                conv_pool,
                mode,
                mask,
            )
            return out

        indexed = None
        if (
            split_eager
            and a.shape in ((1, t, h * 128), (1, t, h, 128))
            and a.is_contiguous()
            and b.shape == (1, t, h)
            and layer.dt_bias is not None
            and query_start_loc.ndim == 1
            and cache_indices.shape == (n,)
            and ssm_states.dtype in (torch.float32, torch.bfloat16)
            and mixed_qkv.device == query_start_loc.device
            and query_start_loc.device.index == torch.cuda.current_device()
            and _is_tc03_device(query_start_loc.device)
            and envs.SGLANG_SAIL_PLA_CUDA.get()
        ):
            _, indexed = _pla_prefill_offsets(
                query_start_loc,
                t,
                forward_batch.extend_seq_lens_cpu,
                forward_batch.req_pool_indices_cpu,
                metadata,
            )

        # Split Conv1D needs the transposed write-through view of the real pool.
        qkv = self._convolve_prefill(
            layer, forward_batch, mixed_qkv, conv_pool.transpose(-1, -2), cache_indices
        )
        contiguous_qkv = _IS_SAIL and qkv.is_contiguous()
        if indexed is not None and contiguous_qkv:
            return _tc03_split_indexed(
                qkv,
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                ssm_states,
                cache_indices,
                query_start_loc,
                indexed,
                t,
                h,
            )
        if (
            contiguous_qkv
            and layer.q_dim == layer.k_dim == layer.v_dim
            and layer.head_q_dim == layer.head_k_dim == layer.head_v_dim
        ):
            width = layer.head_q_dim
            q, k, v = qkv.view(1, qkv.shape[0], 3, layer.q_dim // width, width).unbind(
                2
            )
        else:
            q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
            q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
            k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
            v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        if a.ndim == 3:
            a = a.unflatten(-1, (-1, layer.head_k_dim))

        track_chunk_idx = metadata.track_chunk_idx
        h_track_buf = None
        if (
            track_ssm
            and track_chunk_idx is not None
            # Same rows as track_ssm_h_batch_src, but known without a GPU sync.
            and metadata.track_ssm_h_src.numel() > 0
        ):
            # fp32 scratch the kernel snapshots the tracked chunk-boundary
            # states into (rows follow the batch; untracked rows stay unread).
            # A kernel that does not declare support would leave the buffer
            # unwritten and corrupt prefix-cache restores — fail loudly here.
            # Check the kernel the dispatcher will actually run (safe-gate
            # reroute included), not just the configured one.
            extend_kernel = self.kernel_dispatcher.effective_extend_kernel(
                lower_bound, q.shape[1], query_start_loc.numel() - 1
            )
            assert extend_kernel.supports_track_state_snapshot, (
                f"{type(extend_kernel).__name__} cannot write the fp32 track "
                f"snapshot required by the mamba track path; use "
                f"--linear-attn-prefill-backend triton or "
                f"--mamba-radix-cache-strategy no_buffer"
            )
            h_track_buf = torch.empty(
                (track_chunk_idx.shape[0], *ssm_states.shape[1:]),
                dtype=torch.float32,
                device=ssm_states.device,
            )
        # Per-chunk states (h) are only consumed by chunk-unaligned tracked rows
        # (track_ssm_h_src rows of h). Chunk-aligned tracked rows copy the final
        # state from ssm_states and snapshot-buffer rows read h_track_buf, so
        # neither needs h. Asking for it unconditionally forced every tracked
        # prefill onto kernels that can emit per-chunk states, which kept the
        # PPU PLA extend kernel out of the dense path entirely.
        track_ssm_h_src = metadata.track_ssm_h_src
        need_intermediate_states = needs_intermediate_states(track_ssm, track_ssm_h_src)
        core_attn_out, h = self.kernel_dispatcher.extend(
            q=q,
            k=k,
            v=v,
            g=a,
            beta=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            query_start_loc_i64=self.forward_metadata.query_start_loc_i64,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=lower_bound,
            beta_is_raw=True,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            req_pool_indices_cpu=forward_batch.req_pool_indices_cpu,
            pla_prefill_metadata=metadata if pla_prefill else None,
            pla_prefill_capturing=capturing,
            extend_prefix_lens=forward_batch.extend_prefix_lens,
            layer_id=layer.layer_id,
            # draft_extend_v2 must stay rollback-able, so kernels that commit state
            # in place (e.g. FlashKDA) must not run for it.
            is_spec_decode=is_spec_decode,
            return_intermediate_states=need_intermediate_states,
            # Which global chunk rows of h the track snapshot will read; lets
            # kernels that cannot materialize per-chunk states (NVIDIA KDA) take the
            # fast path when the snapshot only needs the final state.
            track_ssm_h_src=track_ssm_h_src if track_ssm else None,
            track_state=h_track_buf,
            track_chunk_idx=(track_chunk_idx if h_track_buf is not None else None),
            state_checkpoint_cu_starts=metadata.state_checkpoint_cu_starts,
            num_state_checkpoints=metadata.num_state_checkpoints,
            state_checkpoint_every_n_tokens=metadata.state_checkpoint_every_n_tokens,
            state_checkpoint_indices=metadata.state_checkpoint_indices,
            track_ssm_h_batch_src=metadata.track_ssm_h_batch_src,
        )
        if track_ssm:
            # Snapshot the SSM state at the last track-aligned chunk boundary
            # from the kernel's per-chunk states (h) / final states into the
            # ping-pong track slots (see _init_track_ssm_indices). The
            # dispatcher normalizes every kernel to ``(out, h)``; h is only
            # meaningful when this batch asked for it (see
            # need_intermediate_states), so drop it otherwise.
            self._track_mamba_state_extend(
                forward_batch,
                h if need_intermediate_states else None,
                ssm_states,
                metadata,
                h_track_buf=h_track_buf,
            )

        if logical_num_tokens < physical_num_tokens:
            pad = core_attn_out.new_zeros(
                (1, physical_num_tokens - logical_num_tokens)
                + tuple(core_attn_out.shape[2:])
            )
            core_attn_out = torch.cat((core_attn_out, pad), dim=1)

        if (
            self.accept_lens_pool is not None
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            # Fused-accept staging: the extend kernel just wrote this request's
            # committed state; copy it into scratch slot 0 and reset the accept
            # length to 1 so the first verify reads slot 0. Runs once per KDA
            # layer (the nat write is idempotent; the scratch copy is per-layer).
            slots = cache_indices.to(torch.int64)
            intermediate_ssm = mamba_cache_params.intermediate_ssm
            intermediate_ssm[slots, 0] = ssm_states[slots].to(intermediate_ssm.dtype)
            self.accept_lens_pool[slots] = 1

        return core_attn_out

    def _forward_target_verify(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ):
        """MTP / speculative-decode verify (topk=1), mirroring the GDN backend.

        Conv1d runs per draft token with intermediate-window checkpointing; the
        SSM verify kernel writes each draft token's post-state into the
        speculative `intermediate_ssm` scratch so the central post-verify rollback
        (update_mamba_state_after_mtp_verify) can commit the accepted-length state.
        """
        if mixed_qkv.shape[0] == 0:
            return mixed_qkv.new_empty((1, 0, layer.num_v_heads, layer.head_v_dim))
        fm = self.forward_metadata
        seq_len = mixed_qkv.shape[0]
        query_start_loc = fm.query_start_loc
        cache_indices = fm.mamba_cache_indices
        retrieve_next_token = fm.retrieve_next_token
        retrieve_next_sibling = fm.retrieve_next_sibling
        retrieve_parent_token = fm.retrieve_parent_token

        mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        intermediate_state_cache = getattr(mamba_cache_params, "intermediate_ssm", None)
        # ReplaySSM: intermediate_ssm is intentionally None (the ring + commit-time
        # fold replace the per-step snapshots). Pass None to the verify kernel so it
        # skips the write (CACHE_INTERMEDIATE_STATES=False); the output is unaffected.
        replayssm_rawv = getattr(mamba_cache_params, "replayssm_rawv", None)
        replayssm_on = replayssm_rawv is not None
        if intermediate_state_cache is None and not replayssm_on:
            raise RuntimeError(
                "KDA target_verify requires a speculative mamba cache "
                "(MambaPool.SpeculativeState); none found."
            )
        # ReplaySSM: the verify kernel writes the ring (CACHE_RING) and skips
        # per-step snapshots; commit folds the ring. Under a ragged layout, row i
        # writes ring steps [0, verify_lens[i]) and commit folds at most commit_lens.
        replayssm_rawk = replayssm_g = replayssm_beta = None
        ring_kwargs = {}
        if replayssm_on:
            replayssm_rawk = mamba_cache_params.replayssm_rawk
            replayssm_g = mamba_cache_params.replayssm_g
            replayssm_beta = mamba_cache_params.replayssm_beta
            ring_kwargs = dict(
                cache_ring=True,
                replayssm_rawv=replayssm_rawv,
                replayssm_rawk=replayssm_rawk,
                replayssm_g=replayssm_g,
                replayssm_beta=replayssm_beta,
            )
            # A request-scoped ring (unified memory, or host-only checkpoints)
            # has rows of its own, resolved with the forward's metadata; a slot
            # ring keeps writing at h0_indices.
            if self.state_pool is not None and self.state_pool.replayssm_request_ring:
                ring_indices = fm.replayssm_ring_indices
                assert ring_indices is not None, "request-scoped ring without rows"
                ring_kwargs["ring_indices"] = ring_indices
        intermediate_conv_window_cache = mamba_cache_params.intermediate_conv_window[0]
        intermediate_state_indices = select_verify_intermediate_state_indices(
            self.verify_intermediate_state_indices,
            forward_batch.req_pool_indices,
            lambda: cache_indices[: query_start_loc.shape[0] - 1] >= 0,
            self.req_to_token_pool.size,
        )

        draft_token_num = forward_batch.spec_info.draft_token_num
        ragged_layout = forward_batch.ragged_verify_layout
        if self._can_run_dspark_cutedsl_mtp(
            layer=layer,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            draft_token_num=draft_token_num,
            ragged_layout=ragged_layout,
            conv_states=conv_states,
            ssm_states=ssm_states,
            intermediate_state_cache=intermediate_state_cache,
            intermediate_conv_window_cache=intermediate_conv_window_cache,
            retrieve_parent_token=retrieve_parent_token,
            replayssm_rawv=replayssm_rawv,
        ):
            return self._run_dspark_cutedsl_mtp(
                layer=layer,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                conv_states=conv_states,
                ssm_states=ssm_states,
                intermediate_state_cache=intermediate_state_cache,
                intermediate_conv_window_cache=intermediate_conv_window_cache,
                intermediate_state_indices=intermediate_state_indices,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                replayssm_rawv=replayssm_rawv,
                replayssm_rawk=mamba_cache_params.replayssm_rawk,
                replayssm_g=mamba_cache_params.replayssm_g,
                replayssm_beta=mamba_cache_params.replayssm_beta,
                replayssm_ring_indices=ring_kwargs.get("ring_indices"),
            )
        packed_conv = (
            ragged_layout is not None
            and mixed_qkv.is_cuda
            and mixed_qkv.dtype == torch.bfloat16
        )
        conv_kwargs = {}
        verify_out = None
        pla_varlen_eligible = False
        supports_verify_out = False
        if ragged_layout is None:
            physical_num_tokens = seq_len
            # Derive logical token count via host-side arithmetic to avoid
            # GPU->CPU sync (illegal during CUDA graph capture).  In the dense
            # verify branch, query_start_loc == arange(0, physical+1,
            # draft_token_num), so logical = floor(physical / draft) * draft.
            batch_size = seq_len // draft_token_num
            conv_state_indices = cache_indices[:batch_size]
            if self._hip_chain_verify_fn is not None:
                core_attn_out = self._hip_chain_verify_fn(
                    layer,
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    draft_token_num=draft_token_num,
                    conv_states=conv_states,
                    conv_state_indices=conv_state_indices,
                    ssm_states=ssm_states,
                    intermediate_state_cache=intermediate_state_cache,
                    intermediate_conv_window_cache=intermediate_conv_window_cache,
                    intermediate_state_indices=intermediate_state_indices[:batch_size],
                    retrieve_next_token=retrieve_next_token,
                    retrieve_next_sibling=retrieve_next_sibling,
                    retrieve_parent_token=retrieve_parent_token,
                    ring_kwargs=ring_kwargs,
                )
                if core_attn_out is not None:
                    return core_attn_out
            logical_num_tokens = batch_size * draft_token_num
            fused_onorm_out = self._try_pla_kda_mtp_verify_onorm(
                layer=layer,
                forward_batch=forward_batch,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                draft_token_num=draft_token_num,
                batch_size=batch_size,
                physical_num_tokens=physical_num_tokens,
                logical_num_tokens=logical_num_tokens,
                conv_states=conv_states,
                ssm_states=ssm_states,
                intermediate_state_cache=intermediate_state_cache,
                intermediate_conv_window_cache=intermediate_conv_window_cache,
                query_start_loc=query_start_loc,
                cache_indices=conv_state_indices,
                intermediate_state_indices=intermediate_state_indices[:batch_size],
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                retrieve_parent_token=retrieve_parent_token,
                replayssm_on=replayssm_on,
            )
            if fused_onorm_out is not None:
                return fused_onorm_out
            # Fused chain-verify fast path: one kernel replaces the transpose-copy +
            # conv1d + transpose-copy + recurrence sequence. Chain (topk==1) only --
            # retrieve_* are None there; the tree path and any unsupported shape keep
            # the reference kernels.
            if self._can_run_fused_chain_verify(
                layer=layer,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                draft_token_num=draft_token_num,
                conv_states=conv_states,
                ssm_states=ssm_states,
                intermediate_state_cache=intermediate_state_cache,
                intermediate_conv_window_cache=intermediate_conv_window_cache,
                cache_indices=conv_state_indices,
                intermediate_state_indices=intermediate_state_indices[:batch_size],
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                retrieve_parent_token=retrieve_parent_token,
                replayssm_rawv=replayssm_rawv,
                replayssm_rawk=replayssm_rawk,
                replayssm_g=replayssm_g,
                replayssm_beta=replayssm_beta,
            ):
                return self._fused_chain_verify_fn(
                    mixed_qkv=mixed_qkv,
                    conv_weight=layer.conv_weights,
                    conv_bias=layer.bias,
                    # Same [.., dim, width] view the reference causal_conv1d_update
                    # call below takes: upstream stores the persistent conv state
                    # width-major, and the kernel asserts the dim axis is
                    # contiguous. (intermediate_conv_window is transposed on both
                    # the fork and upstream, so it needs no extra adjustment.)
                    conv_state=conv_states.transpose(-1, -2),
                    conv_state_indices=conv_state_indices,
                    intermediate_conv_window=(
                        intermediate_conv_window_cache.transpose(-1, -2)
                    ),
                    intermediate_state_indices=intermediate_state_indices[:batch_size],
                    a=a,
                    b=b,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    ssm_states=ssm_states,
                    cache_indices=conv_state_indices,
                    intermediate_states_buffer=intermediate_state_cache,
                    scale=layer.head_k_dim**-0.5,
                    T=draft_token_num,
                    num_q_heads=layer.num_q_heads,
                    num_v_heads=layer.num_v_heads,
                    head_k_dim=layer.head_k_dim,
                    head_v_dim=layer.head_v_dim,
                    lower_bound=layer.lower_bound,
                    **ring_kwargs,
                )
            if logical_num_tokens < physical_num_tokens:
                mixed_qkv = mixed_qkv[:logical_num_tokens]
                a = a[:, :logical_num_tokens] if a.ndim >= 3 else a[:logical_num_tokens]
                b = b[:, :logical_num_tokens]
                seq_len = logical_num_tokens
            conv_input = mixed_qkv.view(batch_size, draft_token_num, -1).transpose(1, 2)
        else:
            batch_size = query_start_loc.numel() - 1
            if packed_conv:
                conv_input = mixed_qkv
                conv_kwargs = dict(
                    query_start_loc=query_start_loc,
                    max_seqlen=draft_token_num,
                    out=torch.empty_like(
                        mixed_qkv, memory_format=torch.contiguous_format
                    ),
                )
                common_packed_verify_ok = (
                    not ring_kwargs
                    and retrieve_next_token is None
                    and retrieve_next_sibling is None
                    and retrieve_parent_token is None
                    and ssm_states.dtype == torch.float32
                    and intermediate_state_cache is not None
                    and intermediate_state_cache.dtype == torch.float32
                )
                supports_verify_out = bool(
                    getattr(
                        self.kernel_dispatcher.verify_kernel,
                        "supports_target_verify_out",
                        False,
                    )
                )
                pla_varlen_eligible = (
                    common_packed_verify_ok
                    and self._pla_kda_varlen_verify is not None
                    and draft_token_num == 8
                    and self.accept_lens_pool is None
                    and layer.lower_bound is not None
                )
                if common_packed_verify_ok and (
                    supports_verify_out or pla_varlen_eligible
                ):
                    verify_out = mixed_qkv.new_empty(
                        (1, seq_len, layer.num_v_heads, layer.head_v_dim)
                    )
                    conv_kwargs["extra_zero_tail_out"] = verify_out[0]
            else:
                dense, dense_token_indices = pad_verify_input(
                    mixed_qkv, query_start_loc, draft_token_num
                )
                conv_input = dense.transpose(1, 2)

        mixed_qkv_processed = causal_conv1d_update(
            conv_input,
            conv_states.transpose(-1, -2),
            layer.conv_weights,
            layer.bias,
            activation="silu",
            conv_state_indices=cache_indices[:batch_size],
            intermediate_conv_window=intermediate_conv_window_cache.transpose(-1, -2),
            intermediate_state_indices=intermediate_state_indices[:batch_size],
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_parent_token=retrieve_parent_token,
            **conv_kwargs,
        )
        if packed_conv:
            mixed_qkv = mixed_qkv_processed
            if pla_varlen_eligible and verify_out is not None:
                if self._try_pla_kda_mtp_varlen_verify(
                    layer=layer,
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    intermediate_state_cache=intermediate_state_cache,
                    intermediate_state_indices=intermediate_state_indices,
                    draft_token_num=draft_token_num,
                    out=verify_out[0],
                ):
                    return verify_out
                if not supports_verify_out:
                    verify_out = None
        else:
            mixed_qkv = mixed_qkv_processed.transpose(1, 2).reshape(
                batch_size * draft_token_num, -1
            )
            if ragged_layout is not None:
                mixed_qkv = gather_verify_output(mixed_qkv, dense_token_indices)

        q, k, v = mixed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        core_attn_out = self.kernel_dispatcher.target_verify(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            intermediate_states_buffer=intermediate_state_cache,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=draft_token_num,
            retrieve_parent_token=retrieve_parent_token,
            lower_bound=layer.lower_bound,
            **ring_kwargs,
            **({"out": verify_out} if verify_out is not None else {}),
            **(
                dict(
                    zip(
                        ("fused_accept_state_indices", "fused_accept_num_accepted"),
                        self._fused_accept_indices(
                            cache_indices=cache_indices,
                            query_start_loc=query_start_loc,
                            intermediate_state_cache=intermediate_state_cache,
                            draft_token_num=draft_token_num,
                        ),
                    )
                )
                if self.accept_lens_pool is not None
                else {}
            ),
        )
        if ragged_layout is not None and verify_out is None:
            # The recurrent kernel also skips the uncovered physical tail.
            if packed_conv:
                token_pos = torch.arange(
                    seq_len, device=query_start_loc.device, dtype=torch.int32
                )
                covered = token_pos < query_start_loc[-1:]
            else:
                covered = dense_token_indices < batch_size * draft_token_num
            core_attn_out = torch.where(covered.view(1, -1, 1, 1), core_attn_out, 0.0)

        # Pad output back to physical length if we trimmed (mirrors forward_extend)
        if ragged_layout is None and logical_num_tokens < physical_num_tokens:
            pad = core_attn_out.new_zeros(
                (1, physical_num_tokens - logical_num_tokens)
                + tuple(core_attn_out.shape[2:])
            )
            core_attn_out = torch.cat((core_attn_out, pad), dim=1)

        return core_attn_out

    @staticmethod
    def _get_kda_verify_onorm_params(layer: RadixLinearAttention):
        fused_static = getattr(layer, "_k3_fused_decode_args", None)
        if fused_static is not None and len(fused_static) >= 7:
            return fused_static[5], fused_static[6]
        verify_args = getattr(layer, "_k3_verify_onorm_args", None)
        if verify_args is not None and len(verify_args) >= 2:
            return verify_args[0], verify_args[1]
        return None

    def _try_pla_kda_mtp_verify_onorm(
        self,
        *,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        draft_token_num: int,
        batch_size: int,
        physical_num_tokens: int,
        logical_num_tokens: int,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_state_cache: Optional[torch.Tensor],
        intermediate_conv_window_cache: torch.Tensor,
        query_start_loc: Optional[torch.Tensor],
        cache_indices: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        retrieve_next_token: Optional[torch.Tensor],
        retrieve_next_sibling: Optional[torch.Tensor],
        retrieve_parent_token: Optional[torch.Tensor],
        replayssm_on: bool,
    ) -> Optional[torch.Tensor]:
        if (
            self._pla_kda_onorm_verify is None
            or replayssm_on
            or intermediate_state_cache is None
            or self.accept_lens_pool is not None
            or draft_token_num not in (3, 4, 5)
            or batch_size <= 0
            or retrieve_next_token is not None
            or retrieve_next_sibling is not None
            or retrieve_parent_token is not None
            or layer.bias is not None
            or layer.lower_bound is None
            or layer.conv_weights is None
            or (layer.head_q_dim, layer.head_k_dim, layer.head_v_dim) != (128, 128, 128)
            or not (layer.num_q_heads == layer.num_k_heads == layer.num_v_heads)
        ):
            return None
        onorm_gate = getattr(layer, "_k3_onorm_gate", None)
        onorm_params = self._get_kda_verify_onorm_params(layer)
        if onorm_gate is None or onorm_params is None:
            return None
        onorm_weight, norm_eps = onorm_params

        if self._pla_kda_onorm_in_graph:
            if (
                logical_num_tokens != physical_num_tokens
                or self.cached_cuda_graph_verify_query_start_loc is None
                or self._pla_kda_onorm_graph_verify_steps != draft_token_num
                or batch_size > self._pla_kda_onorm_graph_max_bs
                or self.cached_cuda_graph_verify_query_start_loc.numel()
                < batch_size + 1
            ):
                return None
            # Equal-length graph replays always use constant uniform offsets;
            # padded rows are skipped by slot < 0 without mutating state.
            cu_seqlens = self.cached_cuda_graph_verify_query_start_loc[: batch_size + 1]
        else:
            if (
                batch_size != forward_batch.batch_size
                or getattr(forward_batch, "_original_batch_size", None)
                not in (None, forward_batch.batch_size)
                or getattr(forward_batch, "_original_forward_mode", None)
                == ForwardMode.IDLE
                or getattr(forward_batch, "num_padding", 0)
                or query_start_loc is None
                or query_start_loc.numel() < batch_size + 1
            ):
                return None
            cu_seqlens = query_start_loc[: batch_size + 1]

        num_heads = layer.num_v_heads
        capturing = torch.cuda.is_current_stream_capturing()
        capacity = max(
            batch_size,
            self._pla_kda_onorm_graph_max_bs,
            get_cuda_graph_max_batch_size(self.req_to_token_pool.size),
        )
        if (
            self._pla_kda_onorm_ws_counters is None
            or self._pla_kda_onorm_ws_sums is None
        ):
            if capturing:
                return None
            self._pla_kda_onorm_ws_counters = torch.zeros(
                capacity * num_heads * 32,
                dtype=torch.int32,
                device=mixed_qkv.device,
            )
            self._pla_kda_onorm_ws_sums = torch.empty(
                capacity * num_heads * 64,
                dtype=torch.float32,
                device=mixed_qkv.device,
            )
        ws_counters = self._pla_kda_onorm_ws_counters
        ws_sums = self._pla_kda_onorm_ws_sums
        # Live captured graphs keep pointers into the persistent workspaces.
        if (
            ws_counters.device != mixed_qkv.device
            or ws_sums.device != mixed_qkv.device
            or ws_counters.numel() < batch_size * num_heads * 32
            or ws_sums.numel() < batch_size * num_heads * 64
        ):
            return None

        slots = cache_indices
        if self._pla_kda_onorm_in_capture and not capturing:
            if self._pla_kda_onorm_warmup_slots is None:
                self._pla_kda_onorm_warmup_slots = torch.full(
                    (capacity,), -1, dtype=torch.int32, device=mixed_qkv.device
                )
            if (
                self._pla_kda_onorm_warmup_slots.device != mixed_qkv.device
                or self._pla_kda_onorm_warmup_slots.numel() < batch_size
            ):
                return None
            slots = self._pla_kda_onorm_warmup_slots[:batch_size]

        if logical_num_tokens < physical_num_tokens:
            qkv_in = mixed_qkv[:logical_num_tokens]
            a_in = a[:, :logical_num_tokens] if a.ndim >= 3 else a[:logical_num_tokens]
            b_in = b[:, :logical_num_tokens] if b.ndim >= 3 else b[:logical_num_tokens]
            gate_in = (
                onorm_gate[:logical_num_tokens]
                if onorm_gate.ndim == 2
                else onorm_gate[:, :logical_num_tokens]
            )
        else:
            qkv_in = mixed_qkv
            a_in = a
            b_in = b
            gate_in = onorm_gate

        cu_seqlens = (
            cu_seqlens
            if cu_seqlens.dtype == torch.int32
            else cu_seqlens.to(torch.int32)
        )
        slots = slots if slots.dtype == torch.int32 else slots.to(torch.int32)
        rows = (
            intermediate_state_indices
            if intermediate_state_indices.dtype == torch.int32
            else intermediate_state_indices.to(torch.int32)
        )
        out = qkv_in.new_empty((1, logical_num_tokens, num_heads, layer.head_v_dim))
        launched = self._pla_kda_onorm_verify(
            steps=draft_token_num,
            varlen=False,
            mixed_qkv=qkv_in,
            conv_filter=layer.conv_weights,
            conv_state=conv_states,
            conv_window=intermediate_conv_window_cache,
            a=a_in,
            b=b_in,
            A_log=layer.A_log.reshape(-1),
            dt_bias=layer.dt_bias.reshape(-1),
            ssm_state=ssm_states,
            ssm_scratch=intermediate_state_cache,
            cu_seqlens=cu_seqlens,
            slots=slots,
            rows=rows,
            onorm_gate=gate_in,
            onorm_weight=onorm_weight,
            out=out,
            lower_bound=float(layer.lower_bound),
            norm_eps=float(norm_eps),
            workspace_counters=ws_counters,
            workspace_sums=ws_sums,
        )
        if not launched:
            return None
        layer._k3_onorm_consumed = True
        if logical_num_tokens < physical_num_tokens:
            pad = out.new_zeros(
                (1, physical_num_tokens - logical_num_tokens) + tuple(out.shape[2:])
            )
            out = torch.cat((out, pad), dim=1)
        return out

    def _try_pla_kda_mtp_varlen_verify(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        draft_token_num: int,
        out: torch.Tensor,
    ) -> bool:
        if self._pla_kda_varlen_verify is None or layer.lower_bound is None:
            return False
        slots = (
            cache_indices
            if cache_indices.dtype == torch.int32
            else cache_indices.to(torch.int32)
        )
        cu_seqlens = (
            query_start_loc
            if query_start_loc.dtype == torch.int32
            else query_start_loc.to(torch.int32)
        )
        rows = (
            intermediate_state_indices
            if intermediate_state_indices.dtype == torch.int32
            else intermediate_state_indices.to(torch.int32)
        )
        launched = bool(
            self._pla_kda_varlen_verify(
                varlen=True,
                steps=draft_token_num,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log.reshape(-1),
                dt_bias=layer.dt_bias.reshape(-1),
                ssm_state=ssm_states,
                slots=slots,
                cu_seqlens=cu_seqlens,
                ssm_scratch=intermediate_state_cache,
                rows=rows,
                out=out,
                scale=layer.head_k_dim**-0.5,
                lower_bound=float(layer.lower_bound),
                use_qk_l2norm=True,
            )
        )
        return launched

    def _can_run_fused_chain_verify(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        draft_token_num: int,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_state_cache: Optional[torch.Tensor],
        intermediate_conv_window_cache: torch.Tensor,
        cache_indices: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        retrieve_next_token: Optional[torch.Tensor],
        retrieve_next_sibling: Optional[torch.Tensor],
        retrieve_parent_token: Optional[torch.Tensor],
        replayssm_rawv: Optional[torch.Tensor],
        replayssm_rawk: Optional[torch.Tensor],
        replayssm_g: Optional[torch.Tensor],
        replayssm_beta: Optional[torch.Tensor],
    ) -> bool:
        if self._fused_chain_verify_fn is None or not mixed_qkv.is_cuda:
            return False
        if any(
            value is not None
            for value in (
                retrieve_next_token,
                retrieve_next_sibling,
                retrieve_parent_token,
            )
        ):
            return False
        replayssm_on = replayssm_rawv is not None
        if draft_token_num < 3 or mixed_qkv.shape[0] % draft_token_num != 0:
            return False
        if (
            not isinstance(layer.conv_weights, torch.Tensor)
            or layer.conv_weights.ndim != 2
            or layer.conv_weights.shape[1] != 4
            or layer.conv_weights.stride(1) != 1
        ):
            return False
        if (
            layer.num_q_heads != layer.num_k_heads
            or layer.head_q_dim != layer.head_k_dim
            or layer.head_k_dim & (layer.head_k_dim - 1)
        ):
            return False

        seq_len, dim = mixed_qkv.shape
        batch_size = seq_len // draft_token_num
        if replayssm_on and (
            batch_size != 1 or not (get_platform().is_sm90 or get_platform().is_sm100)
        ):
            # The runtime still uses BV=4, not the benchmark's best-BV sweep:
            # fused+ring wins at B=1 but regresses from B=4 (B=2 at T=8) on
            # both enabled architectures. Keep the ring path conservative until
            # other batch/architecture combinations are measured. The snapshot
            # path and the separate CuTe path are unchanged.
            return False
        if is_hip() and not (
            is_gfx95_supported()
            and 1 <= batch_size <= 16
            and draft_token_num in (6, 8)
            and mixed_qkv.dtype == torch.bfloat16
            and layer.conv_weights.dtype == torch.float32
        ):
            # measured gfx950 wins only: larger batches lose the launch saving to
            # duplicated convolution work
            return False
        expected_dim = (
            2 * layer.num_q_heads * layer.head_k_dim
            + layer.num_v_heads * layer.head_v_dim
        )
        if dim != expected_dim or layer.conv_weights.shape[0] != dim:
            return False
        if layer.bias is not None and (
            not isinstance(layer.bias, torch.Tensor)
            or layer.bias.ndim != 1
            or layer.bias.shape[0] != dim
        ):
            return False
        if not isinstance(layer.A_log, torch.Tensor) or not isinstance(
            layer.dt_bias, torch.Tensor
        ):
            return False
        if (
            a.ndim == 0
            or b.ndim == 0
            or mixed_qkv.dtype not in (torch.bfloat16, torch.float16)
            or a.dtype != mixed_qkv.dtype
            or b.dtype != mixed_qkv.dtype
            or conv_states.dtype != mixed_qkv.dtype
            or intermediate_conv_window_cache.dtype != mixed_qkv.dtype
            or layer.conv_weights.dtype
            not in (torch.bfloat16, torch.float16, torch.float32)
            or (layer.bias is not None and layer.bias.dtype != layer.conv_weights.dtype)
        ):
            return False
        if (
            layer.A_log.dtype != torch.float32
            or layer.dt_bias.dtype != torch.float32
            or ssm_states.dtype != torch.float32
        ):
            return False
        if replayssm_on:
            if not self._replayssm_ring_ok(
                layer=layer,
                draft_token_num=draft_token_num,
                mixed_qkv=mixed_qkv,
                replayssm_rawv=replayssm_rawv,
                replayssm_rawk=replayssm_rawk,
                replayssm_g=replayssm_g,
                replayssm_beta=replayssm_beta,
            ):
                return False
        elif (
            intermediate_state_cache is None
            or intermediate_state_cache.dtype != torch.float32
        ):
            return False
        if (
            mixed_qkv.stride(-1) != 1
            or a.stride(-1) != 1
            or b.stride(-1) != 1
            or not conv_states.is_contiguous()
            or not ssm_states.is_contiguous()
            or (not replayssm_on and not intermediate_state_cache.is_contiguous())
        ):
            return False
        if (
            a.numel() != seq_len * layer.num_v_heads * layer.head_k_dim
            or b.numel() != seq_len * layer.num_v_heads
            or layer.A_log.numel() != layer.num_v_heads
            or layer.dt_bias.numel() != layer.num_v_heads * layer.head_k_dim
        ):
            return False
        if (
            conv_states.ndim != 3
            or tuple(conv_states.shape[-2:]) != (3, dim)
            or intermediate_conv_window_cache.ndim != 4
            or tuple(intermediate_conv_window_cache.shape[-2:]) != (3, dim)
            or ssm_states.ndim != 4
            or tuple(ssm_states.shape[-3:])
            != (layer.num_v_heads, layer.head_v_dim, layer.head_k_dim)
            or (
                not replayssm_on
                and (
                    intermediate_state_cache.ndim != 5
                    or intermediate_state_cache.shape[1] < draft_token_num
                    or tuple(intermediate_state_cache.shape[-3:])
                    != (layer.num_v_heads, layer.head_v_dim, layer.head_k_dim)
                )
            )
        ):
            return False
        if (
            cache_indices.ndim != 1
            or intermediate_state_indices.ndim != 1
            or cache_indices.numel() != batch_size
            or intermediate_state_indices.numel() != batch_size
            or cache_indices.dtype != torch.int32
            or intermediate_state_indices.dtype != torch.int32
        ):
            return False
        tensors = (
            layer.conv_weights,
            layer.A_log,
            layer.dt_bias,
            a,
            b,
            conv_states,
            ssm_states,
            intermediate_conv_window_cache,
            cache_indices,
            intermediate_state_indices,
        )
        if layer.bias is not None:
            tensors += (layer.bias,)
        # Ring devices are validated in _replayssm_ring_ok.
        if not replayssm_on:
            tensors += (intermediate_state_cache,)
        return all(tensor.device == mixed_qkv.device for tensor in tensors)

    @staticmethod
    def _replayssm_ring_ok(
        *,
        layer: RadixLinearAttention,
        draft_token_num: int,
        mixed_qkv: torch.Tensor,
        replayssm_rawv: torch.Tensor,
        replayssm_rawk: Optional[torch.Tensor],
        replayssm_g: Optional[torch.Tensor],
        replayssm_beta: Optional[torch.Tensor],
    ) -> bool:
        """Whether the per-layer ReplaySSM rings fit the fused ring-write.

        Layouts follow memory_pool.py's KDA spec rings: rawv [slots, HV, L, V]
        and rawk [slots, H, L, K] in the activation dtype, g [slots, HV, L, K]
        fp32 (per-K KDA gate), beta [slots, HV, L] fp32. The kernel uses
        stride(0) as the slot pitch and assumes packed inner dims; anything
        else falls back to the unfused path, which handles it.
        """
        if replayssm_rawk is None or replayssm_g is None or replayssm_beta is None:
            return False
        if (
            replayssm_rawv.ndim != 4
            or replayssm_rawk.ndim != 4
            or replayssm_g.ndim != 4
            or replayssm_beta.ndim != 3
        ):
            return False
        H, HV = layer.num_q_heads, layer.num_v_heads
        K, V = layer.head_k_dim, layer.head_v_dim
        ring_len = replayssm_rawv.shape[-2]
        if ring_len < draft_token_num:
            return False
        if (
            tuple(replayssm_rawv.shape[1:]) != (HV, ring_len, V)
            or tuple(replayssm_rawk.shape[1:]) != (H, ring_len, K)
            or tuple(replayssm_g.shape[1:]) != (HV, ring_len, K)
            or tuple(replayssm_beta.shape[1:]) != (HV, ring_len)
        ):
            return False
        if (
            replayssm_rawv.dtype != mixed_qkv.dtype
            or replayssm_rawk.dtype != mixed_qkv.dtype
            or replayssm_g.dtype != torch.float32
            or replayssm_beta.dtype != torch.float32
        ):
            return False
        if (
            replayssm_rawv.stride()[1:] != (ring_len * V, V, 1)
            or replayssm_rawk.stride()[1:] != (ring_len * K, K, 1)
            or replayssm_g.stride()[1:] != (ring_len * K, K, 1)
            or replayssm_beta.stride()[1:] != (ring_len, 1)
        ):
            return False
        return all(
            ring.device == mixed_qkv.device
            for ring in (replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta)
        )

    def _can_run_dspark_cutedsl_mtp(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        draft_token_num: int,
        ragged_layout,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        intermediate_conv_window_cache: torch.Tensor,
        retrieve_parent_token: Optional[torch.Tensor],
        replayssm_rawv: Optional[torch.Tensor],
    ) -> bool:
        """Check the fused dense KDA verify contract for PLA or CuTe DSL."""
        use_pla = is_sail() and envs.SGLANG_SAIL_PLA_CUDA.get()
        if use_pla:
            pool = self.state_pool
            if pool is not None and pool.replayssm_request_ring:
                return False
        else:
            if (
                not self.kernel_dispatcher.verify_backend.is_nv_cutedsl()
                or not is_cuda()
            ):
                return False
            cuda_arch = current_arch().cuda
            if cuda_arch is None or cuda_arch.major not in (9, 10):
                return False
            if cuda_arch.major == 9 and not get_is_capture_mode():
                return False
            if importlib.util.find_spec("cutlass") is None:
                return False
        if ragged_layout is not None or retrieve_parent_token is not None:
            return False
        # draft_token_num = 1 bonus + dspark block size; the CuTe kernel is
        # specialized per block size and capped at 8 by shared-memory growth.
        if not 2 <= draft_token_num <= 8:
            return False
        if layer.bias is not None or layer.lower_bound is None:
            return False
        if (
            layer.head_q_dim != 128
            or layer.head_k_dim != 128
            or layer.head_v_dim != 128
        ):
            return False
        if (
            layer.num_q_heads != layer.num_k_heads
            or layer.num_k_heads != layer.num_v_heads
        ):
            return False
        if (
            mixed_qkv.dtype != torch.bfloat16
            or a.dtype != torch.bfloat16
            or b.dtype != torch.bfloat16
        ):
            return False
        if layer.conv_weights is None or tuple(layer.conv_weights.shape) != (
            layer.q_dim + layer.k_dim + layer.v_dim,
            4,
        ):
            return False
        if layer.conv_weights.dtype != torch.float32:
            return False
        # fp32 or bf16 state (bf16 load/store, fp32 recurrence in-kernel).
        if ssm_states.dtype == torch.float32:
            state_align = 4
        elif ssm_states.dtype == torch.bfloat16:
            state_align = 8
        else:
            return False
        # 16-byte cp.async of the state: slot pitch / offset in whole vectors.
        if (
            tuple(ssm_states.shape[-3:])
            != (layer.num_v_heads, layer.head_v_dim, layer.head_k_dim)
            or tuple(ssm_states.stride()[-3:])
            != (
                layer.head_v_dim * layer.head_k_dim,
                layer.head_k_dim,
                1,
            )
            or ssm_states.stride(0) % state_align != 0
            or ssm_states.storage_offset() % state_align != 0
        ):
            return False
        if conv_states.shape[-2] != 3 or intermediate_conv_window_cache.shape[-2] != 3:
            return False
        if use_pla:
            if ssm_states.dtype != torch.float32:
                return False
            # PLA verify writes raw-input rings, not per-token SSM snapshots.
            # Unsupported serving layouts keep the existing Triton path.
            if (
                intermediate_state_cache is not None
                or replayssm_rawv is None
                or replayssm_rawv.shape[-2] < draft_token_num
                or intermediate_conv_window_cache.shape[1] < draft_token_num
            ):
                return False
            cache = self.state_layer_cache(layer.layer_id)
            rings = (
                replayssm_rawv,
                cache.replayssm_rawk,
                cache.replayssm_g,
                cache.replayssm_beta,
            )
            dtypes = (torch.bfloat16, torch.bfloat16, torch.float32, torch.float32)
            if any(t is None or t.dtype != dtype for t, dtype in zip(rings, dtypes)):
                return False
            if replayssm_rawv.shape[-2] < draft_token_num:
                return False
            expected_ring_shape = (
                ssm_states.shape[0],
                layer.num_v_heads,
                replayssm_rawv.shape[-2],
                128,
            )
            if (
                any(
                    t is None or tuple(t.shape) != expected_ring_shape
                    for t in rings[:3]
                )
                or tuple(rings[3].shape) != expected_ring_shape[:-1]
            ):
                return False
            if (
                layer.A_log.dtype != torch.float32
                or layer.dt_bias.dtype != torch.float32
            ):
                return False
            if (
                conv_states.dtype != torch.bfloat16
                or intermediate_conv_window_cache.dtype != torch.bfloat16
            ):
                return False
            seq_len, dim = mixed_qkv.shape[0], layer.num_v_heads * 128
            if (
                mixed_qkv.shape[1] != 3 * dim
                or mixed_qkv.stride(-1) != 1
                or a.shape
                not in (
                    (seq_len, dim),
                    (1, seq_len, dim),
                    (1, seq_len, layer.num_v_heads, 128),
                )
                or b.shape
                not in ((seq_len, layer.num_v_heads), (1, seq_len, layer.num_v_heads))
                or a.stride(-1) != 1
                or b.stride(-1) != 1
                or (a.ndim == 4 and a.stride(-2) != 128)
            ):
                return False
            # PLA reads/writes conv windows by stride; commit accepts either
            # dense axis order for conv state.
            if not intermediate_conv_window_cache.is_contiguous() and any(
                s <= 0 for s in intermediate_conv_window_cache.stride()
            ):
                return False
            return (
                conv_states.is_contiguous()
                or conv_states.transpose(-1, -2).is_contiguous()
            ) and all(t.is_contiguous() for t in (ssm_states, *rings))
        if intermediate_state_cache is None:
            # ReplaySSM: the ring replaces the per-step snapshots. The kernel
            # wrapper validates ring layout/dtypes and raises loudly (there is
            # no recurrent fallback without intermediate_ssm).
            return replayssm_rawv is not None
        if intermediate_state_cache.shape[1] < draft_token_num:
            return False
        if intermediate_state_cache.dtype != ssm_states.dtype:
            return False
        if tuple(intermediate_state_cache.shape[-3:]) != (
            layer.num_v_heads,
            layer.head_v_dim,
            layer.head_k_dim,
        ):
            return False
        return True

    @staticmethod
    def _run_dspark_cutedsl_mtp(
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        intermediate_conv_window_cache: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        replayssm_rawv: Optional[torch.Tensor] = None,
        replayssm_rawk: Optional[torch.Tensor] = None,
        replayssm_g: Optional[torch.Tensor] = None,
        replayssm_beta: Optional[torch.Tensor] = None,
        replayssm_ring_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fused_kda_decode_mtp_dspark = get_pla_op(
            "pla.decode.kda_mtp_sglang", "fused_kda_decode_mtp_dspark"
        )
        use_pla = fused_kda_decode_mtp_dspark is not None
        if not use_pla:
            from sglang.kernels.ops.attention.kda_decode_mtp import (
                fused_kda_decode_mtp_dspark,
            )

        seq_len = mixed_qkv.shape[0]
        h = layer.num_v_heads
        x_q, x_k, x_v = mixed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        x_q = x_q.reshape(1, seq_len, h, layer.head_q_dim)
        x_k = x_k.reshape(1, seq_len, h, layer.head_k_dim)
        x_v = x_v.reshape(1, seq_len, h, layer.head_v_dim)
        w_q, w_k, w_v = layer.conv_weights.split(
            [layer.q_dim, layer.k_dim, layer.v_dim], dim=0
        )
        cs_q, cs_k, cs_v = conv_states.split(
            [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
        )
        cs_q = cs_q.transpose(-1, -2)
        cs_k = cs_k.transpose(-1, -2)
        cs_v = cs_v.transpose(-1, -2)
        intermediate_conv_window_cache = intermediate_conv_window_cache.transpose(
            -1, -2
        )
        ic_q, ic_k, ic_v = intermediate_conv_window_cache.split(
            [layer.q_dim, layer.k_dim, layer.v_dim], dim=-2
        )
        # The kernel owns all 128 output channels and can fold gated RMSNorm
        # into the recurrence.
        onorm_gate = getattr(layer, "_k3_onorm_gate", None)
        onorm_params = KDAAttnBackend._get_kda_verify_onorm_params(layer)
        # Older PLA wrappers accept onorm_* keywords but raise when any is
        # non-null. Probe the actual ReplaySSM binding before launching Verify.
        apply_onorm = (
            onorm_gate is not None
            and onorm_params is not None
            and (
                not use_pla
                or get_pla_op("pla.decode.kda_mtp_sglang", "_verify_dspark_onorm")
                is not None
            )
        )
        if apply_onorm:
            onorm_weight, onorm_eps = onorm_params
            onorm_gate = onorm_gate.reshape(1, seq_len, h, layer.head_v_dim)
        else:
            onorm_weight = None
            onorm_eps = None
            onorm_gate = None

        a = a.reshape(1, seq_len, h, layer.head_k_dim)
        out = fused_kda_decode_mtp_dspark(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=a.view(1, seq_len, h, 128) if use_pla else a,
            beta=b.view(1, seq_len, h) if use_pla else b,
            A_log=layer.A_log.reshape(-1),
            dt_bias=layer.dt_bias.reshape(-1),
            recurrent_state=ssm_states,
            intermediate_ssm=intermediate_state_cache,
            intermediate_state_indices=intermediate_state_indices,
            intermediate_conv_q=ic_q,
            intermediate_conv_k=ic_k,
            intermediate_conv_v=ic_v,
            ssm_state_indices=cache_indices.to(torch.int32),
            cu_seqlens=query_start_loc.to(torch.int32),
            lower_bound=float(layer.lower_bound),
            scale=layer.head_q_dim**-0.5,
            replayssm_rawv=replayssm_rawv,
            replayssm_rawk=replayssm_rawk,
            replayssm_g=replayssm_g,
            replayssm_beta=replayssm_beta,
            **({} if use_pla else {"replayssm_ring_indices": replayssm_ring_indices}),
            onorm_gate=onorm_gate,
            onorm_weight=onorm_weight,
            onorm_eps=onorm_eps,
        )
        if use_pla:
            print_info_once(
                "USE PPU SAIL CUDA PLA kernel: fused_kda_decode_mtp_dspark (direct layout)"
            )
        if apply_onorm:
            layer._k3_onorm_consumed = True
        return out
