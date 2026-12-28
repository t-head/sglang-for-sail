"""Online channel-wise FP8 W8A8 linear quantization and SAIL Kimi integration."""

import logging
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Tuple

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.quantization.fp8_utils import gemm_nt_f8f8bf16
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.runtime_context import get_exec, get_parallel, get_platform
from sglang.srt.utils import get_device_sm

SAIL_KIMI_W8A8_IN_MEMORY_UPDATE_ERROR = (
    "Kimi online W8A8 (SGLANG_SAIL_KIMI_DENSE_W8A8=1) does not support "
    "in-memory or IPC online weight updates: restoring all BF16 projections "
    "can exhaust device memory and IPC bypasses BF16 restore and FP8 "
    "requantization. Use update_weights_from_disk for checkpoint reloads."
)

SAIL_KIMI_W8A8_WEIGHT_EXPORT_ERROR = (
    "Kimi online W8A8 (SGLANG_SAIL_KIMI_DENSE_W8A8=1) stores channel-wise FP8 "
    "dense weights with separate channel_scale buffers that cannot be exported "
    "as remote-instance weight seeds."
)


def sail_is_kimi_w8a8_enabled(hf_config: Any = None) -> bool:
    if not (get_platform().is_sail and envs.SGLANG_SAIL_KIMI_DENSE_W8A8.get()):
        return False
    if hf_config is None:
        return True
    from sglang.srt.configs.model_config import is_kimi_k3

    return is_kimi_k3(hf_config)


def sail_kimi_presharded_shard_config_entries(model_config: Any) -> Dict[str, Any]:
    entries: Dict[str, Any] = {}
    if sail_is_kimi_w8a8_enabled(getattr(model_config, "hf_config", None)):
        parallel = get_parallel()
        entries["sail_kimi_dense_w8a8"] = True
        if envs.SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA.get():
            entries["sail_kimi_dense_w8a8_extra"] = True
        if parallel.dcp_enabled and parallel.dcp_replicate_q_proj:
            entries["sail_kimi_dense_replicated_q"] = True
    if get_platform().is_sail:
        if envs.SGLANG_SAIL_DFLASH_MLP_W8A8.get():
            entries["sail_dflash_mlp_w8a8"] = True
        if envs.SGLANG_SAIL_DFLASH_FC_W8A8.get():
            entries["sail_dflash_fc_w8a8"] = True
    return entries


def sail_reject_kimi_w8a8_loader(model_config: Any, load_format: str) -> None:
    if sail_is_kimi_w8a8_enabled(getattr(model_config, "hf_config", None)):
        raise ValueError(
            f"Kimi online W8A8 (SGLANG_SAIL_KIMI_DENSE_W8A8=1) does not support "
            f"load_format={load_format!r}: use default or presharded loading instead."
        )


def sail_reject_kimi_w8a8_ipc(model_config: Any, *, where: str) -> None:
    if sail_is_kimi_w8a8_enabled(getattr(model_config, "hf_config", None)):
        from sglang.srt.weight_cache.protocol import UnsupportedQuantForIPCError

        raise UnsupportedQuantForIPCError(
            f"[weight_cache:{where}] Kimi online W8A8 (SGLANG_SAIL_KIMI_DENSE_W8A8=1) "
            "changes BF16 projections to channel-wise FP8 after loading. The IPC "
            "client expects BF16 weights. Use --weight-cache-mode off with W8A8."
        )


class OnlineChannelwiseFp8LinearMethod(UnquantizedLinearMethod):
    """Online per-channel FP8 weight + per-token FP8 activation linear method.

    Note: ``apply_into`` dispatches ``gemm_nt_f8f8bf16`` and currently requires
    SAIL DeepGEMM (validated by the SAIL enablement entry point).
    """

    is_online_channelwise_fp8 = True
    accepts_prequantized_input = True

    # A tile holds at most 1M weights (or one output channel for wider layers).
    _reload_tile_elements = 1 << 20

    def _reload_rows(self, weight: torch.Tensor) -> int:
        return max(1, self._reload_tile_elements // weight.shape[1])

    def is_reload_staged_on_host(self, layer: torch.nn.Module) -> bool:
        return getattr(layer, "_reload_on_host", False) is True

    def _clear_reload_state(self, layer: torch.nn.Module) -> None:
        for attr in (
            "_reload_fp8_weight",
            "_reload_backup_fp8_weight",
            "_reload_backup_channel_scale",
            "_reload_device_dirty",
            "_reload_on_host",
        ):
            if hasattr(layer, attr):
                delattr(layer, attr)

    def stage_reload_on_host(self, layer: torch.nn.Module) -> None:
        packed = layer.weight.detach()
        backup_weight = packed.cpu().clone()
        backup_scale = layer.channel_scale.detach().cpu().clone()
        host = torch.empty(packed.shape, dtype=torch.bfloat16, device="cpu")
        scales = backup_scale.view(-1, 1)
        rows = self._reload_rows(packed)
        for start in range(0, packed.shape[0], rows):
            tile = slice(start, start + rows)
            host[tile].copy_(backup_weight[tile].float().mul_(scales[tile]))
        layer._reload_fp8_weight = packed
        layer._reload_backup_fp8_weight = backup_weight
        layer._reload_backup_channel_scale = backup_scale
        layer._reload_device_dirty = False
        layer.weight.data = host
        layer._reload_on_host = True

    def abort_reload_from_host(self, layer: torch.nn.Module) -> None:
        packed = getattr(layer, "_reload_fp8_weight", None)
        if packed is not None:
            if getattr(layer, "_reload_device_dirty", False) is True:
                backup_weight = getattr(layer, "_reload_backup_fp8_weight", None)
                backup_scale = getattr(layer, "_reload_backup_channel_scale", None)
                if backup_weight is not None:
                    rows = self._reload_rows(packed)
                    for start in range(0, packed.shape[0], rows):
                        tile = slice(start, start + rows)
                        packed[tile].copy_(backup_weight[tile])
                if backup_scale is not None:
                    layer.channel_scale.copy_(backup_scale)
            layer.weight.data = packed
        self._clear_reload_state(layer)
        self._run_post_quant_hooks(layer)

    def commit_reload_from_host(self, layer: torch.nn.Module) -> None:
        self._clear_reload_state(layer)

    @staticmethod
    def _run_post_quant_hooks(layer: torch.nn.Module) -> None:
        hooks = getattr(layer, "_sail_post_fp8_weight_hooks", None)
        if not hooks:
            return
        for hook in hooks:
            hook()

    def finish_reload_from_host(
        self, layer: torch.nn.Module, target_device: torch.device
    ) -> None:
        packed = layer._reload_fp8_weight
        rows = self._reload_rows(packed)
        layer._reload_device_dirty = True
        for start in range(0, packed.shape[0], rows):
            tile = slice(start, start + rows)
            if packed.device.type == "cpu":
                # Offload graphs replay copies from these original host addresses.
                q, scale = sglang_per_token_quant_fp8(
                    layer.weight[tile].to(target_device)
                )
                packed[tile].copy_(q)
                layer.channel_scale[tile].copy_(scale)
            else:
                sglang_per_token_quant_fp8(
                    layer.weight[tile].to(packed.device),
                    output_q=packed[tile],
                    output_s=layer.channel_scale[tile],
                )
        layer.weight.data = packed
        if hasattr(layer, "_reload_on_host"):
            del layer._reload_on_host
        # Retain host backups while inside host_staged_reload_context so a
        # failure on a later layer can still roll this layer back atomically.
        if not hasattr(layer, "_reload_backup_fp8_weight"):
            if hasattr(layer, "_reload_fp8_weight"):
                del layer._reload_fp8_weight
            if hasattr(layer, "_reload_device_dirty"):
                del layer._reload_device_dirty
        self._run_post_quant_hooks(layer)

    def postprocess_on_host_if_staged(
        self, layer: torch.nn.Module, target_device: torch.device
    ) -> bool:
        if not self.is_reload_staged_on_host(layer):
            return False
        self.finish_reload_from_host(layer, target_device)
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.weight.dtype == torch.float8_e4m3fn:
            self._run_post_quant_hooks(layer)
            return
        if hasattr(layer, "_reload_fp8_weight"):
            sglang_per_token_quant_fp8(
                layer.weight.data.contiguous(),
                output_q=layer._reload_fp8_weight,
                output_s=layer.channel_scale,
            )
            layer.weight.data = layer._reload_fp8_weight
            del layer._reload_fp8_weight
            self._run_post_quant_hooks(layer)
            return
        weight, scale = sglang_per_token_quant_fp8(layer.weight.data.contiguous())
        layer.weight.data = weight
        layer.register_buffer("channel_scale", scale)
        self._run_post_quant_hooks(layer)

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        # The checkpoint loaders write BF16 shards into the existing Parameter.
        if self.is_reload_staged_on_host(layer):
            return
        if layer.weight.dtype == torch.float8_e4m3fn:
            # A captured GEMM references both allocations. Retain its FP8
            # destination while the checkpoint loader writes BF16 shards.
            layer._reload_fp8_weight = layer.weight.detach()
            layer.weight.data = (layer.weight.data.float() * layer.channel_scale).to(
                torch.bfloat16
            )

    def apply(self, layer: torch.nn.Module, x, bias=None):
        if isinstance(x, tuple):
            q, _scale = x
            output = q.new_empty(
                (*q.shape[:-1], layer.weight.shape[0]), dtype=torch.bfloat16
            )
            return self.apply_into(layer, x, output, bias)
        if x.dtype != torch.bfloat16:
            raise ValueError(
                f"OnlineChannelwiseFp8LinearMethod expects bfloat16 input, got {x.dtype}"
            )
        output = x.new_empty(
            (*x.shape[:-1], layer.weight.shape[0]), dtype=torch.bfloat16
        )
        return self.apply_into(layer, x, output, bias)

    def apply_into(
        self,
        layer: torch.nn.Module,
        x,
        output: torch.Tensor,
        bias=None,
    ):
        # Currently backed by SAIL DeepGEMM via gemm_nt_f8f8bf16 (BF16 output).
        if output.dtype != torch.bfloat16:
            raise ValueError(
                f"OnlineChannelwiseFp8LinearMethod expects bfloat16 output, got {output.dtype}"
            )
        if isinstance(x, tuple):
            q, scale = x
            if q.numel() == 0:
                return output
            if q.ndim != 2:
                q = q.reshape(-1, q.shape[-1])
            if not q.is_contiguous():
                q = q.contiguous()
            if scale.ndim != 2 or scale.shape[1] != 1:
                scale = scale.reshape(-1, 1)
            if not scale.is_contiguous():
                scale = scale.contiguous()
            m_rows = q.shape[0]
        else:
            if x.dtype != torch.bfloat16:
                raise ValueError(
                    f"OnlineChannelwiseFp8LinearMethod expects bfloat16 input, got {x.dtype}"
                )
            if x.numel() == 0:
                return output
            flat = x.reshape(-1, x.shape[-1]).contiguous()
            q, scale = sglang_per_token_quant_fp8(flat)
            m_rows = flat.shape[0]
        shape = (m_rows, layer.weight.shape[0])
        target = (
            output.view(shape) if output.is_contiguous() else output.new_empty(shape)
        )
        gemm_nt_f8f8bf16(q, scale, layer.weight, layer.channel_scale, target)
        if bias is not None:
            target.add_(bias)
        if not output.is_contiguous():
            output.copy_(target.view_as(output))
        return output


@contextmanager
def host_staged_reload_context(
    model: torch.nn.Module, target_device: torch.device
) -> Iterator[None]:
    """Stage online channel-wise FP8 weights as host BF16 shadows for disk reload.

    Retains host backups of the original FP8 weights and channel scales until
    the entire reload completes; restores both references and contents in place
    if staging, checkpoint loading, or host-to-device requantization raises.
    """
    staged: List[Tuple[torch.nn.Module, OnlineChannelwiseFp8LinearMethod]] = []
    try:
        for module in model.modules():
            qm = getattr(module, "quant_method", None)
            if getattr(qm, "is_online_channelwise_fp8", False) is not True:
                continue
            if qm.is_reload_staged_on_host(module):
                continue
            if (
                module.weight.dtype == torch.float8_e4m3fn
                and module.weight.device.type in ("cpu", target_device.type)
            ):
                qm.stage_reload_on_host(module)
                staged.append((module, qm))
        yield
    except BaseException:
        for module, qm in staged:
            qm.abort_reload_from_host(module)
        raise
    else:
        for module, qm in staged:
            qm.commit_reload_from_host(module)


def _is_deterministic_inference_enabled() -> bool:
    if is_batch_invariant_mode_enabled():
        return True
    try:
        return bool(get_exec().deterministic.enable_deterministic_inference)
    except ValueError:
        return False


def sail_enable_kimi_dense_fp8(layers: torch.nn.Module) -> None:
    if not get_platform().is_sail:
        raise ValueError(
            "Kimi channel-wise W8A8 (SGLANG_SAIL_KIMI_DENSE_W8A8=1) is currently "
            "supported only on SAIL DeepGEMM."
        )
    if get_device_sm() < 89:
        raise ValueError(
            "Kimi channel-wise W8A8 (SGLANG_SAIL_KIMI_DENSE_W8A8=1) requires "
            "SAIL/PPU SM >= 89 FP8 support."
        )
    if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        raise ValueError(
            "Kimi channel-wise W8A8 (SGLANG_SAIL_KIMI_DENSE_W8A8=1) requires "
            "SAIL JIT DeepGEMM (deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM=True)."
        )
    if _is_deterministic_inference_enabled():
        raise ValueError(
            "Kimi channel-wise W8A8 (SGLANG_SAIL_KIMI_DENSE_W8A8=1) does not "
            "support --enable-deterministic-inference."
        )
    projections = {
        "gate_up_proj",
        "down_proj",
        "routed_expert_up_proj",
        "qkv_proj",
        "fused_qkvg_proj",
        "fused_qkvgbfa_proj",
        "fused_qkvbfg_a_proj",
        "fused_qkv_a_proj_with_mqa",
        "q_proj",
        "q_a_proj",
        "kv_a_proj_with_mqa",
        "o_proj",
    }
    if envs.SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA.get():
        projections.update({"routed_expert_down_proj", "g_proj"})
    parallel = get_parallel()
    replicated_q = set()
    if parallel.dcp_enabled and parallel.dcp_replicate_q_proj:
        from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

        # DCP gathers the standalone MLA Q weight for a BF16 linear.
        # With Q-LoRA it gathers q_b_proj, already outside the selection above.
        replicated_q = {
            attn.q_proj
            for attn in layers.modules()
            if isinstance(attn, DeepseekV2AttentionMLA) and not attn.has_q_b_proj
        }
    count = 0
    for name, layer in layers.named_modules():
        if name.rsplit(".", 1)[-1] not in projections or ".indexer." in name:
            continue
        if layer in replicated_q:
            continue
        if type(getattr(layer, "quant_method", None)) is not UnquantizedLinearMethod:
            continue
        weight = layer.weight
        if (
            weight.dtype == torch.bfloat16
            and weight.shape[0] >= 64
            and weight.shape[1] % 16 == 0
        ):
            layer.quant_method = OnlineChannelwiseFp8LinearMethod()
            count += 1
    # Keep cached BF16-only fusion eligibility flags in sync with quantized layers.
    for module in layers.modules():
        up_proj = getattr(module, "routed_expert_up_proj", None)
        if getattr(
            getattr(up_proj, "quant_method", None), "is_online_channelwise_fp8", False
        ) and getattr(module, "_gemm_ag_up_eligible", False):
            module._gemm_ag_up_eligible = False
    logging.getLogger(__name__).info(
        "Enabled SAIL channel-wise W8A8 on %d Kimi projections", count
    )


def sail_enable_dflash_mlp_fp8(model: torch.nn.Module) -> int:
    """Opt-in SAIL channel-wise FP8 W8A8 for DFlash draft MLP layers.

    Excludes ``fc`` by default (keeping it BF16 preserves speculative
    acceptance length on real traffic); set ``SGLANG_SAIL_DFLASH_FC_W8A8=1``
    to include ``fc`` explicitly.
    """
    if not (
        get_platform().is_sail
        and (
            envs.SGLANG_SAIL_DFLASH_MLP_W8A8.get()
            or envs.SGLANG_SAIL_DFLASH_FC_W8A8.get()
        )
    ):
        return 0
    if get_device_sm() < 89 or not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        return 0
    if _is_deterministic_inference_enabled():
        return 0
    include_mlp = envs.SGLANG_SAIL_DFLASH_MLP_W8A8.get()
    include_fc = envs.SGLANG_SAIL_DFLASH_FC_W8A8.get()
    count = 0
    for name, layer in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        eligible = (
            include_mlp
            and ".mlp." in f".{name}."
            and leaf in {"gate_up_proj", "down_proj"}
        ) or (include_fc and leaf == "fc")
        if not eligible:
            continue
        if type(getattr(layer, "quant_method", None)) is not UnquantizedLinearMethod:
            continue
        weight = getattr(layer, "weight", None)
        if (
            weight is not None
            and weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and weight.shape[0] >= 64
            and weight.shape[1] % 16 == 0
        ):
            layer.quant_method = OnlineChannelwiseFp8LinearMethod()
            count += 1
    if count:
        logging.getLogger(__name__).info(
            "Enabled SAIL channel-wise W8A8 on %d DFlash draft projections (fc=%s)",
            count,
            include_fc,
        )
    return count
