"""Optional M890P routed W4A4 MegaMoE for the DSV4.1 target model."""

from importlib import import_module

import torch


_EP, _EXPERTS, _TOPK, _HIDDEN, _INTER = 64, 448, 6, 5120, 2304
_SCHEDULE = dict(
    bm=32,
    bn=256,
    bk=64,
    num_warps=4,
    stages=2,
    num_ctas=140,
    num_copy_ctas=0,
    use_wp=False,
    fast_half=True,
    weight_rt=True,
)


def _load_provider():
    # Some PPU distributions bundle the provider alongside the MoE adapter.
    for package in ("sglang.srt.layers.moe._tirx", "tirx_flash_mla"):
        name = f"{package}.kernels.mega_moe_fp4_ep_890p"
        try:
            return import_module(name)
        except ModuleNotFoundError as exc:
            if not (exc.name == name or name.startswith(f"{exc.name}.")):
                raise
    raise ImportError(
        "SGLANG_EXPERIMENT_PPU_TIRX_W4A4 requires an EP64-capable TIRx W4A4 provider"
    )


class TirxRoutedWorkspace:
    @staticmethod
    def supports(ep, experts, topk, hidden, inter, cap, shared, mma_type, activation):
        # Use rank-invariant geometry, never local token count, to select collectives.
        return (ep, experts, topk, hidden, inter) == (
            _EP,
            _EXPERTS,
            _TOPK,
            _HIDDEN,
            _INTER,
        ) and (
            0 < cap <= 4096
            and shared == 0
            and mma_type == "mxf4xmxf4"
            and activation == "swiglu"
        )

    def __init__(self, group, cap):
        provider = _load_provider()
        self._run = provider.fp4_fp4_mega_moe_ep_890p
        self._ws = provider.MegaMoE890PEPWorkspace.create(
            group, cap, _EXPERTS, _TOPK, _HIDDEN, _INTER, enable_expert_balance=False
        )
        self.buffer = self._ws.sym_buf
        # Prime the provider's compile cache with exactly its forward key so graph
        # capture has no compilation side effects. Do not replace a global compiler.
        provider.compile_mega_moe_fp4_ep_890p(
            **_SCHEDULE,
            hgcc_profile="dg_core",
            max_vreg_override=None,
            llvm_extra=(),
            with_shared=False,
            resident_width=0,
            dispatched=False,
            enable_helpers=False,
            geometry=(_HIDDEN, _INTER, _EXPERTS, _TOPK, _EP),
        )

    def forward(self, x, ids, weights, experts, stats, clamp):
        if (
            x.dtype != torch.bfloat16
            or ids.shape != weights.shape
            or ids.shape != (x.shape[0], _TOPK)
        ):
            raise ValueError(
                "Expected BF16 activations and one row of six routes per token"
            )
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        self._run(
            x.contiguous(),
            ids.contiguous(),
            weights.contiguous(),
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            out,
            self._ws,
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=clamp,
            push_disp=True,
            **_SCHEDULE,
        )
        return out
