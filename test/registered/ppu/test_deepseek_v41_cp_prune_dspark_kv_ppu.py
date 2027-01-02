"""PPU accelerator regression for DSpark shadow-KV projection/store under CP aux pruning."""

from __future__ import annotations

from types import MethodType, SimpleNamespace
import unittest

import torch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=15, suite="extra-test-1-gpu-ppu")


def _dequant_v41_swa_rows(
    cache: torch.Tensor, slots: torch.Tensor, page_size: int
) -> torch.Tensor:
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    data_stride, scale_base, scale_stride = KVLayout.V41.row_addressing(page_size)
    out = []
    for s in slots.tolist():
        page, off = divmod(int(s), page_size)
        row_bytes = cache[page]
        fp8_vals = (
            row_bytes[off * data_stride : (off + 1) * data_stride]
            .view(torch.float8_e4m3fn)
            .float()
        )
        ue8m0 = row_bytes[
            scale_base + off * scale_stride : scale_base + (off + 1) * scale_stride
        ].to(torch.int32)
        scales = torch.exp2(ue8m0.float() - 127.0).unsqueeze(-1)
        out.append((fp8_vals.view(16, 32) * scales).reshape(512))
    return torch.stack(out, dim=0)


class TestDeepseekV41CPPruneDSparkKvPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU/CUDA device is required")

    def test_pruned_vs_unpruned_dspark_swa_kv_projection_and_store_multirequest(self):
        from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.layers.attention.deepseek_v4_backend import SWA_WINDOW
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
        from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
            PrefillPlacement,
            TargetHiddenKvInjector,
        )

        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.manual_seed(20270103)

        # Two long requests ([300, 420] = 720 global rows); pruning retains only the
        # final SWA_WINDOW=128 rows per request (256 rows total) before main_proj + CommitKvProj.
        extend_lens = [300, 420]
        total_rows = sum(extend_lens)
        aux_dim = 1024
        hidden_dim = 512
        head_dim = 512
        rope_dim = 64
        page_size = 64
        ring_size = 136
        num_stages = 2
        num_pages = 12

        inv = 1.0 / (
            10000 ** (torch.arange(0, rope_dim, 2, device=device).double() / rope_dim)
        )
        angles = torch.arange(1024, device=device).double()[:, None] * inv[None]
        freqs_cis = (
            torch.polar(torch.ones_like(angles), angles)
            .to(torch.complex64)
            .contiguous()
        )

        main_proj = ReplicatedLinear(
            aux_dim, hidden_dim, bias=False, params_dtype=torch.bfloat16
        ).to(device)
        main_proj.weight.data.normal_(0.0, 0.05)
        main_norm = RMSNorm(hidden_dim, 1e-6).to(device=device, dtype=torch.bfloat16)
        stages = []
        for sid in range(num_stages):
            wkv = ReplicatedLinear(
                hidden_dim, head_dim, bias=False, params_dtype=torch.bfloat16
            ).to(device)
            wkv.weight.data.normal_(0.0, 0.05)
            kv_norm = RMSNorm(head_dim, 1e-6).to(device=device, dtype=torch.bfloat16)
            stages.append(
                SimpleNamespace(
                    main_proj=main_proj if sid == 0 else None,
                    main_norm=main_norm if sid == 0 else None,
                    self_attn=SimpleNamespace(
                        layer_id=sid,
                        wkv=wkv,
                        kv_norm=kv_norm,
                        eps=1e-6,
                        freqs_cis=freqs_cis,
                    ),
                )
            )

        draft_model = SimpleNamespace(stages=stages)
        for fn_name in (
            "project_target_hidden",
            "project_commit_kv",
            "store_commit_kv",
            "write_target_hidden_kv",
        ):
            setattr(
                draft_model,
                fn_name,
                MethodType(getattr(DeepseekV4ForCausalLMDSpark, fn_name), draft_model),
            )

        aux_global = (
            torch.randn((total_rows, aux_dim), device=device, dtype=torch.bfloat16)
            * 0.25
        )
        positions_list = list(range(extend_lens[0])) + list(range(extend_lens[1]))
        positions = torch.tensor(positions_list, device=device, dtype=torch.int64)
        cache_loc = torch.arange(64, 64 + total_rows, device=device, dtype=torch.int64)

        # Ring SWA placement: older prompt rows get swa_loc = -1 (uncommitted), while the
        # final SWA_WINDOW=128 rows of req 0 (req_slot=1) and req 1 (req_slot=3) write live ring slots.
        swa_loc_list = []
        live_slots_expected = []
        req_slots = [1, 3]
        for req_slot, length in zip(req_slots, extend_lens):
            win_start = length - SWA_WINDOW
            for p in range(length):
                if p < win_start:
                    swa_loc_list.append(-1)
                else:
                    slot = req_slot * ring_size + (p % ring_size)
                    swa_loc_list.append(slot)
                    live_slots_expected.append(slot)
        swa_loc = torch.tensor(swa_loc_list, device=device, dtype=torch.int32)

        placement = PrefillPlacement(
            cache_loc=cache_loc,
            positions=positions,
            state_slot=None,
            final_pos=None,
            swa_loc=swa_loc,
        )

        aux_globals = []
        start = 0
        for n in extend_lens:
            aux_globals.extend(range(start + n - SWA_WINDOW, start + n))
            start += n
        pruned_indices = torch.tensor(aux_globals, device=device, dtype=torch.int64)
        aux_pruned = aux_global.index_select(0, pruned_indices)

        def run_injection(target_hidden: torch.Tensor, token_indices):
            swa_buffers = [
                torch.zeros(
                    num_pages,
                    KVLayout.V41.page_bytes(page_size),
                    dtype=torch.uint8,
                    device=device,
                )
                for _ in range(num_stages)
            ]
            pool = SimpleNamespace(
                uniform_fp8=False,
                swa_req_ring_size=ring_size,
                set_swa_key_buffer_radix_fused_norm_rope=lambda layer_id, swa_loc, kv, kv_weight, eps, freqs_cis, positions, q=None: fused_k_norm_rope_flashmla(
                    kv=kv,
                    kv_weight=kv_weight,
                    eps=eps,
                    freqs_cis=freqs_cis,
                    positions=positions,
                    out_loc=swa_loc,
                    kvcache=swa_buffers[layer_id],
                    page_size=page_size,
                    layout=KVLayout.V41,
                    q=q,
                ),
            )
            injector = TargetHiddenKvInjector(
                draft_model=draft_model,
                draft_model_runner=SimpleNamespace(
                    token_to_kv_pool=pool, runner_ids=SimpleNamespace()
                ),
                model_runner=SimpleNamespace(device=device),
                device=device,
                verify_num_draft_tokens=5,
                block_pos_offsets=torch.arange(5, device=device),
            )
            injector.inject_prefill(
                placement,
                target_hidden=target_hidden,
                token_indices=token_indices,
                target_hidden_is_projected=False,
            )
            return swa_buffers

        bufs_full = run_injection(aux_global, None)
        bufs_pruned = run_injection(aux_pruned, pruned_indices)

        live_slots = torch.tensor(live_slots_expected, device=device, dtype=torch.int64)
        all_slots = set(range(num_pages * page_size))
        untouched = torch.tensor(
            sorted(all_slots - set(live_slots_expected)),
            device=device,
            dtype=torch.int64,
        )

        for sid in range(num_stages):
            deq_full = _dequant_v41_swa_rows(bufs_full[sid], live_slots, page_size)
            deq_pruned = _dequant_v41_swa_rows(bufs_pruned[sid], live_slots, page_size)
            cos = torch.nn.functional.cosine_similarity(
                deq_full.flatten(), deq_pruned.flatten(), dim=0
            ).item()
            rel = ((deq_full - deq_pruned).norm() / deq_full.norm()).item()
            self.assertGreater(cos, 0.9999, f"stage {sid} SWA KV cos={cos}")
            self.assertLess(rel, 1e-2, f"stage {sid} SWA KV rel_l2={rel}")
            # Untouched ring/padding slots must remain identically zero in both runs
            self.assertTrue(
                torch.equal(
                    _dequant_v41_swa_rows(bufs_full[sid], untouched[:32], page_size),
                    _dequant_v41_swa_rows(bufs_pruned[sid], untouched[:32], page_size),
                )
            )


if __name__ == "__main__":
    unittest.main()
