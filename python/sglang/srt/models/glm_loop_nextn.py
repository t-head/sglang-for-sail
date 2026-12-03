# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The GLM LoopLM MTP/NextN draft head.

The checkpoint stores the draft at the physical layer after the loop region,
while the target's layers were expanded into effective slots. The draft is one
layer and is never expanded.
"""

from __future__ import annotations

import logging
from typing import Iterable, Tuple

import torch

from sglang.srt.configs.glm_loop import resolve_glm_loop_layout
from sglang.srt.layers.attention.dsa.dsa_loop import PaddedQueryBuffer
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN
from sglang.srt.models.glm_loop import (
    attach_padded_query_buffer,
    enable_small_m_gemv,
    iter_glm_loop_nextn_weights,
    serve_block_fp8_experts_as_mxfp8,
)
from sglang.srt.models.utils import WeightsMapper

logger = logging.getLogger(__name__)


class GlmLoopForConditionalGenerationNextN(Glm5NextForConditionalGenerationNextN):
    # enorm/hnorm run on RMSNorm like every target norm, so the draft keeps the
    # reference's eh_proj input bit for bit.
    fuse_eh_norm = False
    # A per-layer quantization map names the checkpoint shards of the fused
    # projections; the loader resolves the draft's through the target's mapping.
    packed_modules_mapping = Glm5NextForConditionalGeneration.packed_modules_mapping

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        serve_block_fp8_experts_as_mxfp8(quant_config)
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.is_mrope_enabled = "mrope_section" in (self.config.rope_scaling or {})
        # Like every target slot, the draft never takes the batch-level dense MHA
        # one-shot, which runs a short prefill on other kernels than decode does.
        attn = self.model.decoder.self_attn
        attn.loop_force_mla = True
        attn.attn_mqa.loop_force_mla = True
        self.query_buffer = PaddedQueryBuffer()
        attach_padded_query_buffer(attn, self.query_buffer)
        enable_small_m_gemv(self.model.decoder)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        pp_proxy_tensors=None,
    ) -> torch.Tensor:
        if self.is_mrope_enabled:
            # The draft rotates the same axes as the target it verifies for.
            positions = forward_batch.mrope_positions
        try:
            return super().forward(
                input_ids, positions, forward_batch, pp_proxy_tensors
            )
        finally:
            self.query_buffer.reset()

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
        """Module-name rules for the draft, keyed on the physical MTP layer.

        This maps the quantization config's exclusion entries, which name
        checkpoint modules. Weight tensors take the arithmetic remap in
        ``load_weights`` instead, because the loader's nextn branch keys on
        the expanded ``num_hidden_layers``.
        """
        layout = _require_layout(config)
        physical = layout.physical_layers
        draft_rules: dict[str, str] = {}
        for ckpt_prefix in (
            f"model.language_model.layers.{physical}",
            f"model.layers.{physical}",
        ):
            # eh_proj/enorm/hnorm sit beside the block under `model`.
            draft_rules[f"{ckpt_prefix}.eh_proj"] = "model.eh_proj"
            draft_rules[f"{ckpt_prefix}.enorm"] = "model.enorm"
            draft_rules[f"{ckpt_prefix}.hnorm"] = "model.hnorm"
            draft_rules[ckpt_prefix] = "model.decoder"
        return Glm5NextForConditionalGeneration.hf_to_sglang_mapper | WeightsMapper(
            orig_to_new_substr=draft_rules,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        # The parent keeps the draft layer at the expanded num_hidden_layers and
        # turns on the q_a/kv_a fusion its fused projection is built for.
        layout = _require_layout(self.config)
        return super().load_weights(iter_glm_loop_nextn_weights(weights, layout))


def _require_layout(config):
    layout = resolve_glm_loop_layout(getattr(config, "text_config", config))
    if layout is None:
        raise ValueError(
            "GlmLoopForConditionalGenerationNextN requires the loop_* layout "
            "fields in the checkpoint config"
        )
    return layout


EntryClass = [GlmLoopForConditionalGenerationNextN]
