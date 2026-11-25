from array import array
from typing import Iterable, List, Optional, Tuple

import torch
from torch import nn
from transformers.activations import ACT2FN

from sglang.srt.configs.step3p7 import Step3p7Config
from sglang.srt.configs.step5 import get_step5_text_config
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    prepare_mm_inputs,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.step3_vl import embed_step3_image_items
from sglang.srt.models.step3_vl_10b import PerceptionEncoder
from sglang.srt.models.step3p5 import Step3p5ForCausalLM
from sglang.srt.models.step5 import Step5ForCausalLM
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_mm, get_parallel


class Step3p7ForConditionalGeneration(nn.Module):
    # NVFP4 checkpoints (e.g. huangyu-nv/step3p7-nvfp4-moe-only-kvfp8) use
    # "model.language_model." prefix, while sglang parameters are named
    # "language_model.model.". This mapper remaps the quantization ignore
    # patterns so that is_layer_skipped works correctly.
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "language_model.model.",
            "model.vision_model": "vision_model",
            "model.vit_large_projector": "vit_large_projector",
        }
    )

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        language_model_cls = (
            Step5ForCausalLM
            if get_step5_text_config(config) is not None
            else Step3p5ForCausalLM
        )
        return language_model_cls.get_model_config_for_expert_location(
            config.text_config
        )

    def __init__(
        self,
        config: Step3p7Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        *,
        valid_vocab_size: Optional[int] = None,
    ):
        super().__init__()
        self.config = config

        use_data_parallel = (
            get_mm().mm_enable_dp_encoder or get_parallel().attn_dp_size > 1
        )
        self.vision_model = PerceptionEncoder(
            config.vision_config,
            ACT2FN[config.vision_config.hidden_act],
            quant_config=None,  # Vision weights are not quantized
            prefix=add_prefix("vision_model", prefix),
            use_data_parallel=use_data_parallel,
        )
        self.vit_large_projector = ColumnParallelLinear(
            config.vision_config.width * 4,
            config.text_config.hidden_size,
            bias=config.projector_bias,
            gather_output=not use_data_parallel,
            quant_config=None,  # Projector weights are bf16
            prefix=add_prefix("vit_large_projector", prefix),
            parallel_group="replicated" if use_data_parallel else "tp",
        )
        language_model_cls = Step3p5ForCausalLM
        language_kwargs = {}
        self.kv_cache_dtype_full_attention_only = (
            get_step5_text_config(config) is not None
        )
        if self.kv_cache_dtype_full_attention_only:
            language_model_cls = Step5ForCausalLM
            language_kwargs["valid_vocab_size"] = valid_vocab_size
        self.language_model = language_model_cls(
            config=config.text_config,
            quant_config=quant_config,
            prefix=add_prefix("language_model", prefix),
            **language_kwargs,
        )
        self.pp_group = get_parallel().pp_group

    @property
    def model(self):
        # The CP runner drives the language body directly and applies the
        # logits step itself on the gathered hidden states.
        return self.language_model.model

    @property
    def lm_head(self):
        return self.language_model.lm_head

    @property
    def logits_processor(self):
        return self.language_model.logits_processor

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def prepare_cp_inputs(self, forward_batch, **kwargs):
        """Finish full-sequence embedding injection before the runner shards tokens."""
        input_embeds = kwargs.pop("input_embeds", None)
        if input_embeds is None or forward_batch.contains_mm_inputs():
            input_embeds = prepare_mm_inputs(
                forward_batch.input_ids,
                forward_batch,
                self.language_model,
                kwargs,
                multimodal_model=self,
                data_embedding_funcs={Modality.IMAGE: self.get_image_feature},
            )
        return input_embeds, forward_batch.positions, kwargs

    @property
    def layer_selection(self):
        # The Step5 runner consumes the backbone's exact FULL/SWA partition.
        return self.language_model.layer_selection

    @property
    def start_layer(self):
        return self.language_model.start_layer

    @property
    def end_layer(self):
        return self.language_model.end_layer

    def _get_vision_model_output(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.vision_model(input_tensor)

    @property
    def device(self) -> torch.device:
        return self.vit_large_projector.weight.device

    def _process_image_features(self, image_features: torch.Tensor) -> torch.Tensor:
        # Batched vision outputs may be strided after patch packing. Keep the
        # projector on the optimized CuTeDSL BF16 GEMM path with K-major input.
        image_features, _ = self.vit_large_projector(image_features.contiguous())
        return image_features

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        return embed_step3_image_items(
            items,
            dtype=self.vision_model.dtype,
            device=self.device,
            encode=lambda pixels: self._process_image_features(
                self._get_vision_model_output(pixels)
            ),
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            data_embedding_funcs={
                Modality.IMAGE: self.get_image_feature,
            },
            positions=positions,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        return hidden_states

    def get_embed_and_head(self):
        return self.language_model.get_embed_and_head()

    def set_embed_and_head(self, embed, head):
        self.language_model.set_embed_and_head(embed, head)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        if get_step5_text_config(self.config) is not None:
            return self._load_step5_weights(weights)

        vision_weights = []
        language_weights = []

        for name, loaded_weight in weights:
            # NVFP4 checkpoints use "model.language_model." prefix for
            # language weights and "model.vision_model." for vision weights,
            # while FP8 checkpoints use "model." and "vision_model." directly.
            name = name.replace("language_model.", "", 1)

            if "vision_model" in name or "vit_large_projector" in name:
                # Strip leading "model." for vision weights (NVFP4 format)
                if name.startswith("model."):
                    name = name[len("model.") :]
                name = name.replace(r".attn.in_proj_weight", r".attn.qkv_proj.weight")
                name = name.replace(r".attn.in_proj_bias", r".attn.qkv_proj.bias")
                name = name.replace(r".attn.out_proj.bias", r".attn.proj.bias")
                name = name.replace(r".attn.out_proj.weight", r".attn.proj.weight")
                name = name.replace(".mlp.c_fc", ".mlp.fc1")
                name = name.replace(".mlp.c_proj", ".mlp.fc2")
                vision_weights.append((name, loaded_weight))
            else:
                language_weights.append((name, loaded_weight))

        # Load vision tower weights
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        for name, loaded_weight in vision_weights:
            if name not in params_dict:
                raise ValueError(f"Weight {name} not found in params_dict")
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)

        # Load language model weights
        if language_weights:
            self.language_model.load_weights(language_weights)

    def _load_step5_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """Stream the full checkpoint, retaining strict coverage in both towers."""
        vision_params = {
            name: param
            for name, param in self.named_parameters(remove_duplicate=False)
            if name.startswith(("vision_model.", "vit_large_projector."))
        }
        seen = set()

        def language_weights():
            for name, weight in weights:
                name = name.replace("language_model.", "", 1)
                vision_name = name.removeprefix("model.")
                if not vision_name.startswith(
                    ("vision_model.", "vit_large_projector.")
                ):
                    yield name, weight
                    continue
                for old, new in (
                    (".attn.in_proj_weight", ".attn.qkv_proj.weight"),
                    (".attn.in_proj_bias", ".attn.qkv_proj.bias"),
                    (".attn.out_proj.", ".attn.proj."),
                    (".mlp.c_fc", ".mlp.fc1"),
                    (".mlp.c_proj", ".mlp.fc2"),
                ):
                    vision_name = vision_name.replace(old, new)
                if vision_name not in vision_params or vision_name in seen:
                    raise ValueError(
                        f"Unknown or duplicate Step5 vision weight: {name}"
                    )
                if weight.dtype != torch.bfloat16:
                    raise ValueError(f"Step5 vision weight must be BF16: {name}")
                param = vision_params[vision_name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, weight)
                seen.add(vision_name)

        loaded = self.language_model.load_weights(language_weights())
        missing = vision_params.keys() - seen
        if missing:
            raise ValueError(f"Step5 vision is missing weights: {sorted(missing)[:16]}")
        return seen | {"language_model." + name for name in loaded}


EntryClass = Step3p7ForConditionalGeneration
