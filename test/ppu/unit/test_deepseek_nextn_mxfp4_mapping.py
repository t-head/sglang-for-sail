"""Exercise the actual resolver and actual mapping code without GPU imports."""

import ast
import unittest
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]


def extract(path, name):
    tree = ast.parse(path.read_text())
    return next(
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name
    )


scope = dict(
    dataclass=dataclass,
    field=field,
    WeightsMapping=dict,
    Optional=__import__("typing").Optional,
)
mapper = extract(ROOT / "python/sglang/srt/models/utils.py", "WeightsMapper")
exec(
    compile(
        ast.fix_missing_locations(
            ast.Module(
                body=[
                    ast.ImportFrom(
                        module="__future__",
                        names=[ast.alias(name="annotations")],
                        level=0,
                    ),
                    mapper,
                ],
                type_ignores=[],
            )
        ),
        "<actual WeightsMapper>",
        "exec",
    ),
    scope,
)
scope["deepcopy"] = deepcopy
resolver = extract(
    ROOT / "python/sglang/srt/models/deepseek_nextn.py", "_resolve_nextn_quant_config"
)
exec(
    compile(
        ast.fix_missing_locations(ast.Module(body=[resolver], type_ignores=[])),
        "<actual resolver>",
        "exec",
    ),
    scope,
)


class Quant:
    def __init__(self, n):
        self.fp8_channelwise_layers = [
            f"model.layers.{n}.self_attn.q_b_proj",
            "model.layers.4.self_attn.q_b_proj",
            f"model.layers.{n}0.self_attn.q_b_proj",
        ]
        self.ignored_layers = [f"model.layers.{n}.mlp.gate", "lm_head"]

    def get_name(self):
        return "mxfp4"

    def apply_weight_name_mapper(self, mapper):
        self.fp8_channelwise_layers = mapper.apply_list(self.fp8_channelwise_layers)
        self.ignored_layers = mapper.apply_list(self.ignored_layers)


class MappingTest(unittest.TestCase):
    def test_dynamic_layer_and_isolation(self):
        for n in (12, 45, 61):
            with self.subTest(n=n):
                target = Quant(n)
                before = deepcopy(target.__dict__)
                draft = scope["_resolve_nextn_quant_config"](
                    None, SimpleNamespace(num_hidden_layers=n), target
                )
                self.assertEqual(target.__dict__, before)
                self.assertIsNot(draft, target)
                self.assertEqual(
                    draft.fp8_channelwise_layers[0], "model.decoder.self_attn.q_b_proj"
                )
                self.assertEqual(
                    draft.ignored_layers, ["model.decoder.mlp.gate", "lm_head"]
                )
                self.assertEqual(
                    draft.fp8_channelwise_layers[1:], target.fp8_channelwise_layers[1:]
                )
                draft.ignored_layers.append("extra")
                self.assertEqual(target.__dict__, before)

    def test_no_quantization(self):
        self.assertIsNone(
            scope["_resolve_nextn_quant_config"](
                None, SimpleNamespace(num_hidden_layers=45), None
            )
        )

    def test_special_weights_follow_loader_root_mapping(self):
        target = Quant(45)
        special = ("eh_proj", "enorm", "hnorm", "shared_head.norm")
        target.ignored_layers += ["model.layers.45." + n for n in special]
        draft = scope["_resolve_nextn_quant_config"](
            None, SimpleNamespace(num_hidden_layers=45), target
        )
        self.assertEqual(draft.ignored_layers[2:], ["model." + n for n in special])
        self.assertTrue(
            all(n.startswith("model.layers.45.") for n in target.ignored_layers[2:])
        )

    def test_legacy_already_mapped_special_names(self):
        target = Quant(61)
        target.ignored_layers += ["model.decoder.eh_proj"]
        draft = scope["_resolve_nextn_quant_config"](
            None, SimpleNamespace(num_hidden_layers=61), target
        )
        self.assertEqual(draft.ignored_layers[-1], "model.eh_proj")


if __name__ == "__main__":
    unittest.main()
