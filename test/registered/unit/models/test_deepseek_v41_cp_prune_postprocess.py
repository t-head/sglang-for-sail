"""CPU bitwise contract regressions for DeepSeek-V4.1 CP output postprocess pruning."""

from __future__ import annotations

import ast
import unittest
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace as NS
from typing import List, Optional, Tuple

import torch

from sglang.srt.utils.device import async_h2d
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


PKG = Path(__file__).resolve().parents[4] / "python" / "sglang"
CP = 8


def _load(
    path: str, names: tuple[str, ...], scope: dict, cls: str | None = None
) -> None:
    file = PKG / path
    tree = ast.parse(file.read_text())
    body = (
        tree.body
        if cls is None
        else next(
            node.body
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == cls
        )
    )
    nodes = [
        n
        for n in body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    assert {n.name for n in nodes} == set(names), (path, cls)
    future = ast.parse("from __future__ import annotations").body
    exec(
        compile(ast.Module(body=future + nodes, type_ignores=[]), str(file), "exec"),
        scope,
    )


def _equal_bits(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if not (a.is_floating_point() or a.is_complex()):
        return torch.equal(a, b)
    return torch.equal(
        *(
            t.clone(memory_format=torch.contiguous_format).reshape(-1).view(torch.uint8)
            for t in (a, b)
        )
    )


def _bf16(rows: int, cols: int, bias: int) -> torch.Tensor:
    return (
        (torch.arange(rows * cols, dtype=torch.int32) + bias)
        .reshape(rows, cols)
        .to(torch.int16)
        .view(torch.bfloat16)
    )


class _CpuTorch:
    cuda = NS(current_stream=lambda: None, is_current_stream_capturing=lambda: False)

    def __getattr__(self, name: str):
        return getattr(torch, name)


class TestDeepseekV41CPPrunePostprocess(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from enum import IntEnum, auto
        from functools import total_ordering
        from typing import Any, NamedTuple

        g = {
            "__builtins__": __builtins__,
            "Any": Any,
            "IntEnum": IntEnum,
            "List": List,
            "NamedTuple": NamedTuple,
            "Optional": Optional,
            "Tuple": Tuple,
            "SWA_WINDOW": 128,
            "_is_hip": False,
            "_use_interleave_rows": lambda _: False,
            "async_h2d": async_h2d,
            "auto": auto,
            "dataclass": dataclass,
            "is_allocation_symmetric": lambda: False,
            "is_cp_active": lambda _: True,
            "is_pin_memory_available": lambda *_a: False,
            "nullcontext": nullcontext,
            "torch": _CpuTorch(),
            "total_ordering": total_ordering,
            "use_symmetric_memory": lambda *_a, **_k: nullcontext(),
        }
        _load(
            "srt/model_executor/forward_mode.py",
            ("ForwardMode", "CaptureHiddenMode"),
            g,
        )
        g["BaseContextParallelMetadata"] = type(
            "BaseContextParallelMetadata",
            (),
            {"__annotations__": {"total_seq_lens": int}},
        )
        dataclass(g["BaseContextParallelMetadata"])
        _load("srt/layers/cp/interleave.py", ("InterleaveContextParallelMetadata",), g)
        _load(
            "srt/models/deepseek_v4.py",
            (
                "_get_dspark_prefill_tail",
                "_cp_gather_selected_interleave_rows",
                "_dspark_draft_uses_swa128_only",
                "postprocess_cp_output",
                "_postprocess_output",
            ),
            g,
            cls="DeepseekV4ForCausalLM",
        )
        _load("srt/layers/cp/utils.py", ("cp_gather_after_forward",), g)
        _load(
            "srt/layers/cp/interleave.py",
            ("_gather_interleaved_tensor",),
            g,
            cls="InterleaveCPStrategy",
        )
        _load("srt/layers/aux_hidden_states.py", ("pack_aux_hidden_states",), g)
        _load("srt/layers/logits_processor.py", ("extend_reads_input_logprobs",), g)
        _load(
            "srt/layers/logits_processor.py",
            (
                "_get_pruned_states",
                "_get_hidden_states_to_store",
                "_get_last_hidden_states_to_store",
            ),
            g,
            cls="LogitsProcessor",
        )
        _load(
            "srt/speculative/dspark_components/dspark_kv_inject.py",
            ("PrefillPlacement",),
            g,
        )
        _load(
            "srt/speculative/dspark_components/dspark_kv_inject.py",
            ("_ring_inject_loc",),
            g,
            cls="TargetHiddenKvInjector",
        )
        _load(
            "kernels/ops/speculative/dspark/dspark_attn_metadata.py",
            ("swa_ring_rows",),
            g,
        )
        g["LogitsMetadata"] = NS(
            from_forward_batch=lambda b: NS(
                **vars(b),
                extend_return_logprob=g["extend_reads_input_logprobs"](b),
            )
        )
        g["as_metadata"] = lambda m: (
            NS(**dict(vars(m), draft_extend_select_index=None))
            if hasattr(m, "extend_return_logprob")
            else NS(
                **dict(
                    vars(m),
                    extend_return_logprob=g["extend_reads_input_logprobs"](m),
                    draft_extend_select_index=None,
                )
            )
        )
        cls._g = g

    def _run_gather(self, streams, case, enabled: bool):
        g = self._g
        total = sum(case.lens)
        logical_rows = [len(range(r, total, CP)) for r in range(CP)]
        physical = (max(logical_rows) + CP - 1) // CP * CP
        shards = [
            [
                torch.cat(
                    (x[r::CP], x.new_zeros((physical - logical_rows[r], x.shape[1])))
                )
                for x in streams
            ]
            for r in range(CP)
        ]
        cp = g["InterleaveContextParallelMetadata"](
            total_seq_lens=total,
            per_rank_actual_token=[physical] * CP,
            per_rank_logical_token=logical_rows,
        )
        seen = [[] for _ in range(CP)]
        outputs = []
        g["envs"] = NS(
            SGLANG_OPT_DSV41_CP_PRUNE_POSTPROCESS=NS(get=lambda: enabled)
        )
        g["get_memory"] = lambda: NS(disable_radix_cache=case.disable_radix)
        g["get_exec"] = lambda: NS(
            features=NS(
                enable_encoder_swa_bounded_replay=case.encoder_replay,
                enable_return_aux_hidden_states=case.export_aux,
                aux_hidden_state_capture="dspark" if case.export_aux else None,
            )
        )
        g["uses_draft_swa_ring"] = lambda: bool(case.encoder_replay)
        for collecting in (True, False):
            for r in range(CP):
                parallel = NS(attn_cp_rank=r, attn_cp_size=CP, attn_cp_group=None)
                pos = 0

                def collective(dst, inp):
                    nonlocal pos
                    if collecting:
                        seen[r].append(inp.clone())
                        dst.zero_()
                    else:
                        self.assertTrue(_equal_bits(inp, seen[r][pos]))
                        dst.copy_(torch.cat([x[pos] for x in seen]))
                    pos += 1

                strategy = NS(cp_rank=r, cp_size=CP, _gather_interleaved_tensor=None)
                strategy._gather_interleaved_tensor = lambda x, b: g[
                    "_gather_interleaved_tensor"
                ](strategy, x, b)
                strategy.gather_hidden_states = (
                    lambda x, b, _s: strategy._gather_interleaved_tensor(x, b)
                )
                g.update(
                    get_parallel=lambda: parallel,
                    attn_cp_all_gather_into_tensor=collective,
                    get_cp_strategy=lambda: strategy,
                )

                class Boundary:
                    keep_last_hidden_states = case.export_aux

                    def __call__(self, ids, hs, head, meta, aux, **kw):
                        return NS(
                            hs=hs,
                            meta=meta,
                            aux=aux,
                            head=kw["hidden_states_before_norm"],
                            hidden_states_token_indices=None,
                            last_hidden_states=None,
                        )

                processor = NS(
                    lm_head=None,
                    logits_processor=Boundary(),
                    capture_aux_hidden_states=case.capture,
                    _cached_dspark_swa128_only=case.draft_swa128,
                    model=NS(
                        dspark_layers_to_capture=(1,) if case.capture else None,
                        late_layer_start=None,
                    ),
                )
                for name in (
                    "_get_dspark_prefill_tail",
                    "_cp_gather_selected_interleave_rows",
                    "_dspark_draft_uses_swa128_only",
                    "_postprocess_output",
                ):
                    setattr(processor, name, g[name].__get__(processor))

                b = NS(
                    input_ids=torch.arange(total),
                    attn_cp_metadata=cp,
                    forward_mode=g["ForwardMode"].EXTEND,
                    capture_hidden_mode=case.mode,
                    extend_seq_lens_cpu=case.lens,
                    extend_seq_lens=torch.tensor(case.lens, dtype=torch.int32),
                    extend_logprob_start_lens_cpu=(
                        [0] * len(case.lens) if case.prompt_logprob else case.lens
                    ),
                    return_logprob=case.prompt_logprob or case.output_logprob,
                    token_indices_to_pool=torch.tensor([0]) if case.pooling else None,
                    multi_item_delimiter_indices=(
                        [torch.tensor([0])] if case.delimiter else None
                    ),
                    encoder_swa_compress_rows=case.folded_keep_rows,
                    encoder_swa_row_floor=case.folded_row_floor,
                )
                x, head, aux = shards[r]
                out = g["postprocess_cp_output"](
                    processor, ((x, head), aux) if case.capture else (x, head), b
                )
                self.assertIs(b.attn_cp_metadata, cp)
                if not collecting:
                    self.assertEqual(pos, len(seen[r]))
                    outputs.append(out)
        return outputs, [
            sum(t.numel() * t.element_size() for t in rank) for rank in seen
        ]

    def test_cp_postprocess_consumer_contracts_bitwise(self):
        g = self._g
        mode = g["CaptureHiddenMode"]
        for lens in (
            [9984],
            [8448],
            [2816],
            [127],
            [128],
            [129],
            [73, 129, 1000],
            [1, 1, 1, 5],
        ):
            t = sum(lens)
            final = torch.tensor(list(accumulate(lens))) - 1
            streams = (_bf16(t, 32, 0), _bf16(t, 64, 123), _bf16(t, 96, 701))
            ids = torch.arange(t, dtype=torch.int64)
            state_slot = torch.repeat_interleave(
                torch.arange(len(lens)), torch.tensor(lens)
            )
            ends = torch.repeat_interleave(final, torch.tensor(lens))
            loc = g["_ring_inject_loc"](
                None,
                pool=NS(swa_req_ring_size=192, sliding_window=128),
                positions=ids,
                cache_loc_2d=None,
                commit_lens=None,
                state_slot=state_slot,
                final_pos=ends,
            )
            placement = g["PrefillPlacement"](ids, ids, state_slot, ends, loc)
            for label, extra in (
                ("dspark", {}),
                ("dspark_radix", dict(disable_radix=False)),
                ("dspark_encoder_replay", dict(disable_radix=False, encoder_replay=True)),
                ("dspark_dense_draft", dict(draft_swa128=False)),
                ("prompt_logprob", dict(prompt_logprob=True)),
                ("pooling", dict(pooling=True, capture=False, mode=mode.NULL)),
                ("delimiter", dict(delimiter=True, capture=False, mode=mode.NULL)),
                ("null_gen_no_logprob", dict(capture=False, mode=mode.NULL, output_logprob=False)),
                ("null_gen_out_logprob", dict(capture=False, mode=mode.NULL, output_logprob=True)),
                ("no_spec_full_hidden", dict(capture=False)),
                ("capture_only_aux", dict(export_aux=True)),
                ("capture_only_aux_radix", dict(export_aux=True, disable_radix=False)),
                (
                    "capture_only_aux_prompt_logprob",
                    dict(export_aux=True, prompt_logprob=True),
                ),
            ):
                with self.subTest(label=label, lens=lens):
                    case = NS(
                        **(
                            dict(
                                lens=lens,
                                capture=True,
                                export_aux=False,
                                disable_radix=True,
                                encoder_replay=False,
                                draft_swa128=True,
                                folded_keep_rows=None,
                                folded_row_floor=None,
                                mode=mode.FULL,
                                prompt_logprob=False,
                                output_logprob=True,
                                pooling=False,
                                delimiter=False,
                            )
                            | extra
                        )
                    )
                    before, full_bytes = self._run_gather(streams, case, False)
                    after, opt_bytes = self._run_gather(streams, case, True)
                    if label in ("dspark", "dspark_encoder_replay") and any(
                        n > 128 for n in lens
                    ):
                        self.assertLess(sum(opt_bytes), sum(full_bytes))
                    if label in ("null_gen_no_logprob", "null_gen_out_logprob") and t > len(lens):
                        self.assertLess(sum(opt_bytes), sum(full_bytes))
                    proc = NS(keep_last_hidden_states=case.export_aux)

                    def consume(o):
                        meta = g["as_metadata"](o.meta)
                        p, q, aux, sample, idx, _ = g["_get_pruned_states"](
                            proc, o.hs, o.head, o.aux, meta
                        )
                        saved = g["_get_hidden_states_to_store"](
                            proc, o.hs, o.head, o.aux, p, q, aux, sample, meta
                        )
                        available = g["_get_last_hidden_states_to_store"](
                            proc, o.hs, o.aux, meta
                        )
                        return p, q, sample, idx, saved, available

                    for rank, (a, b) in enumerate(zip(before, after, strict=True)):
                        if case.pooling or case.delimiter:
                            self.assertTrue(_equal_bits(a.hs, b.hs))
                            self.assertTrue(_equal_bits(a.hs, streams[0]))
                            continue
                        if label == "dspark_dense_draft":
                            # Dense / wider-window DSpark drafts must gather all N aux rows!
                            self.assertIsNone(b.hidden_states_token_indices)
                            self.assertEqual(b.aux.shape[0], t)
                            self.assertTrue(_equal_bits(a.aux, b.aux))
                        x = consume(a)
                        y = consume(b)
                        sample_rows_x = x[0] if x[2] is None else x[0][x[2]]
                        sample_rows_y = y[0] if y[2] is None else y[0][y[2]]
                        self.assertTrue(
                            _equal_bits(sample_rows_x, streams[0][final]),
                            (label, lens, rank),
                        )
                        self.assertTrue(
                            _equal_bits(sample_rows_y, streams[0][final]),
                            (label, lens, rank),
                        )
                        if case.prompt_logprob:
                            # Compare full hidden-state rows feeding input logprobs
                            self.assertEqual(y[0].shape[0], t)
                            self.assertTrue(_equal_bits(x[0], y[0]), (label, lens, rank))
                            self.assertTrue(_equal_bits(y[0], streams[0]), (label, lens, rank))
                        if case.mode != mode.NULL:
                            self.assertTrue(_equal_bits(x[1], y[1]), (label, lens, rank))
                        self.assertTrue(_equal_bits(x[3], y[3]), (label, lens, rank))
                        if case.export_aux:
                            self.assertEqual(y[4].shape[0], t)
                            self.assertTrue(_equal_bits(x[4], y[4]), (label, lens, rank))
                            self.assertTrue(_equal_bits(x[5], y[5]), (label, lens, rank))
                        elif case.capture:
                            chosen = (
                                placement
                                if b.hidden_states_token_indices is None
                                else placement.select(b.hidden_states_token_indices)
                            )
                            self.assertTrue(
                                _equal_bits(x[4][loc >= 0], y[4][chosen.swa_loc >= 0])
                            )
                            self.assertTrue(
                                _equal_bits(
                                    loc[loc >= 0], chosen.swa_loc[chosen.swa_loc >= 0]
                                )
                            )
                            self.assertTrue(
                                _equal_bits(
                                    ids[loc >= 0], chosen.positions[chosen.swa_loc >= 0]
                                )
                            )
                        elif case.mode != mode.NULL:
                            self.assertTrue(_equal_bits(x[4], y[4]), (label, lens, rank))

    def test_folded_encoder_replay_prefix_hit_skips_aux_pruning_for_drop_folded_rows(self):
        from sglang.srt.model_executor.encoder_swa_replay import (
            FoldedExtend,
            drop_folded_rows,
        )

        g = self._g
        mode = g["CaptureHiddenMode"]
        # Folded extend: 128 replayed prefix rows prepended to 200 original extend rows (328 total)
        replay_len = 128
        orig_len = 200
        folded_total = replay_len + orig_len
        keep_rows = torch.arange(replay_len, folded_total, dtype=torch.int64)
        scheduled_row = torch.cat(
            (
                torch.full((replay_len,), -1, dtype=torch.int64),
                torch.arange(orig_len, dtype=torch.int64),
            )
        )
        row_floor = torch.zeros(folded_total, dtype=torch.int64)
        folded = FoldedExtend(
            batch=NS(extend_lens=[folded_total]),
            keep_rows=keep_rows,
            scheduled_row=scheduled_row,
            row_floor=row_floor,
            replay_lens=[replay_len],
            num_rows=folded_total,
        )
        streams = (
            _bf16(folded_total, 32, 0),
            _bf16(folded_total, 64, 100),
            _bf16(folded_total, 96, 500),
        )
        case = NS(
            lens=[folded_total],
            capture=True,
            export_aux=False,
            disable_radix=False,
            encoder_replay=True,
            draft_swa128=True,
            folded_keep_rows=keep_rows,
            folded_row_floor=row_floor,
            mode=mode.FULL,
            prompt_logprob=False,
            output_logprob=False,
            pooling=False,
            delimiter=False,
        )
        before, _ = self._run_gather(streams, case, False)
        after, _ = self._run_gather(streams, case, True)
        for a, b in zip(before, after, strict=True):
            self.assertIsNone(b.hidden_states_token_indices)
            logits_a = NS(
                hidden_states=a.aux.clone(),
                hidden_states_token_indices=a.hidden_states_token_indices,
                last_hidden_states=None,
            )
            logits_b = NS(
                hidden_states=b.aux.clone(),
                hidden_states_token_indices=b.hidden_states_token_indices,
                last_hidden_states=None,
            )
            drop_folded_rows(logits_output=logits_a, folded=folded, tail_lens=None)
            drop_folded_rows(logits_output=logits_b, folded=folded, tail_lens=None)
            self.assertEqual(logits_b.hidden_states.shape[0], orig_len)
            self.assertTrue(_equal_bits(logits_a.hidden_states, logits_b.hidden_states))
            self.assertTrue(_equal_bits(logits_b.hidden_states, streams[2][keep_rows]))

    def test_dspark_draft_contract_check_rejects_dense_or_wider_window_drafts(self):
        from unittest import mock

        g = self._g
        fn = g["_dspark_draft_uses_swa128_only"]

        # Bundled DSV4.1 SWA-128 draft -> True
        bundled_cfg = NS(
            dspark_target_layer_ids=[1, 11],
            kv_source_layer_ids=[2, 8],
            compress_ratios=[0, 0, 2],
            sliding_window=128,
            window_size=128,
        )
        obj = NS(config=bundled_cfg)
        with (
            mock.patch(
                "sglang.srt.configs.model_config.uses_compressed_kv_attention",
                return_value=True,
            ),
        ):
            g["get_spec"] = lambda: NS(
                speculative_draft_model_path=None,
                speculative_draft_model_revision=None,
            )
            g["get_model"] = lambda: NS(
                model_path="/target",
                trust_remote_code=False,
                json_model_override_args="{}",
                model_config_parser=None,
            )
            self.assertTrue(fn(obj))

        # Explicit dense DSpark draft (uses_compressed_kv_attention=False) -> False
        obj_dense = NS(config=bundled_cfg)
        with (
            mock.patch(
                "sglang.srt.hf_transformers.get_config",
                return_value=NS(sliding_window=128),
            ),
            mock.patch(
                "sglang.srt.configs.model_config.uses_compressed_kv_attention",
                return_value=False,
            ),
        ):
            g["get_spec"] = lambda: NS(
                speculative_draft_model_path="/dense_draft",
                speculative_draft_model_revision=None,
            )
            self.assertFalse(fn(obj_dense))

        # Compressed-KV draft with sliding_window != 128 (e.g. 512) -> False
        obj_wide = NS(config=bundled_cfg)
        with (
            mock.patch(
                "sglang.srt.hf_transformers.get_config",
                return_value=NS(sliding_window=512, window_size=512),
            ),
            mock.patch(
                "sglang.srt.configs.model_config.uses_compressed_kv_attention",
                return_value=True,
            ),
        ):
            self.assertFalse(fn(obj_wide))

        # Same model_path with an explicit different speculative_draft_model_revision
        # must load that draft revision via get_config rather than reusing target self.config!
        obj_diff_rev = NS(config=bundled_cfg)
        g["get_model"] = lambda: NS(
            model_path="/target",
            revision="target-rev",
            trust_remote_code=False,
            json_model_override_args="{}",
            model_config_parser=None,
        )
        g["get_spec"] = lambda: NS(
            speculative_draft_model_path=None,
            speculative_draft_model_revision="wide-draft-rev",
        )
        with (
            mock.patch(
                "sglang.srt.hf_transformers.get_config",
                return_value=NS(sliding_window=512, window_size=512),
            ) as get_cfg_mock,
            mock.patch(
                "sglang.srt.configs.model_config.uses_compressed_kv_attention",
                return_value=True,
            ),
        ):
            self.assertFalse(fn(obj_diff_rev))
            self.assertEqual(get_cfg_mock.call_args.args[0], "/target")
            self.assertEqual(
                get_cfg_mock.call_args.kwargs.get("revision"), "wide-draft-rev"
            )


if __name__ == "__main__":
    unittest.main()
