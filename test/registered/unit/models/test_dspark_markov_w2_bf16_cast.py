"""CPU regression tests for the DSpark Markov w2 BF16 fallback activation cast
and the route-local DeepGEMM opt-out.

With FP16 embeddings and a BF16 w2, the fallback path (the SAIL helper returns
None, e.g. on non-SAIL devices or with JIT disabled) must convert the
activation to BF16 once and share it between the helper and the F.linear
fallback, in both project_bias and the TP-sharded step_bias.
"""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.srt.layers.quantization.unquant as unquant
import sglang.srt.models.deepseek_v4_dspark as dspark_v4_module
from sglang.srt.models.deepseek_v4_dspark import (
    DSparkV4MarkovHead,
    MarkovW2ShardGeometry,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

VOCAB, RANK = 256, 32


def _make_head():
    torch.manual_seed(7)

    class MarkovHeadFixture(DSparkV4MarkovHead):
        def __init__(self):
            torch.nn.Module.__init__(self)

    head = MarkovHeadFixture()
    head.vocab_size = VOCAB
    head.markov_rank = RANK
    head._is_dsv41 = False
    head._opt_markov_w2_bf16 = True
    head._opt_markov_w2_tp_shard = True
    head._opt_markov_w2_deepgemm = True
    head._tp_shard = None
    head._shard_group = None
    head.vocab_shard = None
    head.markov_w1 = torch.nn.Embedding(VOCAB, RANK, dtype=torch.float16)
    head.markov_w2 = torch.nn.Linear(RANK, VOCAB, bias=False, dtype=torch.bfloat16)
    return head


@contextmanager
def _fp16_to_bf16_cast_counter():
    casts = []
    orig_to = torch.Tensor.to

    def spy(self, *args, **kwargs):
        dtype = kwargs.get("dtype")
        if dtype is None:
            dtype = next((a for a in args if isinstance(a, torch.dtype)), None)
        if self.dtype == torch.float16 and dtype == torch.bfloat16:
            casts.append(tuple(self.shape))
        return orig_to(self, *args, **kwargs)

    with patch.object(torch.Tensor, "to", spy):
        yield casts


class TestMarkovW2Bf16FallbackCast(CustomTestCase):
    def test_project_bias_fallback_casts_activation_once(self):
        head = _make_head()
        latent = torch.randn(3, RANK, dtype=torch.float16)
        weight = head.markov_w2.weight
        expected = F.linear(latent.to(torch.bfloat16), weight).float()
        with (
            patch.object(unquant, "_is_ppu", False),
            _fp16_to_bf16_cast_counter() as casts,
        ):
            out = head.project_bias(latent)
        self.assertEqual(casts, [(3, RANK)])
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, expected))

    def test_tp_sharded_step_bias_fallback_casts_activation_once(self):
        head = _make_head()
        head._tp_shard = MarkovW2ShardGeometry(
            tp_size=2,
            org_vocab_start=32,
            org_vocab_end=160,
            num_embeddings_per_partition=128,
            num_embeddings_padded=256,
        )
        prev = torch.randint(0, VOCAB, (4,))
        latent = head.get_prev_embeddings(prev)
        self.assertEqual(latent.dtype, torch.float16)
        weight_local = head.markov_w2.weight[32:160]
        expected = F.linear(latent.to(torch.bfloat16), weight_local)
        with (
            patch.object(unquant, "_is_ppu", False),
            _fp16_to_bf16_cast_counter() as casts,
        ):
            bias, state = head.step_bias(prev, hidden_states=None, state=None)
        self.assertEqual(casts, [(4, RANK)])
        self.assertIsNone(state)
        self.assertEqual(bias.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(bias, expected))


class TestMarkovW2DeepgemmOptOut(CustomTestCase):
    """The cached SGLANG_SAIL_OPT_DSPARK_MARKOV_W2_DEEPGEMM flag gates both
    w2 projections; SM80 stays below the helper's SM89 floor."""

    @staticmethod
    def _configure_shard(head):
        head._tp_shard = MarkovW2ShardGeometry(
            tp_size=2,
            org_vocab_start=32,
            org_vocab_end=160,
            num_embeddings_per_partition=128,
            num_embeddings_padded=256,
        )

    def _assert_linear_outputs(self, head, latent, prev):
        out = head.project_bias(latent)
        bias, state = head.step_bias(prev, hidden_states=None, state=None)
        self.assertIsNone(state)
        expected_out = F.linear(
            latent.to(torch.bfloat16), head.markov_w2.weight
        ).float()
        expected_bias = F.linear(
            head.get_prev_embeddings(prev).to(torch.bfloat16),
            head.markov_w2.weight[32:160],
        )
        self.assertTrue(torch.equal(out, expected_out))
        self.assertTrue(torch.equal(bias, expected_bias))

    def test_env_descriptor_exists_and_overrides(self):
        env = unquant.envs.SGLANG_SAIL_OPT_DSPARK_MARKOV_W2_DEEPGEMM
        with env.override(False):
            self.assertFalse(env.get())
        with env.override(True):
            self.assertTrue(env.get())

    def test_opt_out_flag_bypasses_helper_on_both_paths(self):
        head = _make_head()
        self._configure_shard(head)
        head._opt_markov_w2_deepgemm = False
        latent = torch.randn(3, RANK, dtype=torch.float16)
        prev = torch.randint(0, VOCAB, (4,))
        with (
            patch.object(unquant, "_is_ppu", True),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(
                dspark_v4_module,
                "sail_deepgemm_bf16_linear",
                side_effect=AssertionError("must not route"),
            ) as helper,
        ):
            self._assert_linear_outputs(head, latent, prev)
        helper.assert_not_called()

    def test_sm80_bypasses_kernel_and_keeps_linear_outputs(self):
        head = _make_head()
        self._configure_shard(head)
        latent = torch.randn(3, RANK, dtype=torch.float16)
        prev = torch.randint(0, VOCAB, (4,))
        with (
            patch.object(unquant, "_is_ppu", True),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 80),
            patch.object(
                unquant,
                "_ppu_bf16_dense_linear",
                side_effect=AssertionError("must not route"),
            ) as kernel,
        ):
            self._assert_linear_outputs(head, latent, prev)
        kernel.assert_not_called()

    def test_flag_on_routes_both_paths_through_helper(self):
        head = _make_head()
        self._configure_shard(head)
        latent = torch.randn(3, RANK, dtype=torch.float16)
        prev = torch.randint(0, VOCAB, (4,))
        sentinel = torch.arange(3 * VOCAB, dtype=torch.bfloat16).reshape(3, VOCAB)
        with patch.object(
            dspark_v4_module, "sail_deepgemm_bf16_linear", return_value=sentinel
        ) as helper:
            out = head.project_bias(latent)
            bias, state = head.step_bias(prev, hidden_states=None, state=None)
        self.assertEqual(helper.call_count, 2)
        self.assertIs(state, None)
        self.assertTrue(torch.equal(out, sentinel.float()))
        self.assertIs(bias, sentinel)


if __name__ == "__main__":
    unittest.main()
