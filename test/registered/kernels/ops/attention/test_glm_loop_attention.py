"""GLM LoopLM's two sparse banks and MLA MRoPE against dense references."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
    max_workspace_entries,
    sparse_mla_decode,
)
from sglang.srt.layers.attention.dsa.dsa_loop import (
    CurrentBankWindow,
    SparseDecodeWorkspace,
    forward_dual_bank,
    forward_split_decode,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


class TestGlmLoopAttention(CustomTestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cuda")
        backend_cls = DeepseekSparseAttnBackend
        from sglang.srt.utils import is_sail

        self.sail = is_sail()
        if self.sail:
            from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
                SailDeepseekSparseAttnBackend,
            )

            backend_cls = SailDeepseekSparseAttnBackend
        self.backend = backend_cls.__new__(backend_cls)
        self.backend.device = self.device
        self.backend.device_capability = torch.cuda.get_device_capability()
        self.backend.device_sm_major = self.backend.device_capability[0]
        self.backend._loop_window_offsets = {}
        self.backend.physical_page_size = 64
        self.backend.kv_cache_dim = 576
        self.kv = [
            torch.randn(4608, 1, 576, device=self.device, dtype=torch.bfloat16)
            for _ in range(2)
        ]
        self._use_full_layout()
        self.layer = SimpleNamespace(
            layer_id=1,
            loop_prefix_layer_id=0,
            loop_window=128,
            loop_current_bank=None,
        )
        self.table = torch.arange(1, 4601, device=self.device).reshape(2, 2300)
        self.backend.req_to_token_pool = SimpleNamespace(req_to_token=self.table)

    def _inputs(self, mode, num_heads=8):
        if mode.is_decode():
            positions, owners = [0, 130, 2100], [0, 1, 0]
            requests, lengths = owners, None
        elif mode.is_target_verify():
            positions, owners = [128, 129, 130, 2100, 2101, 2102], [0] * 3 + [1] * 3
            requests, lengths = [0, 1], None
        else:
            positions, owners = [128, 129, 130, 2100, 2101], [0] * 3 + [1] * 2
            requests, lengths = [0, 1], [3, 2]
        count = len(positions)
        batch = SimpleNamespace(
            forward_mode=mode,
            positions=torch.tensor(positions, device=self.device),
            req_pool_indices=torch.tensor(requests, device=self.device),
            out_cache_loc=torch.ones(count, device=self.device, dtype=torch.int64),
            spec_info=SimpleNamespace(draft_token_num=3),
            extend_seq_lens_cpu=lengths,
            extend_seq_lens=(
                torch.tensor(lengths, device=self.device) if lengths else None
            ),
            attn_cp_metadata=None,
        )
        query = torch.randn(
            count + 1, num_heads, 576, device=self.device, dtype=torch.bfloat16
        )
        prefix = torch.full(
            (count + 1, 2048), -1, device=self.device, dtype=torch.int32
        )
        for i, (position, owner) in enumerate(zip(positions, owners)):
            selected = torch.randperm(position + 1, device=self.device)[:2048]
            prefix[i, : selected.numel()] = self.table[owner, selected].int()
        prefix[-1].fill_(0)
        return batch, query, prefix, positions, owners

    def _run(self, batch, query, prefix, num_heads=None):
        # A head-padded query carries more heads than the layer's real ones.
        self.layer.tp_q_head_num = num_heads or query.shape[1]
        # Each row starts with its valid prefix slots.
        self.backend.forward_metadata = SimpleNamespace(
            dsa_cache_seqlens_int32=(prefix >= 0).sum(-1, dtype=torch.int32)
        )
        return forward_dual_bank(
            self.backend,
            layer=self.layer,
            forward_batch=batch,
            q_all=query,
            prefix_slots=prefix,
            sm_scale=256**-0.5,
            v_head_dim=512,
        )

    def _reference(self, query, prefix, positions, owners):
        expected = torch.zeros_like(query[..., :512])
        for i, (position, owner) in enumerate(zip(positions, owners)):
            selected = prefix[i][prefix[i] >= 0].long()
            window = self.table[owner, max(0, position - 127) : position + 1]
            keys = torch.cat((self.kv[0][selected, 0], self.kv[1][window, 0])).float()
            logits = query[i].float() @ keys.T * 256**-0.5
            expected[i] = logits.softmax(-1) @ keys[:, :512]
        return expected

    def _use_full_layout(self):
        """Every slot at full length, addressed by the batch's own ids; every
        later-cycle slot reads the one current-bank cache."""
        self.backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda index: SimpleNamespace(key=lambda: self.kv[min(index, 1)]),
                plays=lambda layer_id, role: False,
            )
        )

    def _use_window_pool(self, positions, owners):
        """Store the current bank as the hybrid SWA pool does: each in-window key
        at a permuted window sub-pool id, every other row of that sub-pool
        holding unrelated values, and full ids mapped through the table."""
        window_ids = sorted(
            {
                int(token)
                for position, owner in zip(positions, owners)
                for token in self.table[
                    owner, max(0, position - 127) : position + 1
                ].tolist()
            }
        )
        full_ids = torch.tensor(window_ids, device=self.device)
        current = self.kv[1]
        window_kv = torch.randn(current.shape, device=self.device).to(current.dtype)
        swa_ids = (
            torch.randperm(current.shape[0] - 1, device=self.device)[: len(window_ids)]
            + 1
        )
        window_kv.view(torch.uint8)[swa_ids] = current.view(torch.uint8)[full_ids]
        # As the allocator's table: full ids out of every window read padding slot
        # 0, and the trailing -1 keeps an out-of-range -1 slot at -1.
        table = torch.zeros(current.shape[0] + 1, dtype=torch.int64, device=self.device)
        table[-1] = -1
        table[full_ids] = swa_ids
        banks = [self.kv[0], window_kv]
        self.backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda index: SimpleNamespace(key=lambda: banks[index]),
                plays=lambda layer_id, role: (
                    layer_id == self.layer.layer_id
                    and role == IdSpaceKind.SLIDING_WINDOW
                ),
            ),
            translate_loc_from_full_to_swa=lambda ids: table[ids],
        )

    def _run_route(self, route, batch, query, prefix):
        if route == "flashmla_sparse":
            return self._run(batch, query, prefix)
        self.layer.tp_q_head_num = query.shape[1]
        self.layer.v_head_dim = 512
        return forward_split_decode(
            self.backend,
            layer=self.layer,
            forward_batch=batch,
            q=query[..., :512].contiguous(),
            q_rope=query[..., 512:].contiguous(),
            prefix_slots=prefix,
            sm_scale=256**-0.5,
        )

    def _stable_bank_logits(self, query):
        # SAIL sparse prefill can vary the last bits of an LSE reduction
        # across identical launches. Keep the bitwise layout checks exact
        # with uniform scores within each bank. Values remain random, and
        # the two banks have different logits for each row and head.
        query[..., 1:-1].zero_()
        for bank, sign in zip(self.kv, (1, -1)):
            bank[..., 0] = sign
            bank[..., -1] = -sign

    def test_window_pool_reads_the_same_keys(self):
        """In the hybrid SWA layout a later cycle's own KV lives at window
        sub-pool ids. Its current bank must read those rows: the same keys in
        the same order as the full-length layout, so the output is bitwise
        equal on every route. An untranslated id reads unrelated values."""
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.backend.loop_split_decode_workspace = SparseDecodeWorkspace()
        all_modes = (ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY)
        decode_modes = (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        cases = [("flashmla_sparse", mode) for mode in all_modes]
        cases += [("split_decode", mode) for mode in decode_modes]
        for route, mode in cases:
            with self.subTest(route=route, mode=mode):
                self._use_full_layout()
                batch, query, prefix, positions, owners = self._inputs(mode, 64)
                if self.sail and route == "flashmla_sparse":
                    self._stable_bank_logits(query)
                full = self._run_route(route, batch, query, prefix).clone()
                self._use_window_pool(positions, owners)
                windowed = self._run_route(route, batch, query, prefix)
                torch.testing.assert_close(windowed, full, atol=0, rtol=0)

    def test_split_workspace_and_graph_replay(self):
        """Replay must update both banks without moving the reserved workspace."""
        banks = self.kv
        for heads in (32, 64):
            cases = [(rows, 2048, 128) for rows in (1, 2, 3, 4, 8, 12, 16)]
            if heads == 64:
                cases.extend([(5, 2048, 896), (3, 1536, 128)])
            for rows, prefix, window in cases:
                with self.subTest(heads=heads, rows=rows, prefix=prefix, window=window):
                    query = (
                        torch.randn(rows, heads, 576, device=self.device) * 1.5
                    ).to(torch.bfloat16)
                    indices = [
                        torch.randint(
                            1,
                            banks[0].shape[0],
                            (rows, width),
                            dtype=torch.int32,
                            device=self.device,
                        )
                        for width in (prefix, window)
                    ]
                    indices[0][:, 1500:] = -1
                    valid = torch.ones(rows, dtype=torch.bool, device=self.device)
                    workspace = SparseDecodeWorkspace()
                    workspace.reserve(
                        entries=max_workspace_entries(rows=rows, num_heads=heads),
                        d_v=512,
                        device=self.device,
                    )
                    pointers = workspace.lse.data_ptr(), workspace.acc.data_ptr()

                    def run():
                        return sparse_mla_decode(
                            q=query[..., :512],
                            q_rope=query[..., 512:],
                            num_heads=heads,
                            kv_a=banks[0],
                            idx_a=indices[0],
                            kv_b=banks[1],
                            idx_b=indices[1],
                            sm_scale=256**-0.5,
                            d_v=512,
                            lse_ws=workspace.lse,
                            acc_ws=workspace.acc,
                            valid_rows=valid,
                        )

                    def check(actual):
                        keys = torch.cat(
                            [
                                kv[idx.clamp(min=0).long(), 0].double()
                                for kv, idx in zip(banks, indices)
                            ],
                            dim=1,
                        )
                        scores = query.double() @ keys.transpose(1, 2) * 256**-0.5
                        mask = torch.cat(indices, dim=1) < 0
                        scores.masked_fill_(mask[:, None, :], float("-inf"))
                        expected = scores.softmax(-1) @ keys[..., :512]
                        expected[~valid] = 0
                        torch.testing.assert_close(
                            actual.double(), expected, rtol=0.02, atol=0.002
                        )
                        self.assertLess(
                            (actual.double() - expected).abs().mean().item(), 0.0004
                        )

                    check(run())
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = run()
                    self.assertEqual(
                        pointers, (workspace.lse.data_ptr(), workspace.acc.data_ptr())
                    )
                    query.mul_(0.5)
                    indices[0][:, 700:] = -1
                    valid[-1] = False
                    graph.replay()
                    check(output)

    def test_padded_query_and_window_pool_against_dense_reference(self):
        """Also check both layouts together with unrestricted random logits."""
        for heads in (8, 16, 32, 64):
            for mode in (
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.EXTEND,
            ):
                with self.subTest(heads=heads, mode=mode):
                    batch, query, prefix, positions, owners = self._inputs(mode, heads)
                    expected = self._reference(query, prefix, positions, owners)
                    padded = query.new_zeros(query.shape[0], 64, 576)
                    padded[:, :heads] = query
                    self._use_window_pool(positions, owners)
                    actual = self._run(batch, padded, prefix, num_heads=heads)
                    torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.02)

    def test_uniform_logits_weight_the_banks_by_key_count(self):
        """One unit-valued prefix key and four zero-valued window keys."""
        batch, query, prefix, _, _ = self._inputs(ForwardMode.DECODE, 64)
        batch.positions[0] = 3
        query.zero_()
        self.kv[0].fill_(1)
        self.kv[1].zero_()
        # A zero query assigns equal mass to each key. Rescaling a natural
        # LSE as if it were base 2 would produce 0.277 instead of 0.2.
        actual = self._run(batch, query, prefix)
        torch.testing.assert_close(
            actual[0], torch.full_like(actual[0], 0.2), atol=0, rtol=0
        )

    def test_pooled_prefix_is_mask_padded_without_truncating_the_last_key(self):
        """A pooled Top-K retains one extra key before alignment to 128."""
        self.backend._q8kv8_topk_pad_buf = None
        batch, query, prefix, positions, owners = self._inputs(ForwardMode.EXTEND, 64)
        # Make the extra slot dominate the softmax so truncation is visible.
        extra = prefix.new_full((prefix.shape[0], 1), -1)
        extra[-2] = self.kv[0].shape[0] - 1
        self.kv[0][-1, 0] = query[-2, 0]
        prefix = torch.cat((prefix, extra), dim=1)
        actual = self._run(batch, query, prefix)
        expected = self._reference(query, prefix, positions, owners)
        torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.02)
        self.layer.loop_window = 127
        with self.assertRaisesRegex(ValueError, "loop_swa_window"):
            self._run(batch, query, prefix)

    def test_two_banks_equal_one_softmax(self):
        # GLM's local head counts at attention TP8/TP4/TP2/TP1.
        for num_heads in (8, 16, 32, 64):
            for mode in (
                ForwardMode.DECODE,
                ForwardMode.EXTEND,
                ForwardMode.TARGET_VERIFY,
            ):
                with self.subTest(mode=mode, num_heads=num_heads):
                    batch, query, prefix, positions, owners = self._inputs(
                        mode, num_heads
                    )
                    actual = self._run(batch, query, prefix)
                    expected = self._reference(query, prefix, positions, owners)
                    torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.02)
                    self.assertEqual(actual[-1].count_nonzero().item(), 0)

    def test_split_decode_equals_one_softmax(self):
        """The split-K decode spreads one row's keys over splits of both banks;
        its reduce must form one softmax over all of them, skip -1 slots, and
        zero the padding row, for a head-padded query as for a plain one, for a
        query split into its latent and RoPE parts, and for an fp8 cache."""
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.backend.loop_split_decode_workspace = SparseDecodeWorkspace()
        bf16_kv = self.kv
        kv_types = [torch.bfloat16]
        if self.backend.device_capability >= (8, 9):
            kv_types.append(torch.float8_e4m3fn)
        cases = [
            (kv_dtype, split_query, num_heads, padded_heads, mode)
            for kv_dtype in kv_types
            for split_query in (False, True)
            for num_heads, padded_heads in (
                (8, 64),
                (8, 8),
                (16, 16),
                (32, 32),
                (64, 64),
            )
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        ]
        for kv_dtype, split_query, num_heads, padded_heads, mode in cases:
            self.kv = [kv.to(kv_dtype) for kv in bf16_kv]
            with self.subTest(
                kv_dtype=kv_dtype,
                split_query=split_query,
                mode=mode,
                num_heads=num_heads,
                padded=padded_heads,
            ):
                batch, query, prefix, positions, owners = self._inputs(
                    mode, padded_heads
                )
                query[:, num_heads:] = 0
                q, q_rope = (
                    (query[..., :512].contiguous(), query[..., 512:].contiguous())
                    if split_query
                    else (query, None)
                )
                self.layer.tp_q_head_num = num_heads
                self.layer.v_head_dim = 512
                self.layer.loop_current_bank = None
                for later_cycle in (True, False):
                    self.layer.loop_prefix_layer_id = 0 if later_cycle else None
                    actual = forward_split_decode(
                        self.backend,
                        layer=self.layer,
                        forward_batch=batch,
                        q=q,
                        q_rope=q_rope,
                        prefix_slots=prefix,
                        sm_scale=256**-0.5,
                    )
                    real = query[:, :num_heads]
                    if later_cycle:
                        expected = self._reference(real, prefix, positions, owners)
                        self.assertEqual(actual[-1].count_nonzero().item(), 0)
                    else:
                        expected = self._single_bank_reference(real, prefix)
                    torch.testing.assert_close(
                        actual[:-1], expected[:-1], atol=0.008, rtol=0.02
                    )
        self.kv = bf16_kv
        self.layer.loop_prefix_layer_id = 0

    def _single_bank_reference(self, query, prefix):
        expected = torch.zeros_like(query[..., :512])
        for i in range(query.shape[0]):
            keys = self.kv[1][prefix[i][prefix[i] >= 0].long(), 0].float()
            logits = query[i].float() @ keys.T * 256**-0.5
            expected[i] = logits.softmax(-1) @ keys[:, :512]
        return expected

    def test_decode_graph_replay_reads_new_queries_and_positions(self):
        batch, query, prefix, positions, owners = self._inputs(ForwardMode.DECODE)
        self._run(batch, query, prefix)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self._run(batch, query, prefix)
        query.copy_(torch.randn_like(query))
        positions[1] -= 1
        batch.positions[1] -= 1
        prefix[1, prefix[1] == self.table[owners[1], positions[1] + 1]] = -1
        graph.replay()
        expected = self._reference(query, prefix, positions, owners)
        torch.testing.assert_close(output, expected, atol=0.008, rtol=0.02)

    def test_later_cycles_share_one_window_per_forward(self):
        """Every later cycle of a forward attends the window its first slot
        built, and that slot rebuilds it in the next forward with no reset in
        between, as a breakable prefill graph replays attention without the
        forward around it; a window kept from the previous forward would read
        that forward's positions and requests."""
        builder = self.layer
        reader = SimpleNamespace(**{**vars(builder), "layer_id": builder.layer_id + 1})
        bank = CurrentBankWindow(builder_layer_id=builder.layer_id)
        builder.loop_current_bank = reader.loop_current_bank = bank
        batch, query, prefix, positions, owners = self._inputs(ForwardMode.DECODE)
        self._run(batch, query, prefix)
        built = bank.slots
        self.layer = reader
        self._run(batch, query, prefix)
        self.assertIs(bank.slots, built)

        # The next forward reads other positions; nothing resets the window.
        self.layer = builder
        positions[1] -= 1
        batch.positions[1] -= 1
        prefix[1, prefix[1] == self.table[owners[1], positions[1] + 1]] = -1
        self._run(batch, query, prefix)
        self.layer = reader
        output = self._run(batch, query, prefix)
        expected = self._reference(query, prefix, positions, owners)
        torch.testing.assert_close(output, expected, atol=0.008, rtol=0.02)

        # A decode graph records the builder's build and replays it.
        self.layer = builder
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self._run(batch, query, prefix)
        positions[1] -= 1
        batch.positions[1] -= 1
        prefix[1, prefix[1] == self.table[owners[1], positions[1] + 1]] = -1
        graph.replay()
        expected = self._reference(query, prefix, positions, owners)
        torch.testing.assert_close(output, expected, atol=0.008, rtol=0.02)

    def test_mrope_accepts_strided_mla_heads(self):
        rope = MRotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=256,
            base=1000000,
            is_neox_style=False,
            dtype=torch.bfloat16,
            mrope_section=[8, 12, 12],
            mrope_interleaved=True,
            mrope_interleaved_glm=True,
        ).to(self.device)
        positions = torch.tensor(
            [[3, 4, 5], [6, 7, 8], [9, 10, 11]], device=self.device
        )
        query = torch.randn(3, 8, 256, device=self.device, dtype=torch.bfloat16)[
            ..., -64:
        ]
        key = torch.randn(3, 1, 256, device=self.device, dtype=torch.bfloat16)[
            ..., -64:
        ]
        axes = torch.tensor(
            [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2], device=self.device
        )
        lanes = torch.arange(32, device=self.device)
        cache = rope.cos_sin_cache[positions]
        cos, sin = cache[..., :32][axes, :, lanes].T, cache[..., 32:][axes, :, lanes].T

        def rotate(tensor):
            pairs = tensor.float().reshape(3, -1, 32, 2)
            even, odd = pairs[..., 0], pairs[..., 1]
            return (
                torch.stack(
                    (
                        even * cos[:, None] - odd * sin[:, None],
                        odd * cos[:, None] + even * sin[:, None],
                    ),
                    dim=-1,
                )
                .reshape(tensor.shape)
                .to(tensor.dtype)
            )

        expected = rotate(query), rotate(key)
        native = rope.forward_native(positions, query, key)
        for result, reference in zip(native, expected):
            torch.testing.assert_close(result, reference, atol=0.016, rtol=0.01)
        actual = rope.forward_cuda(positions, query, key)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, atol=0.016, rtol=0.01)

    def test_padded_query_reads_like_the_split_query(self):
        """A query assembled in the head-padded buffer must give the dual bank
        the bits the split q_nope/q_pe route gives it; reading the padding heads
        of either bank's output or LSE would shift every later-cycle slot."""
        for num_heads in (8, 16, 32, 64):
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                with self.subTest(mode=mode, num_heads=num_heads):
                    batch, query, prefix, _, _ = self._inputs(mode, num_heads)
                    if self.sail:
                        self._stable_bank_logits(query)
                    padded = torch.zeros(
                        query.shape[0], 64, 576, device=self.device, dtype=query.dtype
                    )
                    padded[:, :num_heads] = query
                    split = self._run(batch, query, prefix)
                    assembled = self._run(batch, padded, prefix, num_heads=num_heads)
                    self.assertEqual(assembled.shape, split.shape)
                    self.assertTrue(torch.equal(assembled, split))

    def test_partial_mrope_copies_both_unrotated_tails(self):
        """Fresh strided output buffers must preserve the unrotated head lanes."""
        rope = MRotaryEmbedding(
            head_size=96,
            rotary_dim=64,
            max_position_embeddings=256,
            base=1000000,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=[8, 12, 12],
        ).to(self.device)
        positions = torch.arange(17, device=self.device).repeat(3, 1)
        q, k = [
            torch.randn(17, h, 128, device=self.device, dtype=torch.bfloat16)[..., :96]
            for h in (8, 1)
        ]
        out = torch.full_like(q, float("nan"))
        key = rope.forward_into(positions, q, k, query_out=out)
        for result in ((out, key), rope.forward_triton(positions, q, k)):
            for got, source in zip(result, (q, k)):
                self.assertTrue(torch.equal(got[..., 64:], source[..., 64:]))

    def test_padded_mrope_preserves_native_numerics(self):
        """Trainer-compatible RoPE must not narrow the FP32 cache on CUDA."""
        from sglang.srt.runtime_context import get_context, publish

        with get_context().override_server_args(rl_on_policy_target="fsdp") as args:
            publish(args, role="scheduler")
            with self.device:
                rope = MRotaryEmbedding(
                    head_size=64,
                    rotary_dim=64,
                    max_position_embeddings=4096,
                    base=1000000,
                    is_neox_style=True,
                    dtype=torch.bfloat16,
                    mrope_section=[8, 12, 12],
                )
            self.assertTrue(rope._force_native)
            positions = torch.randint(0, 4096, (3, 13), device=self.device)
            q = torch.randn(13, 8, 64, device=self.device, dtype=torch.bfloat16)
            k = torch.randn_like(q[:, :1])
            q_ref, k_ref = rope(positions, q.clone(), k.clone())
            q_out = torch.empty_like(q)
            k_out = rope.forward_into(positions, q, k, q_out)
            self.assertEqual(rope.cos_sin_cache.dtype, torch.float32)
            torch.testing.assert_close(q_out, q_ref, atol=0, rtol=0)
            torch.testing.assert_close(k_out, k_ref, atol=0, rtol=0)

    def test_mrope_into_matches_the_in_place_rotation(self):
        """MLA's strided q_pe and k_pe are rotated without contiguous copies, by
        the model's call and by forward_into straight into the padded query;
        both must be the bits of the in-place kernel on contiguous copies, and
        neither may write the caller's slices or the padded query's other lanes."""
        from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused

        rows = 37
        positions = torch.randint(0, 4096, (3, rows), device=self.device)
        for neox in (False, True):
            with self.subTest(is_neox_style=neox):
                rope = MRotaryEmbedding(
                    head_size=64,
                    rotary_dim=64,
                    max_position_embeddings=4096,
                    base=1000000,
                    is_neox_style=neox,
                    dtype=torch.bfloat16,
                    mrope_section=[8, 12, 12],
                    mrope_interleaved=not neox,
                    mrope_interleaved_glm=not neox,
                ).to(self.device)
                q = torch.randn(rows, 8, 256, device=self.device).bfloat16()
                latent = torch.randn(rows, 2624, device=self.device).bfloat16()
                q_pe, k_pe = q[..., 192:], latent[:, 2560:].unsqueeze(1)
                q_before, latent_before = q.clone(), latent.clone()

                # The serving call first casts the cos/sin cache to q's dtype.
                rope._match_cos_sin_cache_dtype(q)
                q_ref = q_pe.contiguous().view(rows, -1)
                k_ref = k_pe.contiguous().view(rows, -1)
                triton_mrope_fused(
                    q_ref,
                    k_ref,
                    rope.cos_sin_cache,
                    positions,
                    rope.mrope_section,
                    64,
                    rope.rotary_dim,
                    rope.mrope_interleaved,
                    rope.mrope_interleaved_glm,
                    neox,
                    rope._legacy_axis_map,
                )
                reference = q_ref.view(q_pe.shape), k_ref.view(k_pe.shape)
                native = rope.forward_native(positions, q_pe.clone(), k_pe.clone())
                for result, expected in zip(native, reference):
                    torch.testing.assert_close(result, expected, atol=0.016, rtol=0.01)

                # The model's call, whatever the op dispatches to.
                called = rope(positions, q_pe, k_pe)
                for result, expected in zip(called, reference):
                    self.assertTrue(result.is_contiguous())
                    self.assertTrue(torch.equal(result, expected))
                self.assertTrue(torch.equal(q, q_before))
                self.assertTrue(torch.equal(latent, latent_before))

                padded = torch.zeros(rows, 64, 576, device=self.device).bfloat16()
                key = rope.forward_into(
                    positions, q_pe, k_pe, query_out=padded[:, :8, 512:]
                )
                self.assertTrue(torch.equal(padded[:, :8, 512:], reference[0]))
                self.assertTrue(torch.equal(key, reference[1]))
                self.assertEqual(padded[:, :8, :512].count_nonzero().item(), 0)
                self.assertEqual(padded[:, 8:].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
