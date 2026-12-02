# SPDX-License-Identifier: Apache-2.0
"""Real GDN backend/operator integration fixture; no model weights are needed.

The input/reference utilities are shared with the PR 1 device suite. This
fixture executes the production SAIL methods and kernels, including metadata
capture/replay hooks. All extra cases are labeled derived, outside OPF coverage.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, os.environ["GDN_FUSED_PLA_TEST_ROOT"])
from gdn_fused_validation import compare_pairs, derived_case

from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear import gdn_backend as module
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend, GDNKernelDispatcher
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context


@contextmanager
def switches(enabled):
    with patch.dict(os.environ, {"SGLANG_SAIL_PLA_CUDA": "1",
                                 "SGLANG_SAIL_GDN_FUSED_CUDA": "1" if enabled else "0"}):
        yield


class SailCase:
    def __init__(self, steps=1, fallback=None, padding="all_live"):
        self.fallback, self.padding = fallback, padding
        self.context = get_context().override_server_args(
            linear_attn_backend="triton", uses_mamba_radix_cache=False,
            enable_page_major_kv_layout=False, mamba_radix_cache_strategy="no_buffer",
            enable_dynamic_chunking=False, chunked_prefill_size=8192,
            enable_mis=fallback == "mis",
        )
        self.context.install()
        self.base = derived_case(batch=4, steps=steps, h=1, hv=4)
        self.x, self.layer = self.base.args, self.base.layer
        self.layer.q_dim = self.layer.k_dim = self.base.h*128
        self.layer.v_dim = self.base.hv*128
        self.steps, self.batch = steps, self.base.batch
        self.pool_size = self.x["ssm_state"].shape[0]
        self.extra, self.backing = {}, {}
        self.dedup_phys = None
        if fallback == "fp16":
            # Mixed activation/conv-history storage is legal upstream and makes
            # the pool eligible while the particular layer declines PLA.
            for key in ("qkv", "a", "b", "dt_bias", "conv_weight", "out"):
                self.x[key] = self.x[key].half()
            self.layer.dt_bias, self.layer.conv_weights = self.x["dt_bias"], self.x["conv_weight"]
        elif fallback == "bf16_state":
            self.x["ssm_state"] = self.x["ssm_state"].bfloat16()
            if steps > 1:
                self.x["ssm_snapshots"] = self.x["ssm_snapshots"].bfloat16()
        elif fallback == "bias":
            self.layer.bias = torch.randn(self.x["qkv"].shape[1], device="cuda", dtype=self.x["qkv"].dtype)
        elif fallback == "envelope":
            for key in ("conv_state", "ssm_state"):
                old = self.x[key]
                shape = list(old.shape)
                shape[1] += 1
                full = torch.full(shape, 0.375, device=old.device, dtype=old.dtype)
                view = full[:, :old.shape[1]]
                view.copy_(old)
                self.x[key] = view
                self.backing[key] = full
        elif fallback == "deduplicated_windows":
            assert steps > 1
            allocator = MambaPool.__new__(MambaPool)
            allocator.device, allocator.conv_window_axis = "cuda", -1
            self.dedup_phys, view = allocator._allocate_deduplicated_conv_window(
                conv_shape=tuple(self.x["conv_state"].shape[1:]), num_mamba_layers=1,
                spec_state_size=self.pool_size-1, speculative_num_draft_tokens=steps,
                conv_dtype=self.x["conv_state"].dtype)
            self.x["conv_windows"] = view[0]
        if fallback == "replayssm":
            assert steps == 1
            for key, shape in (
                ("replayssm_d", (self.pool_size, self.base.hv, 4, 128)),
                ("replayssm_k", (self.pool_size, self.base.h, 4, 128)),
                ("replayssm_g", (self.pool_size, self.base.hv, 4)),
            ):
                self.extra[key] = torch.zeros(shape, device="cuda", dtype=torch.float32)
        self.raw = self.x["qkv"]
        self.z = None
        if fallback == "tuple":
            assert steps == 1
            self.z = torch.randn((self.batch, self.base.hv*128), device="cuda", dtype=self.raw.dtype)
            self.raw = (torch.cat((self.raw, self.z), dim=1), torch.cat((self.x["b"], self.x["a"]), dim=1))
        self.mode = ForwardMode.DECODE if steps == 1 else ForwardMode.TARGET_VERIFY
        if fallback in ("ragged", "mis"):
            self.mode = ForwardMode.EXTEND
        self.fb = SimpleNamespace(
            logical_forward_mode=self.mode, forward_mode=self.mode, batch_size=self.batch,
            input_ids=torch.zeros(self.batch*steps, device="cuda", dtype=torch.int64),
            req_pool_indices=torch.arange(self.batch, device="cuda", dtype=torch.int32),
            spec_info=SimpleNamespace(draft_token_num=steps, ragged_verify_layout=None,
                                      retrieve_next_token=None, retrieve_next_sibling=None),
            seq_lens_cpu=torch.full((self.batch,), 8, dtype=torch.int64), num_padding=0,
            tbo_parent_token_range=None, multi_item_delimiter_indices=None,
            mamba_track_mask=None, mamba_track_indices=None,
            extend_prefix_lens=torch.zeros(self.batch, device="cuda", dtype=torch.int32),
            extend_prefix_lens_cpu=[0]*self.batch, extend_seq_lens_cpu=[steps]*self.batch,
            is_prefill_only=True,
        )
        if fallback == "tracking":
            self.fb.mamba_track_mask = torch.tensor([True, False, False, False], device="cuda")
            self.fb.mamba_track_indices = torch.tensor([self.batch, -1, -1, -1], device="cuda", dtype=torch.int64)
        if fallback == "ragged":
            assert steps == 3
            self.fb.extend_seq_lens_cpu = [1, 2, 4, 5]
            self.x["cu_seqlens"].copy_(torch.tensor([0, 1, 3, 7, 12], device="cuda", dtype=torch.int32))
        if fallback == "mis":
            assert steps == 3
            self.fb.multi_item_delimiter_indices = [torch.tensor([1, 2]) for _ in range(self.batch)]
        self.mutable = {name: self.x[name] for name in self.base.mutable}
        self.mutable.update(self.extra)
        self.initial = self.snapshot()
        self.initial_dedup = self.dedup_phys.clone() if self.dedup_phys is not None else None
        self.trace = {}
        self.expected, self.expected_z = None, None

    def snapshot(self):
        return {name: value.clone() for name, value in self.mutable.items()}

    def restore(self, snapshot=None):
        snapshot = self.initial if snapshot is None else snapshot
        for name, value in snapshot.items():
            if name == "conv_windows" and self.dedup_phys is not None:
                # All overlap destinations represent the same physical values.
                # Restore the underlying allocation for the initial reset.
                if snapshot is self.initial:
                    self.dedup_phys.copy_(self.initial_dedup)
                else:
                    for t in range(self.steps):
                        self.mutable[name][:, t].copy_(value[:, t])
            else:
                self.mutable[name].copy_(value)

    def backend(self, enabled):
        b = GDNAttnBackend.__new__(GDNAttnBackend)
        with switches(enabled):
            if self.fallback == "old_wheel":
                import pla.decode
                with patch.object(pla.decode, "gdn", SimpleNamespace()):
                    b.kernel_dispatcher = GDNKernelDispatcher(LinearAttnKernelBackend.TRITON,
                                                               LinearAttnKernelBackend.TRITON)
            else:
                b.kernel_dispatcher = GDNKernelDispatcher(LinearAttnKernelBackend.TRITON,
                                                           LinearAttnKernelBackend.TRITON)
        fields = dict(conv=[self.x["conv_state"].unsqueeze(0)],
                      temporal=self.x["ssm_state"].unsqueeze(0),
                      **{key: value.unsqueeze(0) for key, value in self.extra.items()})
        if self.steps > 1:
            fields.update(intermediate_ssm=self.x["ssm_snapshots"].unsqueeze(0),
                          intermediate_conv_window=[self.x["conv_windows"].unsqueeze(0)])
            cache = MambaPool.SpeculativeState(**fields)
        else:
            cache = MambaPool.State(**fields)
        pool = SimpleNamespace(mamba_cache=cache, mamba_layer_ids=[0], replayssm_is_kda=False,
                               enable_linear_replayssm=self.fallback == "replayssm",
                               enable_linear_replayssm_spec=False, replayssm_cache_base=None,
                               replayssm_spec_fold=False, replayssm_write_pos=None)
        b.req_to_token_pool = SimpleNamespace(
            size=self.pool_size-1, mamba_pool=pool, mamba_map={0: 0},
            mamba2_layer_cache=lambda _: cache.at_layer_idx(0),
            get_mamba_indices=lambda rows: self.x["slots"][rows.to(torch.int64)],
            translate_mamba_indices=lambda indices: indices,
        )
        b.device, b.pad_slot_id, b.topk = torch.device("cuda"), -1, 1 if self.steps > 1 else 0
        b.enable_unified_memory, b._fused_state_indices_ok = False, False
        b.is_draft_worker, b._graph_seq_len_fill_value = False, 1
        b.forward_metadata = ForwardMetadata(query_start_loc=self.x["cu_seqlens"], mamba_cache_indices=self.x["slots"])
        b.forward_metadata.mamba_track_indices = self.fb.mamba_track_indices
        if self.fallback == "replayssm":
            b.forward_metadata.replayssm_write_pos = torch.zeros(self.batch, device="cuda", dtype=torch.int32)
        b.verify_intermediate_state_indices = self.x.get("verify_rows", self.fb.req_pool_indices)
        b._use_strided_target_verify_qkv = True
        b.enable_mis, b.mis_metadata = self.fallback == "mis", None
        if self.fallback == "mis":
            b.mis_metadata = module.build_gdn_mis_metadata(self.fb)
        if self.fallback == "tree":
            b.topk = 2
            parent = torch.tensor([-1, 0, 0], device="cuda", dtype=torch.int32).expand(self.batch, -1).contiguous()
            nxt = torch.tensor([1, -1, -1], device="cuda", dtype=torch.int32).expand(self.batch, -1).contiguous()
            sibling = torch.tensor([-1, 2, -1], device="cuda", dtype=torch.int32).expand(self.batch, -1).contiguous()
            b.forward_metadata.retrieve_parent_token = parent
            b.forward_metadata.retrieve_next_token = nxt
            b.forward_metadata.retrieve_next_sibling = sibling
            self.fb.spec_info.retrieve_next_token, self.fb.spec_info.retrieve_next_sibling = nxt, sibling
        for name in ("state_indices_list", "query_start_loc_list", "retrieve_next_token_list",
                     "retrieve_next_sibling_list", "retrieve_parent_token_list", "_gdn_fused_graph_buffers"):
            setattr(b, name, [])
        b._gdn_fused_graph_reader_seed, b._gdn_fused_graph_max_bs = None, 0
        b.replayssm_write_pos_list = b.replayssm_force_flush_list = None
        b._prepare_pla_fused_buffers(self.fb, graph=False)
        return b

    @contextmanager
    def tracing(self, backend):
        self.trace = dict(conv=0, tuple_conv=0, prefill_conv=0, persistent_prefill_conv=0,
                          native_attempt=0, native_launch=0)
        conv, tuple_conv = module.causal_conv1d_update, module.fused_qkvzba_causal_conv1d_update_contiguous
        prefill_conv = module.causal_conv1d_fn
        native = backend.kernel_dispatcher.pla_fused.forward_out
        def counted(name, fn):
            def call(*args, **kwargs):
                self.trace[name] += 1
                return fn(*args, **kwargs)
            return call
        def fused(**kwargs):
            self.trace["native_attempt"] += 1
            result = native(**kwargs)
            if int(result) == 1:
                self.trace["native_launch"] += 1
            return result
        def prefill(*args, **kwargs):
            self.trace["prefill_conv"] += 1
            state = kwargs.get("conv_states")
            if state is not None and state.data_ptr() == self.x["conv_state"].data_ptr():
                self.trace["persistent_prefill_conv"] += 1
            return prefill_conv(*args, **kwargs)
        backend.kernel_dispatcher.pla_fused.forward_out = fused if native is not None else None
        try:
            with patch.object(module, "causal_conv1d_update", counted("conv", conv)), \
                 patch.object(module, "fused_qkvzba_causal_conv1d_update_contiguous", counted("tuple_conv", tuple_conv)), \
                 patch.object(module, "causal_conv1d_fn", prefill):
                yield
        finally:
            backend.kernel_dispatcher.pla_fused.forward_out = native

    def call(self, backend):
        with torch.no_grad():
            fn = backend.forward_decode if self.steps == 1 else backend.forward_extend
            return fn(layer=self.layer, forward_batch=self.fb, mixed_qkv=self.raw,
                      a=self.x["a"], b=self.x["b"])

    def record_output(self, result):
        out, z = result if isinstance(result, tuple) else (result, None)
        self.x["out"].copy_(out.reshape_as(self.x["out"]))
        return z

    def reference(self):
        b = self.backend(False)
        with self.tracing(b):
            z = self.record_output(self.call(b))
        self.reference_trace = dict(self.trace)
        self.expected, self.expected_z = self.snapshot(), None if z is None else z.clone()

    def check(self, result):
        z = self.record_output(result)
        pairs = [(name, value, self.expected[name]) for name, value in self.mutable.items()]
        if z is not None:
            pairs.append(("tuple_z", z, self.expected_z))
        compare_pairs(pairs)
        for key, full in self.backing.items():
            assert (full[:, self.x[key].shape[1]:] == 0.375).all().item()

    def check_switch(self):
        self.reference()
        self.restore()
        b = self.backend(True)
        b.init_forward_metadata_in_graph(self.fb)
        with self.tracing(b):
            result = self.call(b)
        self.check(result)
        if self.fallback is None:
            assert self.trace["native_launch"] == 1 and self.trace["conv"] == 0
            if self.steps > 1:
                self.base.expected = self.expected
                self.base.slots_host = self.x["slots"][:self.batch].cpu().tolist()
                self.base.rows_host = self.x["verify_rows"][:self.batch].cpu().tolist()
                self.base.check_commit()
        else:
            assert self.trace["native_launch"] == 0, self.trace
            assert self.trace["conv"] == self.reference_trace["conv"], self.trace
            assert self.trace["tuple_conv"] == self.reference_trace["tuple_conv"], self.trace
            assert self.trace["prefill_conv"] == self.reference_trace["prefill_conv"], self.trace
            assert self.trace["persistent_prefill_conv"] == self.reference_trace["persistent_prefill_conv"], self.trace
        self.restore()
        return b

    def check_graph(self, iterations=100):
        assert self.fallback not in ("ragged", "mis", "replayssm", "tracking", "tree")
        b = self.backend(True)
        MambaAttnBackendBase.init_cuda_graph_state(b, self.batch, self.batch*self.steps)
        original_requests = self.fb.req_pool_indices.clone()
        self.fb.req_pool_indices.zero_()  # The actual runner's dummy capture rows.
        b.init_forward_metadata_out_graph(self.fb, in_capture=True)
        prepared = b.forward_metadata.gdn_fused_buffers
        assert (b.forward_metadata.mamba_cache_indices == self.x["slots"][0]).all().item()
        if prepared is not None:
            assert (prepared.capture_warmup_slots == -1).all().item()
            assert prepared.capture_warmup_slots.data_ptr() != b.forward_metadata.mamba_cache_indices.data_ptr()
        b.init_forward_metadata_in_graph(self.fb)
        self.call(b)  # Actual upstream/fused warmup with capture's dummy slots.
        self.restore()
        before_capture = self.snapshot()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            b.init_forward_metadata_in_graph(self.fb)
            with ExitStack() as guards:
                if self.fallback is None:
                    for name in ("empty", "zeros", "empty_like", "zeros_like", "arange"):
                        guards.enter_context(patch.object(torch, name, side_effect=AssertionError("fused capture allocation")))
                    for name in ("cpu", "item", "tolist"):
                        guards.enter_context(patch.object(torch.Tensor, name, side_effect=AssertionError("fused capture device readback")))
                result = self.call(b)
        # The private warmup strategy relies on real capture recording work,
        # not executing the native kernel against repeated reserved slot 0.
        for name, value in self.mutable.items():
            assert torch.equal(value, before_capture[name]), f"capture mutated {name}"
        self.fb.req_pool_indices.copy_(original_requests)
        self.restore()
        for iteration in range(iterations):
            live = [True]*self.batch
            if self.padding == "all_empty":
                live = [False]*self.batch
            elif self.padding == "alternating":
                live = [(i+iteration) % 2 == 0 for i in range(self.batch)]
            elif self.padding == "empty_edges":
                live = [0 < i < self.batch-1 for i in range(self.batch)]
            slots = [(i+iteration) % self.pool_size if live[i] else -1 for i in range(self.batch)]
            self.x["slots"].copy_(torch.tensor(slots, device="cuda", dtype=torch.int32))
            if self.steps > 1:
                self.x["verify_rows"].copy_(torch.tensor([(self.batch-1-i+iteration) % self.pool_size
                                                          for i in range(self.batch)], device="cuda", dtype=torch.int32))
            before = self.snapshot()
            if self.fallback is None:
                # The fused API defines empty rows as no snapshot work. The
                # upstream Verify kernel can write scratch rows for slot=-1;
                # only submit live requests to the independent graph oracle.
                self.base.slots_host = slots
                self.base.rows_host = (self.x["verify_rows"].cpu().tolist() if self.steps > 1 else None)
                self.base.offsets_host = [i*self.steps for i in range(self.batch+1)]
                self.base.initial = before
                self.base.run_reference()
                self.expected = self.base.expected
            else:
                self.reference()
            self.restore(before)
            b.init_forward_metadata_out_graph(self.fb, in_capture=False)
            if prepared is not None:
                prepared.readers.fill_(11)
            graph.replay()
            if self.fallback is None:
                self.record_output(result)
                self.base.check()
            elif self.steps > 1:
                # Legacy padding output/scratch rows are unspecified (the
                # convolution skips them). Compare all persistent state and
                # windows, plus every live output/snapshot; never declare
                # undefined legacy scratch bytes equivalent or zero.
                self.record_output(result)
                live_index = torch.tensor([i for i, valid in enumerate(live) if valid], device="cuda", dtype=torch.int64)
                rows = self.x["verify_rows"].index_select(0, live_index).long()
                pairs = [(name, self.x[name], self.expected[name]) for name in ("conv_state", "ssm_state", "conv_windows")]
                pairs += [("out", self.x["out"].view(self.batch, self.steps, -1).index_select(0, live_index),
                           self.expected["out"].view(self.batch, self.steps, -1).index_select(0, live_index)),
                          ("ssm_snapshots", self.x["ssm_snapshots"].index_select(0, rows),
                           self.expected["ssm_snapshots"].index_select(0, rows))]
                compare_pairs([pair for pair in pairs if pair[1].numel()])
            else:
                self.check(result)
            if prepared is not None:
                assert torch.count_nonzero(prepared.readers).item() == 0
            out = result[0] if isinstance(result, tuple) else result
            for i, valid in enumerate(live):
                if not valid and (self.fallback is None or self.steps == 1):
                    assert torch.count_nonzero(out.reshape(-1, self.base.hv, 128)[i*self.steps:(i+1)*self.steps]).item() == 0
        return dict(prepared=prepared is not None, iterations=iterations, fallback=self.fallback,
                    window_stride=list(self.x["conv_windows"].stride()) if self.steps > 1 else None)
