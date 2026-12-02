# SPDX-License-Identifier: Apache-2.0
"""Execute the new SAIL backend against an actual pre-fused PLA wheel."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import torch
import pla.decode.gdn as old_gdn

from sglang.srt.layers.attention.linear import gdn_backend as module
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend, GDNKernelDispatcher
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.mem_cache.memory_pool import MambaPool


def main():
    assert not hasattr(old_gdn, "gdn_fused_forward_out"), old_gdn.__file__
    dispatcher = GDNKernelDispatcher(LinearAttnKernelBackend.TRITON, LinearAttnKernelBackend.TRITON)
    assert not dispatcher.pla_fused.available
    torch.manual_seed(19)
    raw = torch.randn((2, 512), device="cuda", dtype=torch.bfloat16)
    a = torch.randn((2, 2), device="cuda", dtype=torch.bfloat16)
    beta = torch.randn_like(a)
    conv = torch.randn((4, 512, 3), device="cuda", dtype=torch.bfloat16)
    state = torch.randn((4, 2, 128, 128), device="cuda", dtype=torch.float32)
    initial_conv, initial_state = conv.clone(), state.clone()
    slots = torch.arange(2, device="cuda", dtype=torch.int32)
    cu = torch.arange(3, device="cuda", dtype=torch.int32)
    layer = SimpleNamespace(layer_id=0, num_q_heads=1, num_k_heads=1, num_v_heads=2,
                            head_q_dim=128, head_k_dim=128, head_v_dim=128,
                            q_dim=128, k_dim=128, v_dim=256, activation="silu", bias=None,
                            A_log=torch.ones(2, device="cuda", dtype=torch.float32),
                            dt_bias=torch.ones(2, device="cuda", dtype=torch.bfloat16),
                            conv_weights=torch.randn((512, 4), device="cuda", dtype=torch.bfloat16))
    cache = MambaPool.State(conv=[conv], temporal=state)
    backend = GDNAttnBackend.__new__(GDNAttnBackend)
    backend.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=lambda _: cache)
    backend.forward_metadata = ForwardMetadata(query_start_loc=cu, mamba_cache_indices=slots)
    backend.kernel_dispatcher = dispatcher
    fb = SimpleNamespace(batch_size=2, mamba_track_mask=None)
    real_conv = module.causal_conv1d_update
    with torch.no_grad():
        processed = real_conv(raw, conv, layer.conv_weights, None, "silu", conv_state_indices=slots)
        expected = dispatcher.packed_decode(processed, a, beta, A_log=layer.A_log, dt_bias=layer.dt_bias,
                                             scale=128**-0.5, ssm_states=state, cache_indices=slots,
                                             num_v_heads=2, head_v_dim=128).clone()
        expected_conv, expected_state = conv.clone(), state.clone()
        conv.copy_(initial_conv)
        state.copy_(initial_state)
        with patch.object(module, "causal_conv1d_update", wraps=real_conv) as calls:
            actual = backend.forward_decode(layer=layer, forward_batch=fb, mixed_qkv=raw, a=a, b=beta)
            assert calls.call_count == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(conv, expected_conv) and torch.equal(state, expected_state)
    print(json.dumps(dict(old_wheel_module=old_gdn.__file__, available=dispatcher.pla_fused.available,
                          convolution_updates=1, output_and_complete_state="PASSED")))


if __name__ == "__main__":
    main()
