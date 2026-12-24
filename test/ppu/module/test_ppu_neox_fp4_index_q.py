"""Compare fused index-Q bytes with the release's separate PPU operations."""

import pytest
import torch

from sglang.kernels.ops.attention.dsa.ppu_index_q import pack_q
from sglang.kernels.ops.attention.dsa.triton_kernel import downcast_to_mxfp4_indexer
from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.utils import get_device_sm, is_sail

pytestmark = pytest.mark.skipif(
    not is_sail() or get_device_sm() != 89,
    reason="Requires an M890 PPU",
)


@pytest.mark.parametrize("tokens,position_dtype", [(1, torch.int32), (129, torch.int64)])
def test_fused_index_q_matches_release_bytes(tokens, position_dtype):
    generator = torch.Generator(device="cuda").manual_seed(261122)
    rope = RotaryEmbedding(64, 64, 1024, 10000, True, torch.bfloat16).to("cuda")
    query = torch.randn(
        (tokens, 64, 128), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    positions = torch.arange(tokens, device="cuda", dtype=position_dtype) * 3 + 17
    reference_q = query.clone()
    dummy_k = query.new_zeros((tokens, 64))
    rope.forward_cuda(positions, reference_q[..., :64], dummy_k)
    expected = downcast_to_mxfp4_indexer(rotate_activation(reference_q), -1)
    actual = pack_q(query, positions, rope.cos_sin_cache)

    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
