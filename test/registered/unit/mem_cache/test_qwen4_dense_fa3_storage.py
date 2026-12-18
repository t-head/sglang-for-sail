"""Dense QSA storage chains cannot reuse sparse pages or state sidecars."""

import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.disaggregation.kv_events import BlockStored
from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.utils import (
    get_hash_str,
    get_storage_hash_str,
    storage_namespace_seed,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

QSA_CONFIG = SimpleNamespace(
    indexer_n_heads=4,
    indexer_kv_heads=1,
    indexer_head_dim=128,
    indexer_budget=2048,
    indexer_compress_ratio=4,
)


@pytest.fixture
def dense_qsa():
    with (
        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(True),
        get_context().override_server_args(attention_backend="fa3"),
        patch("sglang.srt.utils.device.is_sail", return_value=True),
        patch(
            "sglang.srt.runtime_context.process_model_config",
            return_value=SimpleNamespace(hf_config=QSA_CONFIG),
        ),
    ):
        yield


@pytest.mark.parametrize(
    "extra_key,cache_salt", [(None, None), ("", ""), ("adapter", "tenant")]
)
def test_page_and_continuation_keys_are_isolated_without_changing_request_namespaces(
    dense_qsa, extra_key, cache_salt
):
    key = RadixKey(list(range(12)), extra_key=extra_key, cache_salt=cache_salt)
    with envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(False):
        sparse = get_storage_hash_str(key, page_size=4)
    assert sparse == get_hash_str(
        key, storage_namespace_seed(key.extra_key, key.cache_salt), page_size=4
    )
    dense = get_storage_hash_str(key, page_size=4)
    assert len(dense) == len(sparse) == 3
    assert set(dense).isdisjoint(sparse)
    first = get_storage_hash_str(key[:4], page_size=4)
    assert dense == first + get_storage_hash_str(key[4:], first[-1], page_size=4)
    assert dense != get_storage_hash_str(
        RadixKey(list(key), extra_key=extra_key, cache_salt="other"), page_size=4
    )


def test_same_backend_identity_cannot_restore_other_attention_mode(dense_qsa):
    config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="same-model",
    )
    key = RadixKey(list(range(8)))
    with envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(False):
        sparse = get_storage_hash_str(key, page_size=4)
    dense = get_storage_hash_str(key, page_size=4)
    for written, read in ((dense, sparse), (sparse, dense)):
        with tempfile.TemporaryDirectory() as root:
            store = HiCacheFile(config, file_path=root)
            for writer_key, reader_key in zip(written, read):
                assert store.set(writer_key, torch.zeros(64, dtype=torch.uint8))
                assert store.exists(writer_key)
                assert not store.exists(reader_key)
                assert store.get(reader_key, torch.empty(64, dtype=torch.uint8)) is None
                for component in (PoolName.MAMBA, PoolName.INDEXER):
                    assert store._get_component_keys(
                        writer_key, component
                    ) != store._get_component_keys(reader_key, component)


@pytest.mark.parametrize(
    "config,pair,sail",
    [
        (SimpleNamespace(), ("fa3", "fa3"), True),
        (QSA_CONFIG, ("qsa", "qsa"), True),
        (QSA_CONFIG, ("fa3", "qsa"), True),
        (QSA_CONFIG, ("fa3", "fa3"), False),
    ],
)
def test_unrelated_models_backends_and_platforms_keep_existing_hashes(
    config, pair, sail
):
    key = RadixKey([1, 2, 3, 4])
    with (
        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(True),
        get_context().override_server_args(
            prefill_attention_backend=pair[0], decode_attention_backend=pair[1]
        ),
        patch("sglang.srt.utils.device.is_sail", return_value=sail),
        patch(
            "sglang.srt.runtime_context.process_model_config",
            return_value=SimpleNamespace(hf_config=config),
        ),
    ):
        assert get_storage_hash_str(key, page_size=4) == get_hash_str(key, page_size=4)


def test_default_hashes_do_not_read_runtime_attention_config():
    key = RadixKey([1, 2, 3, 4])
    with (
        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(False),
        patch(
            "sglang.srt.runtime_context.attention_backends",
            side_effect=AssertionError("must not read config"),
        ),
    ):
        assert get_storage_hash_str(key, page_size=4) == get_hash_str(key, page_size=4)


@pytest.mark.parametrize("cache_salt", [None, "tenant-a"])
def test_storage_isolation_preserves_published_event_hashes_and_split_links(
    dense_qsa, cache_salt
):
    for extra_key in (None, "lora-a"):
        published = []
        for dense in (False, True):
            with envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(dense):
                cache = RadixCache.create_simulated(
                    page_size=4, enable_kv_cache_events=True
                )
                for tokens in ([1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 9, 10, 11, 12]):
                    cache.insert(
                        InsertParams(
                            key=RadixKey(
                                tokens, extra_key=extra_key, cache_salt=cache_salt
                            ),
                            value=torch.tensor(tokens, dtype=torch.int64),
                        )
                    )
                published.append(
                    [
                        (event.parent_block_hash, tuple(event.block_hashes))
                        for event in cache.take_events()
                        if isinstance(event, BlockStored)
                    ]
                )
        assert published[0] == published[1]
        assert published[1][-1][0] is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
