# Release feature E2E

Run one scenario per job in a PPU runtime image with pytest and the dependencies of the upstream test. The workflow takes the image, Docker options for the allocated devices, and an offline Hugging Face hub cache directory from the repository variables `PPU_FEATURE_TEST_IMAGE`, `PPU_FEATURE_CONTAINER_OPTIONS`, and `PPU_FEATURE_HF_CACHE`. Run from the repository root to use the same entry point locally.

```sh
PYTHONPATH="$PWD/python" python3 scripts/ci/ppu/run_feature_e2e.py F20 --junitxml=F20.xml
```

| Feature | Upstream test PR | Prerequisites and assertions |
| --- | --- | --- |
| M02 Inkling-2-Small | [#51552](https://github.com/sgl-project/sglang/pull/51552) | G01 relative-attention implementation and a validated four-device DSPARK recipe in INKLING2_SMALL_PPU_ARGS. Check GSM8K, accepted length, vision and tools. |
| M03 Inkling-2-Mini | [#53532](https://github.com/sgl-project/sglang/pull/53532) | G01 and a validated TP1 DSPARK recipe in INKLING2_MINI_PPU_ARGS. Check the Mini thresholds, vision and tools. |
| M09 Nemotron 3.5 Rerank | [#47340](https://github.com/sgl-project/sglang/pull/47340) | Pinned checkpoint and reference image. Compare scores and ordering under batching and concurrency. |
| M10 Nemotron 3.5 Parse | [#47500](https://github.com/sgl-project/sglang/pull/47500) | Pinned checkpoint. Check text, classes, boxes and stop reason for generated pages. |
| M15 LingBot-VLA 2.0 | [#55265](https://github.com/sgl-project/sglang/pull/55265) | Base and RoboTwin weights. Check the HTTP action horizon, changed observations and eager parity. |
| F09 PD one-token prefill | [#53153](https://github.com/sgl-project/sglang/pull/53153) | Two devices, router and PD transport. Compare the direct prefill and routed paths, including cache hits. |
| F11 HiCache KV sharding | [#46943](https://github.com/sgl-project/sglang/pull/46943) | Four devices, Mooncake storage and RDMA with adequate locked memory. PPU defaults to fa3. Set SGLANG_TEST_PPU_KV_SHARD_BACKEND when the installed platform registers another sharding-capable backend. Restart prefill and check reload, partial hits and output. |
| F14a elastic EP expansion | [#47859](https://github.com/sgl-project/sglang/pull/47859) | Four devices, RDMA and Mooncake. Grow EP2 to EP3 and EP4, compare old and new ranks with decode graph enabled. |
| F15 session forking | [#55135](https://github.com/sgl-project/sglang/pull/55135) | Qwen2.5-VL-3B-Instruct and image assets. Fork after an image turn and compare continuation with replay. |
| F18 persistent graphs | [#42254](https://github.com/sgl-project/sglang/pull/42254) | PPU-compatible Foundry wheel and driver hooks. Require actual graph restore/replay and greedy parity. |
| F20 WeightCache vmm_fd | [#46953](https://github.com/sgl-project/sglang/pull/46953) | Qwen3-0.6B and working VMM handle export. Verify mapped weights, torch IPC parity and generation after daemon exit. |
| F22 SynthID | [#45894](https://github.com/sgl-project/sglang/pull/45894) | Qwen2.5-0.5B-Instruct and the EAGLE3 target/draft pair. Check mixed watermarks and accepted drafts. |

All PR numbers in this table refer to sgl-project/sglang. A successful selection must run every collected assertion. Missing devices, missing dependencies, or a skipped upstream test leave the scenario unverified.
