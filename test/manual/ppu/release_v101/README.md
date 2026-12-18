# PPU v1.0.1 review candidates

These candidates are opt-in until their checkpoints, reference data and device results have been reviewed. Run one feature on an allocated PPU host with the release kernel, pytest and the release test dependencies installed.

    export PPU_REVIEW_RECIPES=/fixtures/recipes.json
    python3 scripts/ci/ppu/run_review_candidate.py F25 --junitxml=F25.xml

The command exits nonzero if any selected subcase failed, skipped or did not execute. To inspect a single subcase, set PYTHONPATH to the checkout's python and test directories and select its pytest node directly. The manual workflow accepts the same feature IDs. Configure PPU_FEATURE_TEST_IMAGE, PPU_FEATURE_CONTAINER_OPTIONS, PPU_FEATURE_HF_CACHE and PPU_REVIEW_FIXTURES for the runner. Mount referenced checkpoints and media read-only at the paths used by recipes.json. PD and EP jobs require a matching communication provider, RDMA devices and sufficient locked memory. Reserve all devices and services for the run.

## Feature acceptance and recipe fields

A server specification is an object with a model checkpoint, a list of CLI args, and optional env and startup timeout (seconds). All local paths are container paths. A minimal two-rank checkpoint test recipe is:

    {
      "F16": {
        "model": "/fixtures/models/small-causal-lm",
        "args": ["--tp-size", "2", "--context-length", "4096"]
      }
    }

| ID | Acceptance | Recipe details | Upstream |
| --- | --- | --- | --- |
| M01 | For formal Qwen4 dense and MoE, both chat modes emit reasoning, the weather tool and its Paris argument. | dense and moe server specs with the release parsers. | [#55674](https://github.com/sgl-project/sglang/pull/55674), [#55675](https://github.com/sgl-project/sglang/pull/55675), [#55676](https://github.com/sgl-project/sglang/pull/55676), [#55683](https://github.com/sgl-project/sglang/pull/55683) |
| M04 | Hunyuan-4-Flash DFly on/off returns equal greedy token IDs for image and text prompts, with actual draft acceptance. | A server spec plus draft_args.DFLY, a list of CLI arguments. | [#51668](https://github.com/sgl-project/sglang/pull/51668), [#51937](https://github.com/sgl-project/sglang/pull/51937), [#51938](https://github.com/sgl-project/sglang/pull/51938) |
| M05 | Ling-3.2 NEXTN and DSpark preserve token IDs for individual and concurrent red/blue image requests. | Same schema with draft_args.NEXTN and draft_args.DSPARK. | [#52593](https://github.com/sgl-project/sglang/pull/52593) |
| M07 | Compare long-prompt greedy token IDs with a single pipeline stage and a legal multistage split. | Mistral Large 4 server spec and pp_size greater than one. Supply sufficient TP capacity for both runs. | [#47271](https://github.com/sgl-project/sglang/pull/47271), [#56874](https://github.com/sgl-project/sglang/pull/56874) |
| M11 | Compare streamed and complete GigaChat 4 tool names and parsed arguments. | Server spec with the supported tool parser. | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| M12 | Check Zaya 8B continuations on either side of the sliding-window boundary and a tool call. | Server spec, window in tokens and golden.before / golden.after containing input_ids and independent output_ids. | [#57496](https://github.com/sgl-project/sglang/pull/57496) |
| M13 | Load MiniCPM5 MoE, generate ordinary text and validate a tool call. | MiniCPM5-15B-A2.5B server spec with tool parser. | [#52071](https://github.com/sgl-project/sglang/pull/52071) |
| M14 | Batch embedding results match fixed reference vectors for each ModernBERT input. | Server spec, texts and aligned reference_vectors from independent last-token pooling and L2 normalization. The base checkpoint was tested with triton attention, a single KV pool (--disable-hybrid-swa-memory), disabled radix caching and no chunked prefill. | [#11256](https://github.com/sgl-project/sglang/pull/11256), [#55506](https://github.com/sgl-project/sglang/pull/55506) |
| M16 | Generate both text-to-video and image-to-video outputs. Check dimensions, frame count, FPS and decoded reference frames. | t2v and i2v server specs. Each needs prompt, size (WxH), seconds, fps, num_frames, seed, max_mae (RGB 0–255) and reference_frames mapping frame index strings to PNGs. i2v also needs input_image. | [#55177](https://github.com/sgl-project/sglang/pull/55177) |
| F04 | Run the existing Kimi W4A16 accuracy, Qwen INT8 TP and EP accuracy, and DSpark DeepEP idle-rank handshake assertions. | Map kimi, qwen_tp, qwen_ep and dspark to the corresponding checkpoint paths. Reserve the full topology, including 16 PPUs for Kimi. | [#47588](https://github.com/sgl-project/sglang/pull/47588) |
| F06 | The DFlash worker loads a DMTP draft, accepts and rejects draft tokens, and reproduces ordinary greedy continuations. | Qwen4 server spec, draft (DMTP checkpoint), prompts (at least two) and optional draft_args selecting the PPU-supported draft backend. | [#55468](https://github.com/sgl-project/sglang/pull/55468) |
| F10 | A real NIXL prefill/decode pair with unified pages matches a single server's tokens and logprobs across page boundaries. | A model path for the upstream Qwen3.5 GDN hybrid fixture, two PPUs, NIXL and a working transport. | [#50767](https://github.com/sgl-project/sglang/pull/50767) |
| F13 | After a remote prefix write, check storage hits, hybrid-tail continuation and then backing-store fallback with an unavailable peer. | kvcr and supernode each use a dedicated remote peer_url, and baseline, consumer, fallback_consumer server specs. Use a hybrid SWA/Mamba checkpoint, a long prefix and a tail. Configure the fallback consumer with a deliberately unavailable peer in its isolated namespace. write_metric, hit_metric and fallback_metric each contain an actual Prometheus counter name and optional labels. Enable the storage detail and metrics endpoints. | [#51381](https://github.com/sgl-project/sglang/pull/51381), [#56835](https://github.com/sgl-project/sglang/pull/56835), [#54622](https://github.com/sgl-project/sglang/pull/54622), [#56963](https://github.com/sgl-project/sglang/pull/56963) |
| F14b | Shrink NIXL elastic EP during a live decode. The in-flight output and a new request on surviving ranks match the baseline. | Multirank MoE server spec with --elastic-ep-backend nixl, appropriate EP topology and a smaller target_ep_size. | [#33111](https://github.com/sgl-project/sglang/pull/33111) |
| F16 | Both prepare modes reach the aggregated prepared state. Repeated restore is idempotent and the multi-rank model resumes the same generation. | A server spec with --tp-size or --pp-size greater than one. | [#45769](https://github.com/sgl-project/sglang/pull/45769) |
| F19 | Capture a real PPU plugin graph, change the input twice, replay and compare each device result with eager execution. | One PPU and an installed out-of-tree decode breakable graph provider. No model needed. | [#50150](https://github.com/sgl-project/sglang/pull/50150) |
| F25 | A two-PPU DiT stage transfer matches an unsplit forward on both ranks. Per-request LoRA A, B, base and A again match dedicated references. | Two PPUs for DiT. For LoRA, a diffusion server spec with two distinct adapters (paths), request (fixed seed and prompt) and max_mae in RGB units. Use references that distinguish both adapters and the base. | [#53704](https://github.com/sgl-project/sglang/pull/53704), [#55146](https://github.com/sgl-project/sglang/pull/55146) |

## Remaining review decisions

| ID | Decision |
| --- | --- |
| M06 Step-5-Preview | Defer whole-model startup and accuracy until an equivalent PPU DeepSelect path is available. |
| M08 Amazon Ergo | Defer comparison of single-rank and expert-parallel BF16 outputs until a deployable checkpoint and supported EP configuration are available. |
| F23 XGrammar Lark fallback | Recommend an upstream CPU test that forces EBNF compilation to fail and checks Lark success and invalid-grammar reporting. Parsing and compilation do not require device execution. |
