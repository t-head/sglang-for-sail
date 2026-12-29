# PPU Serving Recipe & Preset Authoring Guide

This guide defines the authoring contract for `test/ppu/recipes/` (`ppu-serving/v1`)
and `test/ppu/policy/` (`ppu-test-policy/v1`) in **SGLang for SAIL**. To find the CI matrix
and full serving preset catalog for a run, see [README.md](README.md). For
cluster runner provisioning and workflow labels, see
[`scripts/ci/ppu/README.md`](../../scripts/ci/ppu/README.md).

## 1. Directory Layout & Single Source of Truth

| Path | Ownership | Contents |
| --- | --- | --- |
| `test/ppu/recipes/<org>/<model>.yaml` | Framework serving config | `sglang.launch_server` arguments, allowlisted serving env vars, precision variants, hardware overrides, named presets, and PD deployments |
| `test/ppu/policy/models/<slug>.yaml` | CI execution policy | Recipe and optional deployment references, dummy/layer rules, GSM8K & microbench stages, and `light_perf` cases |
| `test/ppu/policy/datasets/<id>.yaml` | Evaluation dataset contract | Dataset version, few-shot count, filters, and expected sample count |
| `test/ppu/golden/accuracy_<key>_<chip>.json` | Accuracy reference | Reviewed GSM8K reference score and tolerance band (`±0.02`) per `golden_model_key` and chip (`890p` or `810e`) |
| `test/ppu/README.md` | Contributor guide | Links to CI summaries, matrix artifacts and local preview instructions |

Keep server arguments, environment, device placement and routing in the model recipe.
A model policy references the recipe by repository-relative path. It inherits the model
ID and the selected variant's hardware. Omit `variant` to select `default`. For a
portable BF16 variant, an explicit hardware target can select the other board.

Set the optional top-level `golden_model_key` in the policy to reuse an existing
baseline. It defaults to the selected variant's model asset name. The recipe
does not need a baseline or CI policy. Set `tiers.model_sanity.ready_timeout_s`
to override the default 2400-second server startup timeout for a slow checkpoint.

Set `scope: pr` or `scope: nightly` on a policy to separate the two schedules.
An unscoped policy is shared. A recipe can have several policies. Select the
serving preset with `tiers.model_sanity.preset` and put workload settings in
the policy. The PR workflow keeps the existing Light Perf cases.

For staged PR Model Sanity, put the probe, evaluation
and benchmark settings in `stages`. The runner supplies the Model Sanity questions
and answer key. Only Fast Sanity needs a prompt in its policy.

Set `pd_only: true` on a variant that has only PD roles. This prevents the
catalog from exposing its shared arguments as a standalone server.
For a disaggregated deployment, define the node ranks, paired `pd_prefill`
and `pd_decode` roles, router, network and timeouts under `deployments`
in the recipe. Set `tiers.e2e_perf.deployment` in the
policy to the name of a recipe deployment. The performance Golden records the
workload and expected metrics. Recheck the baseline when changing the hardware
layout or serving parameters that affect performance.
Each PD policy selects one deployment. Set `tiers.e2e_perf.gsm8k: true` to
run full GSM8K through the same router after the performance stages. The
performance and accuracy checks use separate baselines. See the
[collection instructions and measurement sources](policy/GOLDENS.md).

Use contiguous node ranks starting at zero and declare the router on rank zero.
Role placements must match their preset width and cannot overlap on a node.
Roles can share a node without occupying all its reserved devices. A catalog
deployment may use different node widths, but E2E cluster runs reserve uniform
nodes supported by the targeted hardware pool. The router policy can be `random`
(MiniLB), `round_robin`, `default`, or `cache_aware` (prefill policy).

The benchmark's cache setting must agree with the deployment. Use zero prefix
length for uncached random Generate, or a positive length for shared-prefix reuse.
`sglang_chat_bench` uses shared-prefix requests on the Chat endpoint.
A policy can use `golden_profile` to select `performance_<model>_<chip>_<profile>.json`.
Omitting the profile uses `performance_<model>_<chip>.json`.

Light Perf uses the same serving variants and presets as deployment. Set the
default variant in `tiers.light_perf.variant`. A case may select a different
`variant` or `preset` for its workload. Cases in a job must share the checkpoint,
tokenizer, hardware and device allocation. Run the matching shape for a
dedicated prefill or decode configuration. A shared serving command may
exercise both shapes. Keep the engine, input shape, dummy-weight setting,
cache mode and throughput checks in the policy. Do not create a copy of the
serving arguments for the benchmark.

For a speculative decode case, choose `steady_state_output_throughput` to
measure full-batch generation with real weights. CI selects `one_batch_server`
for that case and checks the effective recipe for `--speculative-algorithm`.
Other cases retain their configured engine and weights. Set
`baseline_established: false` while collecting three batches per shape,
then set `min_tokens_per_s` and `allowed_drop_ratio` after reviewing the
measurements. Calibrate again when changing the benchmark or weight mode.

For `one_batch`, CI bounds the KV cache using the batch size, longest input
and requested output length. It reserves an extra page per request and rounds
the total up to a multiple of 4096 tokens to leave room for activations.
An explicit `--max-total-tokens` in the recipe or `tiers.light_perf.kv_cache_tokens`
in the policy takes precedence. Specify only one. A tier budget must cover
every direct `one_batch` shape. A steady-state decode case in the same job
uses the serving recipe's cache size.

For prefill with either benchmark, set `warmup_per_shape: true` to run
one untimed request at each input length before its measured requests.
Set `samples_per_shape: 3` to report and gate on the median throughput of
three consecutive measurements per length. This setting also applies after
calibration. The default is one measurement per length. Without per-shape
warmup, `one_batch` warms the first shape and `one_batch_server` warms each
batch size with 1024 input tokens and 16 output tokens.

## 2. Recipe Boundaries (What Must Never Appear in Recipes)

A serving recipe describes **only** how to launch `python3 -m sglang.launch_server` for
a public model. `scripts/ci/ppu/ppu_recipe.py validate --all` fails closed on the
following violations:

- **No runner- or policy-owned flags**: Never hardcode `--model-path`, `--model`,
  `--tokenizer-path`, `--served-model-name`, `--host`, `--port`, `--disable-radix-cache`,
  `--enable-prefix-caching`, `--no-enable-prefix-caching`, `--load-format`,
  `--enable-metrics`, or `--config`, and never set `num_hidden_layers` inside
  `--json-model-override-args` directly in a recipe. The runner injects endpoint flags,
  `--enable-metrics`, prefix-cache controls, dummy weights, and layer overrides from the
  active policy tier.
- **Canonical hyphenated CLI flags & valid SGLang values**: Every CLI option must use
  hyphenated spelling (never underscore options), `--mem-fraction-static` must be a
  finite float in `(0.0, 1.0]`, `--attn-dp-size` must be used instead of deprecated
  `--enable-dp-attention`, and `--reasoning-parser` / `--tool-call-parser` must match
  installed `sglang.srt.server_args.ServerArgs` choices (for example, `--tool-call-parser
  glm47` and `--reasoning-parser glm45` for GLM-5.3).
- **No client workload or router settings**: Do not put input/output sequence lengths
  (ISL/OSL), concurrency lists, prompt counts, `sglang_router.launch_router` flags, or
  sampling/dataset parameters in serving recipes.
- **No runtime-mode or host-specific environment variables**: Variables such as
  `HF_HOME`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `CUDA_VISIBLE_DEVICES`,
  `SGLANG_USE_MODELSCOPE`, `SGLANG_WARMUP_TIMEOUT`, `VLLM_SERVER_DEV_MODE`, or
  `VLLM_USE_MODELSCOPE` are forbidden in recipes. Declare external variables in
  `ppu.external_env`. These include `DG_*`, `HGGC_*`, `SGLANG_NSA_DUAL_STREAM`,
  `DEEPEP_NUM_MAX_ICN_PEERS`, `DEEPEP_COMBINE_TOKEN_BALANCED`, `SAIL_SGL_DEEPEP_ICN`,
  `TORCHINDUCTOR_WORKER_START` and `TRITON_PRINT_AUTOTUNING`. The named exceptions
  in `EXTERNAL_ENV_EXACT` only allow those specific keys.
- **No private infrastructure, credentials, or unreleased models**: Public recipes must
  never contain local/shared filesystem paths, internal domains or mirrors, IPv4
  literals, physical hostnames, physical RDMA/IB NIC interface names, credential-bearing
  CLI flags (`--api-key`, `--admin-api-key`, `--ssl-keyfile*`, `--*password*`,
  `--*secret*`, `--*token*`) or secret environment variables (`*_API_KEY`, `*_SECRET`,
  `*_TOKEN`, `*_PASSWORD`), or non-public model identifiers. Use logical `ppu.assets`,
  public Hugging Face `owner/name` repo IDs, and topology placeholders instead.

## 3. Hardware x Precision Binding Contract

Each target T-Head Zhenwu hardware family supports native `bf16` alongside its
hardware-specific quantized precisions:

| Hardware ID | Device Name | Allowed Variant Precisions |
| --- | --- | --- |
| `zhenwu_m890` | Zhenwu M890 (`ZW-M890P`) | `bf16`, `mxfp4`, `mxfp4_fp8`, `fp4`, `fp8`, `fp8_channel`, `fp8_block`, `w8a8_fp8`, `w4a4_mxfp4` |
| `zhenwu_810e` | Zhenwu 810E (`OAM-810E`) | `bf16`, `int8`, `w8a8_int8`, `w4a8_int8`, `mxfp4_w4a16`, `int4_w4a16` |

- `bf16` is supported across all Zhenwu hardware families and is permitted for smaller
  or moderate-sized models that fit cleanly in `bf16` (for example, `Qwen/Qwen3.8-27B`).
  Omitting `hardware:` on a `bf16` variant keeps it portable across both `zhenwu_m890`
  and `zhenwu_810e` (both hardware targets are expanded in `validate --all` and listed
  in the catalog even without `hardware_overrides`); set `hardware:` on the variant or
  preset when pinning to a specific chip family.
- For large flagship models (100B+ / MoE), prefer native quantized precisions
  (`mxfp4`/`fp8` on `zhenwu_m890`, `int8` on `zhenwu_810e`) for serving and performance
  presets.
- Zhenwu 810E `mxfp4_w4a16` variants serve the model's native `mxfp4` checkpoint: they
  share top-level `assets`/`hf_model_id` with the `mxfp4` variants (via
  `allow_shared_fields: [assets, hf_model_id, ...]`) and select the W4A16 DeepGEMM path
  with `SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16=1`. `int4_w4a16` variants instead use a
  distinct INT4-W4A16 checkpoint (`requires_assets_map: true` when the checkpoint is not
  publicly published) and do not set `SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16`. Multi-node
  810E jobs reserve whole 16-device hosts in the same segment.
- A variant backed by a local-only quantized checkpoint that is not published yet (for
  example, Kimi-K3 INT4-W4A16) must set `requires_assets_map: true`. Runtime
  `resolve_recipe` then fails with a clear error unless every effective asset name is
  provided through `--assets-map`; static catalog expansion still resolves without a map.
- A single model recipe YAML can host `bf16` and multiple quantized variants across both
  hardware families. For multi-variant recipes, every non-default variant must explicitly
  declare distinct `assets`, `hf_model_id`, and `served_name` matching
  effective runtime resolution (including `--assets-map`) without colliding with `default`,
  top-level `ppu`, or any sibling variant unless explicitly opted in via `allow_shared_fields`
  so each checkpoint resolves cleanly without duplicating recipe files.
- Use `pd_only: true` for variants with only `pd_prefill` and `pd_decode` roles.
  The catalog omits the standalone entry and the launcher requires a role.
- Standalone `multi_node` layouts support 8 or 16 devices per node.
- Every preset must match at least one compatible variant by hardware (and optional
  `variants:` allowlist). Cross-binding a `zhenwu_m890` preset/policy to an `int8`
  variant or a `zhenwu_810e` preset/policy to an `mxfp4`/`fp8` variant is rejected.

## 4. Standard Preset Slot Vocabulary & Topology Placeholders

Use the canonical four-scenario preset vocabulary below so serving layouts stay uniform
across models and frameworks:

| Slot | Topology `kind` | Purpose | Required SGLang Flags & Placeholders |
| --- | --- | --- | --- |
| `prefill` | `single_node` (`nodes: 1`) | Prefill-optimized single-node layout (e.g., `spec_decoding: false`, `--disable-prefill-cuda-graph`) | None (placeholders, multi-node flags, and `--disaggregation-*` flags forbidden) |
| `decode` | `single_node` (`nodes: 1`) | Decode-optimized single-node layout (e.g., TP8 with NEXTN / speculative decoding enabled) | None (placeholders, multi-node flags, and `--disaggregation-*` flags forbidden) |
| `decode_ep` | `multi_node_ep` (`nodes >= 2`) | Multi-node Attention-DP + Expert-Parallel decode layout (e.g., 4-node `--tp-size 32 --attn-dp-size 32 --moe-a2a-backend deepep`) | Must enable expert parallelism (`--ep-size > 1` or `--moe-a2a-backend != 'none'`), match full topology capacity (`DP * TP * PP == nodes * devices_per_node` with `--dp-size 1`, valid per-node TP/PP rank ranges within `devices_per_node`, `--ep-size * --moe-dp-size == --tp-size` when `--ep-size > 1` and `--moe-dp-size > 1`, and compatible PP/speculation flags), and wire `--nnodes <nodes>`, `--node-rank "{node_rank}"`, and `--dist-init-addr "{master_addr}:{master_port}"` |
| `pd_prefill` + `pd_decode` | `pd_disagg` (paired roles `prefill` + `decode`) | Disaggregated prefill/decode server pair behind `sglang_router.launch_router --pd-disaggregation` | Must be declared as a pair resolving to identical `(variant, hardware)` targets, compatible rank-mapping geometry (`pd_decode` `--attn-cp-size == 1`, `pd_decode` `--pp-size` equal to `pd_prefill` `--pp-size` or `1`, integer-multiple attention TP sizes with exact equality under `--enable-kv-cache-sharding`, and per-role `prefill_complete` eligibility when enabled), and matching wire settings (`--disaggregation-transfer-backend`, `--disaggregation-decode-allocation-policy`, `MOONCAKE_PROTOCOL`, effective model-normalized `--page-size`, `--kv-cache-dtype` when set on both roles, and `--dsv4-attn-backend` / `SGLANG_DSV4_KV_LAYOUT`) with `--disaggregation-mode prefill` / `decode` (`fake` transfer backend is decode-only); for `mooncake` (default), wire `{kv_ip}` via `SGLANG_HOST_IP`, `{ib_devices}` via `--disaggregation-ib-device` (either `"{ib_devices}"` or a per-GPU JSON map covering the launched visible GPU IDs), and `{kv_port}` via `--disaggregation-bootstrap-port` on `pd_prefill` (`pd_decode` receives prefill bootstrap endpoints per request from `sglang_router` and must not set `{kv_port}`). Sub-node splits (such as 4P + 4D on an 8-card node) set `devices_per_node: 4` on each role |

Specialized single-node slots already in use by existing recipes (`dp_ep_low_latency`,
`prefill_long`, `eval_longctx`, `decode_nographs`, `tp8`) remain accepted
for compatibility; prefer the canonical four-scenario vocabulary above for new models
and migrations.

### Placeholder Validation Contract

Supported topology placeholders are `{master_addr}`, `{master_port}`, `{node_rank}`,
`{kv_ip}`, `{kv_port}`, and `{ib_devices}`. During `validate --all`, `ppu_recipe.py`
expands 100% of compatible `variant x preset` combinations, substitutes safe typed
loopback/dummy values (`localhost` loopback, `29500`, `0`, `8998`, `rdma0`), and
validates CLI syntax, JSON objects, environment allowlists, SGLang world size
(`DP x TP x PP` with `--attn-dp-size` / `--attn-cp-size` / `--ep-size` divisibility
inside `--tp-size`), multi-node `host:port` rendezvous addresses, Mooncake
disaggregation wiring, and public redaction rules.

## 5. Three-Tier CI Gate Admission Rules

Adding a variant or preset to a recipe does **not** automatically allocate hardware CI
runners. Promotion follows three tiers:

1. **Tier 1 — Static Expansion & Catalog (Mandatory, 100% coverage)**
   Every compatible `variant x preset` must pass `ppu_recipe.py validate --all`, pass
   real `ServerArgs` argparse checks in candidate runtime verification, and appear
   automatically in the `ppu-recipe-matrix` artifact under
   `## Registered Serving Presets (Benchmark & Disagg Catalog)`.
2. **Tier 2 — PR `fast_sanity` (Selective single-node Zhenwu M890 / 810E execution)**
   Create or update a `test/ppu/policy/models/<slug>.yaml` `fast_sanity` entry only
   when **both** conditions hold:
   - Hardware is `zhenwu_m890` (`topology.kind == "single_node"`, `nodes == 1`, width in
     `{1, 2, 4, 8}`) or `zhenwu_810e` (`topology.kind == "single_node"`, `nodes == 1`,
     width in `{1, 2, 4, 8, 16}`), and the target `hf_model_id` snapshot is confirmed
     present in the runner offline HF cache; and
   - The preset covers a distinct operator, parallelism, or feature execution path.
   The single-node CI selector (`scripts/ci/ppu/recipe_select.py`) automatically skips
   `nodes > 1`, `pd_disagg`, and oversized policies exceeding the per-board runner
   limit (`8` on `zhenwu_m890`, `16` on `zhenwu_810e`), while failing fast if any
   unrunnable slug is explicitly requested in `--model-filter`. Because the shared
   `OAM-810E` pool has only two machines, general PRs run at most three `pr_default: true`
   representative `zhenwu_810e` `fast_sanity` policies (covering `W8A8 MoE`, `W4A8`, and
   `BF16`), while PRs that modify a model's recipe, policy, or golden automatically expand
   that model's `zhenwu_810e` `fast_sanity` job (`pr_default: false`). Multi-node
   and PD deployments use the Nightly tiers below.
3. **Tier 3 - Nightly coverage**
   - Use a separate `scope: nightly` policy per workload. For standalone
     serving set `tiers.model_sanity.benchmark` to `prefill` or `decode`.
     Both use full, real weights, uncached random text and the selected
     recipe. Set the device count and workload to match the source report.
   - Prefill measures total tokens per second per PPU with one output token.
     Decode measures generated tokens per second per PPU, then runs the
     full GSM8K dataset on the same server. If a preset supports both
     workloads, give each one its own policy.
   - Use `e2e_perf` with `gsm8k: true` for each PD deployment. Run both
     measurements through the router. The individual PD role commands
     do not need separate standalone tests.
   - Follow the [Golden measurement guide](policy/GOLDENS.md) when a
     compatible reference is unavailable.

## 6. Reference Exemplar & Local Verification

Use [`test/ppu/recipes/zai-org/GLM-5.3.yaml`](recipes/zai-org/GLM-5.3.yaml) together
with [`test/ppu/policy/models/glm-5.3.yaml`](policy/models/glm-5.3.yaml) as the #0
full-scenario reference exemplar.

Run these commands from the repository root before opening or updating a PR:

```bash
# 1. Validate all recipes, policies, datasets, and 100% variant x preset expansions
python3 -B scripts/ci/ppu/ppu_recipe.py validate --all --sglang-parser skip

# 2. Validate against the real SGLang ServerArgs parser (inside an SGLang runtime)
python3 -B scripts/ci/ppu/ppu_recipe.py validate --all --require-sglang-parser

# 3. Verify that CI can render the matrix without writing a file
python3 -B scripts/ci/ppu/ppu_recipe.py render-matrix --check

# 4. Preview base -> head Resolved Command Diff (posted automatically on PRs)
python3 -B scripts/ci/ppu/ppu_recipe.py diff --base-ref origin/yuhe/v1.0.0

# 5. Run CPU unit tests covering recipes, selector, and workflows
python3 -B -m unittest discover -s scripts/ci/ppu -p 'test_recipe*.py'
node --test scripts/ci/ppu/test_ppu_approval.cjs
```

Before requesting review, complete the 3-item **Model Recipe Sign-off** checklist
in [`.github/pull_request_template.md`](../../.github/pull_request_template.md) and
review the `Resolved Command Diff` step summary posted by CI.
