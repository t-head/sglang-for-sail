# Scheduler-local Decode benchmark

Run this explicit offline entry point on a dedicated generation engine. Formal
requests, prefix warm-up and result consumption stay in each attention DP
Scheduler; they do not use HTTP, TokenizerManager or the detokenizer. Sampling
and Top-K logprob computation remain enabled.

## One engine, multiple batches

```bash
python -m sglang.benchmark.scheduler_decode \
  --run-dir "$BENCH_RUN_DIR" \
  --control-address "$BENCH_LEADER_HOST:$BENCH_CONTROL_PORT" \
  --control-session "$BENCH_CONTROL_SESSION" \
  --batch-per-rank 8 16 32 64 128 256 \
  --warmup-steps 110 --measure-steps 60 \
  --temperature 0.3 --top-p 0.95 --top-k 1024 --top-logprobs 5 \
  --seed 0 --tau 3.25 \
  -- \
  --model-path "$MODEL_DIR" --tp-size 4 --attn-dp-size 4 --ep-size 4 \
  --enable-dp-lm-head --decode-log-interval 1 \
  --cuda-graph-max-bs-decode 256 --cuda-graph-bs-decode 8 16 32 64 128 256
```

Add the model/backend and speculative-decoding engine options after `--`.
Use attention TP=1, CP=1, PP=1, radix cache, tokenizer initialization and enough
KV capacity for the largest batch. Choose a prefix length aligned to the cache
page size. The runner does not change graph dispatch, routing, sampling or the
engine's simulated acceptance length; `--tau` only normalizes reported throughput.

For multiple nodes, run the command on every node with the usual `--nnodes`,
`--node-rank` and `--dist-init-addr` engine options. Use the same benchmark
workload, control address and session on all nodes. Generate a fresh session
once with `python -c 'import uuid; print(uuid.uuid4().hex)'` and distribute it to
the participating nodes. The control endpoint is a separate TCP port on the
leader, reachable only by the trusted benchmark participants; it is not a
public service and does not provide TLS.

Each node creates its own private, previously nonexistent `--run-dir`, which
may reside on local NVMe. Paths may differ between nodes. Commands and rank
events travel over TCP; output files are audit artifacts, not synchronization
markers. The handshake rejects mismatched sessions and workload options.
The leader archives all rank events; other nodes retain their local ranks.
An unavailable or failed rank prevents advancing to the next batch.

## Input and measurement

The input generator follows the cached-prefix text workload in
[DeepInfer's benchmark](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py):
exclude added tokens, draw one CPU token sequence with seed
`seed + attention_dp_rank`, and reuse that sequence within the rank. Each batch
reuses only the warmed prefix; formal requests skip radix-cache insertion so a
sibling or later batch cannot acquire extra suffix hits. Sampling RNG is reset
after the previous batch drains and the two prefix probes finish.

Every batch independently warms, fills, measures and drains. `result.json`
separates submission-to-full-batch time, the subsequent measurement gate, and
the mean rank-local steady-state step interval. Every rank drops the interval
crossing the measurement gate and records `--measure-steps` new full-batch steps.
GC overlap and slow rank-step counts are reported separately.

A sweep writes one result under each `b<size>/` and an ordered `batches`
summary at the root. A single timing batch retains the flat layout.
`input-manifest.json` records per-rank seeds, vocabulary and prompt digests;
the aggregate `input_sha256` is included in each result. Pass that digest as
`--expected-input-sha256` to verify a later comparison uses the same inputs.

## Capture traces without reloading

Add `--trace-batches 32 64` to capture those measured sizes after all unprofiled
timing windows finish. Each capture reuses the same rank inputs and sampling
settings, performs its own warm-up, and checks the input manifest. All ranks
arm the same future forward counter over the control channel. The default is
three steps; `--trace-steps` and `--profile-lead-steps` control the capture length
and arming lead. A missed target or missing/empty rank trace fails the capture.

Traces are node-local under `--trace-dir` (default: `RUN_DIR/traces`), with
separate subdirectories per capture. The leader writes `profile-target.json`
and `profile-manifest.json`; it does not transfer trace payloads. Use
`--profile-only` instead of `--trace-batches` for a capture-only run.

Add `--keep-engine` to leave the drained engine resident after its stages.
Once `resident-ready` appears on the leader, atomically publish a JSON file
such as `{"batch": 128}` into its `resident-requests/` directory. Only batches
listed at launch are accepted. Requests run serially, each in a new capture
directory, and become `.done` after every rank drains. Creating
`release-engine` in the leader's run directory requests graceful shutdown.
These operator files are leader-local; followers need no shared filesystem.
