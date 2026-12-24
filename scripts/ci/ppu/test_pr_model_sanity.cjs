// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const {test} = require("node:test");
const approval = require("./ppu_approval.cjs");
const {requireModelSanity, waitForMultinode} = require("./pr_model_sanity.cjs");

const sha = "a".repeat(40);
const single = {model: "deepseek-v4-flash-tp8", board: "ZW-M890P", nnodes: 1, ppu_count: 8};
const other = {model: "glm-5.3-flash-810e-w8a8", board: "OAM-810E", nnodes: 1, ppu_count: 8};
const multi = {model: "qwen3.8-2.4t-mxfp4", board: "ZW-M890P", nnodes: 2, ppu_count: 8};

function passed(row) {
  const topology = row.nnodes === 1 ? "" : ", 2x8";
  return {
    name: `release-v100 / ppu-model-sanity / Model Sanity (${row.model}${topology})`,
    status: "completed", conclusion: "success", started_at: "2026-12-15T10:01:00Z",
    steps: ["Fetch exact candidate bundle", "Upload checked public evidence"].map(
      name => ({name, conclusion: "success"})),
  };
}

function fixture(rows, attempts = [rows.map(passed)]) {
  process.env.GITHUB_RUN_ATTEMPT = String(attempts.length);
  return {
    context: {payload: {pull_request: {head: {sha}}}, runId: 7},
    core: {info() {}, notice() {}},
    github: {
      rest: {actions: {}},
      paginate: async (_, request) => {
        assert.equal(request.run_id, 7);
        const jobs = attempts[request.attempt_number - 1];
        const plan = {name: "release-v100 / ppu-model-sanity / plan",
          completed_at: "2026-12-15T10:00:00Z", conclusion: "success"};
        return request.attempt_number === 1 ? [plan, ...jobs] : jobs;
      },
    },
    selection: {result: "success", outputs: {
      source: sha, count: String(rows.length), matrix: JSON.stringify(rows),
      filter: rows.map(row => row.model).join(","),
    }},
    execution: rows.length ? {result: "success", outputs: {"sanity-result": "success"}} : {result: "skipped"},
  };
}

test("only a valid empty plan can skip execution", async () => {
  const args = fixture([]);
  await requireModelSanity(args);
  delete args.selection.outputs.filter; // GitHub omits empty job outputs.
  await requireModelSanity(args);
  args.execution.result = "success";
  await assert.rejects(requireModelSanity(args));
  for (const change of [{count: ""}, {source: "b".repeat(40)}, {filter: "extra"}, {matrix: ""}]) {
    const bad = fixture([]);
    Object.assign(bad.selection.outputs, change);
    await assert.rejects(requireModelSanity(bad));
  }
});

test("selection errors, skipped jobs and missing or failed suite results block merge", async () => {
  for (const result of ["cancelled", "failure", "skipped", "timed_out", ""]) {
    for (const key of ["selection", "execution"]) {
      const args = fixture([single]);
      args[key].result = result;
      await assert.rejects(requireModelSanity(args));
    }
    const args = fixture([single]);
    args.execution.outputs["sanity-result"] = result;
    await assert.rejects(requireModelSanity(args));
  }
  await assert.rejects(requireModelSanity(fixture([single, single])));
});

test("both hardware pools and approved multi-node cases require individual evidence", async t => {
  t.mock.method(approval, "resolve", async ({label, ref}) => ({
    approved: label === "run-ci-ppu-multinode" && ref === sha, sha,
  }));
  await requireModelSanity(fixture([single, other, multi]));
  const success = passed(single);
  for (const bad of [
    {...success, name: success.name.replace("ppu-model-sanity", "ppu-fast-sanity")},
    {...success, status: "in_progress"}, {...success, conclusion: "failure"},
    {...success, steps: success.steps.slice(1)}, {...success, steps: success.steps.slice(0, 1)},
  ]) {
    await assert.rejects(requireModelSanity(fixture([single, other], [[bad, passed(other)]])));
  }
  await assert.rejects(requireModelSanity(fixture([single, multi], [[success]])));
});

test("latest execution wins on a failed-job retry of this run", async () => {
  const ok = passed(other);
  const fail = {...ok, conclusion: "failure"};
  await requireModelSanity(fixture([single, other], [[passed(single), fail], [ok]]));
  await assert.rejects(requireModelSanity(fixture([single, other], [[passed(single), ok], [fail]])));
  const newPlan = {name: "release-v100 / ppu-model-sanity / plan",
    completed_at: "2026-12-15T11:00:00Z", conclusion: "success"};
  await assert.rejects(requireModelSanity(fixture([single], [[passed(single)], [newPlan]])));
});

test("late multi-node approval resumes the same plan and revocation blocks completion", async t => {
  let approved = false;
  t.mock.method(approval, "resolve", async ({label}) => ({approved: label === "run-ci-ppu" || approved, sha}));
  const args = fixture([multi]);
  await waitForMultinode(args, async () => { approved = true; });
  await requireModelSanity(args);
  approved = false;
  await assert.rejects(requireModelSanity(args), /approval changed/);
  await assert.rejects(waitForMultinode(args, async () => {}), /Missing run-ci-ppu-multinode/);
});

test("a stale head cannot authorize multi-node execution", async t => {
  t.mock.method(approval, "resolve", async () => ({approved: true, sha: "b".repeat(40)}));
  await assert.rejects(waitForMultinode(fixture([multi])), /head or PPU approval/);
});
