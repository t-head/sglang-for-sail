// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const {test} = require("node:test");
const refresh = require("./ppu_refresh.cjs");

function fixture(action = "in_progress") {
  const repo = {owner: "t-head", repo: "sglang-for-sail"};
  const pr = {
    number: 81, state: "open", draft: false, base: {ref: "release/v1.0.0"},
    head: {ref: "topic", repo: {id: 123}, sha: "a".repeat(40)},
  };
  const source = {
    id: 10, workflow_id: 42, event: "pull_request_target", path: ".github/workflows/pr-test-ppu.yml",
    display_title: "PPU CI for PR #81", status: action, run_attempt: 2,
    run_started_at: "2026-12-31T03:00:00Z", head_repository: {id: 123}, head_branch: "topic", head_sha: pr.head.sha,
  };
  const checks = {...source, id: 13, display_title: "PPU checks for PR #81",
    status: "completed", run_attempt: 1, run_started_at: "2026-12-31T02:00:00Z"};
  const runs = [source, {...checks, id: 11}, checks, {...checks, id: 14, display_title: "PPU checks for PR #82"}];
  const context = {repo, eventName: "workflow_run", payload: {action, workflow_run: structuredClone(source)}};
  const reads = new Map([source, checks].map(run => [run.id, structuredClone(run)]));
  const restarts = [];
  const steps = [];
  const actions = {
    listWorkflowRuns: assert.fail,
    listJobsForWorkflowRunAttempt: () => assert.fail(),
    getWorkflowRun: async ({run_id}) => ({data: reads.get(run_id)}),
    reRunWorkflow: async args => restarts.push(args),
  };
  const github = {
    rest: {actions, pulls: {get: async args => {
      assert.deepEqual(args, {...repo, pull_number: 81});
      return {data: pr};
    }}},
    paginate: async (route, args) => {
      if (route === actions.listJobsForWorkflowRunAttempt) {
        assert.equal(args.run_id, checks.id);
        assert.equal(args.attempt_number, reads.get(checks.id).run_attempt);
        return [{name: "pr-test-ppu-finish", steps}];
      }
      assert.equal(route, actions.listWorkflowRuns);
      assert.equal(args.workflow_id, "pr-test-ppu.yml");
      return runs;
    },
  };
  return {github, context, pr, source, checks, reads, runs, restarts, steps};
}

test("a rerun refreshes only the newest later metadata run, with completion as a fallback", async () => {
  for (const action of ["in_progress", "completed"]) {
    const f = fixture(action);
    await refresh(f);
    assert.deepEqual(f.restarts, [{...f.context.repo, run_id: f.checks.id}]);
    f.context.payload.action = f.reads.get(f.source.id).status = "completed";
    Object.assign(f.checks, {run_attempt: 2, run_started_at: "2026-12-31T03:01:00Z"});
    f.reads.set(f.checks.id, {...f.checks});
    await refresh(f);
    assert.equal(f.restarts.length, 1);
  }
});

test("a failed retry during final review supersedes the previous success when metadata completes", async () => {
  const f = fixture("completed");
  const current = f.reads.get(f.source.id);
  const metadata = f.reads.get(f.checks.id);
  f.steps.push({name: "Verified PPU source / 10 / 2", conclusion: "success"});
  f.checks.status = metadata.status = "in_progress";
  // Keep the list responses stale while the individual run APIs advance.
  current.run_attempt = 3;
  for (const action of ["in_progress", "completed"]) {
    current.status = action;
    current.conclusion = action === "completed" ? "failure" : null;
    f.context.payload = {action, workflow_run: {...current}};
    await refresh(f);
    assert.deepEqual(f.restarts, []);
  }
  metadata.status = "completed";
  metadata.conclusion = "success";
  f.context.payload = {action: "completed", workflow_run: {...metadata}};
  await refresh(f);
  assert.deepEqual(f.restarts, [{...f.context.repo, run_id: metadata.id}]);

  // The refreshed check saw attempt 3's failure. Neither its own completion
  // nor a late delivery of the previous completion may start another retry.
  metadata.run_attempt++;
  metadata.conclusion = "failure";
  await refresh(f);
  f.steps[0] = {name: "Verified PPU source / 10 / 3", conclusion: "skipped"};
  f.context.payload.workflow_run = {...metadata};
  await refresh(f);
  assert.equal(f.restarts.length, 1);
});

test("the verified attempt takes precedence over overlapping or equal start times", async () => {
  for (const [marker, expected] of [["10 / 1", 1], ["10 / 2", 0], ["9 / 1", 0]]) {
    const f = fixture("completed");
    if (expected) f.reads.get(f.checks.id).run_started_at = f.source.run_started_at;
    f.steps.push({name: "Verified PPU source / " + marker});
    await refresh(f);
    assert.equal(f.restarts.length, expected);
  }
});

test("ignore original dispatches, active metadata, other workflows, PRs, heads and stale suites", async () => {
  for (const change of [
    f => { f.context.payload.workflow_run.run_attempt = 1; },
    f => { f.context.payload.workflow_run = {...f.checks, run_attempt: 2}; },
    f => { f.context.payload.workflow_run.event = "workflow_dispatch"; },
    f => { f.context.payload.workflow_run.path = ".github/workflows/other.yml"; },
    f => { f.context.repo.owner = "fork"; },
    f => { f.pr.state = "closed"; },
    f => { f.pr.draft = true; },
    f => { f.pr.base.ref = "main"; },
    f => { f.pr.head.repo.id++; },
    f => { f.pr.head.ref = "another"; },
    f => { f.pr.head.sha = "b".repeat(40); },
    f => { f.runs.push({...f.source, id: 12}); },
    f => { f.runs.push({...f.checks, id: 15, status: "queued"}); },
    f => { f.runs.splice(1, 2, {...f.checks, id: 9}); },
    f => { f.runs.splice(1, 2, {...f.checks, display_title: "PPU Performance for PR #81"}); },
  ]) {
    const f = fixture();
    change(f);
    await refresh(f);
    assert.deepEqual(f.restarts, [], String(change));
  }
});

test("stale events, cached workflow lists and a concurrent push cannot restart a run", async () => {
  for (const change of [
    f => { f.reads.get(10).run_attempt++; },
    f => { f.reads.get(10).status = "completed"; },
    f => { f.reads.get(10).run_started_at = null; },
    f => { f.reads.get(13).status = "in_progress"; },
    f => { f.reads.get(13).run_attempt++; },
    f => { f.reads.get(13).display_title = f.source.display_title; },
    f => { f.reads.get(13).workflow_id++; },
    f => { f.reads.get(13).run_started_at = f.source.run_started_at; },
    f => { f.github.paginate = async () => { f.pr.head.sha = "b".repeat(40); return f.runs; }; },
  ]) {
    const f = fixture();
    change(f);
    await refresh(f);
    assert.deepEqual(f.restarts, [], String(change));
  }
});
