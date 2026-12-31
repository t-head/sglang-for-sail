// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {test} = require("node:test");
const approved = require("./ppu_approval.cjs");
const handlePpuCommand = require("../../../.github/scripts/ppu-slash-command.cjs");
const {guardAttempt} = require("../../../.github/actions/ppu-rerun-cooldown/cooldown.cjs");
const requireFastSanity = require("./ppu_pr_result.cjs");
const recovery = require("./ppu_review_recovery.cjs");
const reuse = require("./ppu_reuse.cjs");
const {buildBody} = require("../../../.github/scripts/pr-check-comment.cjs");

const ROOT = path.resolve(__dirname, "../../..");

const head = "a".repeat(40);
const other = "b".repeat(40);
const v100Sha = "c".repeat(40);
const base = "release/v0.5.23";

function expectedPrApproval(targetBranch, label) {
  const expected = {approved: true, sha: head, targetBranch};
  if (label === "run-ci-ppu" || label === "run-ci-ppu-e2e-perf") expected.pushId = "101";
  return expected;
}

function fixture(label = "run-ci-ppu") {
  const repo = {owner: "t-head", repo: "sglang-for-sail", defaultBranch: "main"};
  const pr = {
    number: 268, state: "open", draft: false, base: {ref: base},
    head: {sha: head, ref: "feature/topic", repo: {id: 123, owner: {login: repo.owner}, name: repo.repo}},
    labels: [{name: label}],
  };
  const context = {
    repo: {owner: repo.owner, repo: repo.repo},
    eventName: "pull_request_target", actor: "github-actions[bot]",
    ref: "refs/heads/" + base, sha: other,
    payload: {action: "synchronize", repository: {id: 123}, pull_request: structuredClone(pr)},
  };
  const timeline = [{
    event: "labeled", label: {name: label}, actor: {login: "maintainer"},
    created_at: "2026-11-20T10:01:00Z",
  }];
  const comments = [];
  const change = {id: 101, after: head, ref: "refs/heads/feature/topic", timestamp: "2026-11-20T10:00:00Z"};
  const branchActivity = {
    "refs/heads/sail_ci_cd": {after: other, ref: "refs/heads/sail_ci_cd", actor: {login: "maintainer"}},
    "refs/heads/yuhe/v1.0.0": {after: v100Sha, ref: "refs/heads/yuhe/v1.0.0", actor: {login: "maintainer"}},
  };
  const github = {
    graphql: async (_, {id}) => {
      const comment = comments.find(item => item.node_id === id);
      return {node: comment && {
        lastEditedAt: comment.lastEditedAt ?? null, body: comment.body, author: comment.user,
      }};
    },
    rest: {
      pulls: {get: async () => ({data: pr})},
      issues: {listEventsForTimeline: Symbol("timeline"), listComments: Symbol("comments")},
      repos: {
        get: async () => ({data: {default_branch: repo.defaultBranch}}),
        getCollaboratorPermissionLevel: async ({username}) => ({
          data: {permission: username === "maintainer" ? "maintain" : "triage"},
        }),
        getBranch: async ({branch}) => ({
          data: {
            name: branch,
            protected: [base, "release/v1.0.0", "sail/v1.0.1"].includes(branch),
            commit: {sha: branch === "release/v1.0.0" ? v100Sha : head},
          },
        }),
        listBranches: Symbol("listBranches"),
      },
    },
    paginate: async (route, args) => {
      if (route === github.rest.issues.listComments) return [...comments];
      if (route === github.rest.repos.listBranches) {
        assert.deepEqual(args, {owner: repo.owner, repo: repo.repo, protected: true, per_page: 100});
        return [
          {name: "main", protected: true, commit: {sha: other}},
          {name: base, protected: true, commit: {sha: head}},
          {name: "release/v1.0.0", protected: true, commit: {sha: v100Sha}},
        ];
      }
      assert.equal(route, github.rest.issues.listEventsForTimeline);
      assert.deepEqual(args, {owner: repo.owner, repo: repo.repo, issue_number: 268, per_page: 100});
      return timeline;
    },
    request: async (route, args) => {
      assert.equal(route, "GET /repos/{owner}/{repo}/activity");
      if (args.owner === repo.owner && args.repo === repo.repo && branchActivity[args.ref]) {
        return {data: [branchActivity[args.ref]]};
      }
      assert.deepEqual(args, {
        owner: repo.owner, repo: repo.repo, ref: "refs/heads/feature/topic",
        direction: "desc", per_page: 1,
      });
      return {data: [change]};
    },
  };
  return {github, context, label, pr, timeline, change, repo, branchActivity, comments};
}

function recoveryFixture(branch = "release/v1.0.0", perf = false) {
  const f = fixture(perf ? "run-ci-ppu-e2e-perf" : "run-ci-ppu");
  const {github, pr} = f;
  pr.base.ref = branch;
  const run = {
    id: 81, run_attempt: 2, status: "completed", conclusion: "failure",
    path: ".github/workflows/pr-test-ppu.yml", event: "pull_request_target",
    created_at: new Date().toISOString(), head_sha: head, head_repository: pr.head.repo,
    head_branch: pr.head.ref, display_title: perf ? "PPU Performance for PR #268" : "PPU CI for PR #268",
  };
  const runs = [run, {...run, id: 82, display_title: "PPU CI for PR #269"}];
  const marker = {name: `Copilot timeout / ${branch} / 101 / 2`, conclusion: "success"};
  const jobs = [
    {name: "copilot-review-gate", conclusion: "failure"},
    {name: perf ? "pr-test-ppu-e2e-perf-finish" : "pr-test-ppu-finish", conclusion: "failure", steps: [marker]},
  ];
  const artifact = {workflow_run: {id: 81, head_sha: head, head_branch: pr.head.ref, head_repository_id: 123}};
  const restarts = [];
  github.rest.actions = {
    listArtifactsForRepo: Symbol("artifacts"), listWorkflowRuns: Symbol("runs"),
    listJobsForWorkflowRunAttempt: Symbol("attempt"),
    getWorkflowRun: async () => ({data: run}),
    reRunWorkflow: async ({run_id}) => {
      restarts.push(run_id);
      run.status = "queued";
      run.run_attempt++;
    },
  };
  github.rest.pulls.list = Symbol("pulls");
  const paginate = github.paginate;
  github.paginate = async (route, args) => {
    if (route === github.rest.actions.listArtifactsForRepo) {
      assert.equal(args.name, "ppu-review-timeout");
      return [artifact, artifact];
    }
    if (route === github.rest.pulls.list) return [pr];
    if (route === github.rest.actions.listWorkflowRuns) return runs;
    if (route === github.rest.actions.listJobsForWorkflowRunAttempt) {
      assert.equal(args.run_id, run.id);
      assert.equal(args.attempt_number, run.run_attempt);
      return jobs;
    }
    return paginate(route, args);
  };
  return {...f, run, runs, marker, jobs, artifact, restarts, core: {warning: assert.fail}};
}

test("Copilot silence can be accepted only for the original, still approved push", async () => {
  for (const [branch, perf] of [[base, false], ["release/v1.0.0", false], ["sail/v1.0.1", true]]) {
    const f = recoveryFixture(branch, perf);
    f.context.payload.pull_request = structuredClone(f.pr);
    f.context.payload.label = {name: f.label};
    const gate = {result: "success", outputs: {approved: "true", sha: head, push_id: "101", target_branch: branch}};
    assert.equal(await recovery.acceptNoResponse({...f, gate}), head);
    f.change.id++;
    await assert.rejects(recovery.acceptNoResponse({...f, gate}), /approval changed/);
    f.change.id--;
    f.pr.labels = [];
    await assert.rejects(recovery.acceptNoResponse({...f, gate}), /approval changed/);
  }
});

test("a missing review never waives a denied, stale or unsupported PPU gate", async () => {
  for (const change of [
    gate => { gate.result = "skipped"; },
    gate => { gate.outputs.approved = "false"; },
    gate => { gate.outputs.sha = other; },
    gate => { gate.outputs.push_id = ""; },
    (gate, f) => { f.context.payload.label = {name: "run-ci-ppu-e2e-perf"}; },
    (gate, f) => { f.timeline[0].actor.login = "unauthorized"; },
    (gate, f) => { f.pr.draft = true; },
    (gate, f) => { f.pr.head.sha = other; },
  ]) {
    const f = recoveryFixture(base);
    const gate = {result: "success", outputs: {approved: "true", sha: head, push_id: "101", target_branch: base}};
    change(gate, f);
    await assert.rejects(recovery.acceptNoResponse({...f, gate}), /approval/);
  }
});

function metadataFixture(action = "edited", branch = "sail/v1.0.1", perf = false) {
  const f = recoveryFixture(branch, perf);
  const event = f.context.payload;
  event.action = action;
  if (action === "edited") event.changes = {title: {from: "Old title"}};
  else event.label = {name: "documentation"};
  if (action === "labeled") f.pr.labels.push(event.label);
  event.pull_request = structuredClone(f.pr);
  return {...f, gate: {result: "skipped", outputs: {}}};
}

function reuseFixture(action = "edited", branch = "release/v1.0.0") {
  const f = metadataFixture(action, branch);
  const {context, run, runs, jobs, marker, github} = f;
  context.runId = 84;
  Object.assign(run, {
    run_number: 6472, conclusion: "success", html_url: "https://github.com/t-head/sglang-for-sail/actions/runs/81",
  });
  // The newer suite from an earlier edit must never serve as evidence.
  runs.push({...run, id: 83, run_number: 6473, display_title: "PPU checks for PR #268"});
  github.rest.actions.getWorkflowRun = async ({run_id}) => {
    assert.equal(run_id, run.id);
    return {data: {...run}};
  };
  marker.conclusion = "skipped";
  const lane = {name: "Require lane results for the approved PR head", conclusion: "success"};
  const reviewCheck = {
    name: "Recheck blocking threads and Model Sanity coverage before reporting success", conclusion: "success",
    started_at: "2026-12-01T00:00:05Z",
  };
  const docs = {name: "SKIP PPU tests for documentation-only changes", conclusion: "skipped"};
  Object.assign(jobs[0], {status: "completed", conclusion: "success", run_attempt: 2,
    started_at: "2026-12-01T00:00:01Z", completed_at: "2026-12-01T00:00:02Z"});
  const finish = Object.assign(jobs[1], {
    id: 200, run_id: run.id, run_attempt: run.run_attempt, head_sha: head, status: "completed",
    started_at: "2026-12-01T00:00:03Z", completed_at: "2026-12-01T00:00:06Z",
    conclusion: "success", steps: [docs, marker, lane, reviewCheck],
  });
  const plan = branch === base ? fastSanityFixture(branch) : selectedFixture(branch);
  const selection = plan.needs["plan-model-sanity"]?.outputs;
  const selected = plan.rows?.map(row => row.model) || [];
  if (selection) selection.advice_catalog = JSON.stringify([...selected, "model-extra"]);
  const history = new Map([[1, plan.jobs], [2, jobs]]);
  const paginate = github.paginate;
  github.paginate = async (route, args) => {
    if (route !== github.rest.actions.listJobsForWorkflowRunAttempt) return paginate(route, args);
    assert.equal(args.run_id, run.id);
    return history.get(args.attempt_number);
  };
  const request = github.request;
  const logs = [];
  github.request = async (route, args) => {
    if (!route.endsWith("/logs")) return request(route, args);
    logs.push(args.job_id);
    const timestamp = "2026-12-01T00:00:03.1234567Z";
    const needs = JSON.stringify(plan.needs, null, 2);
    const attempt = args.job_id === 100 ? 1 : 2;
    return {data: Buffer.from(`${timestamp}   PPU_NEEDS: ${needs}\n${timestamp}   PPU_RUN_ATTEMPT: ${attempt}\n`)};
  };
  const outputs = {};
  const core = {info() {}, notice() {}, setOutput(key, value) { outputs[key] = value; }};
  return {...f, finish, lane, reviewCheck, docs, review: "success", core, outputs,
    plan, history, selection, selected, logs, wait: assert.fail, git: assert.fail};
}

test("PR edits and unrelated label changes reuse the latest real PPU finish without dispatch", async () => {
  for (const [action, branch] of [["edited", "release/v1.0.0"], ["labeled", base], ["unlabeled", "sail/v1.0.1"]]) {
    const f = reuseFixture(action, branch);
    await reuse(f);
    assert.deepEqual(f.outputs, {run_id: 81, attempt: 2});
    assert.deepEqual(f.restarts, []);
  }
});

test("only cases from the verified plan count, with the original eligibility restrictions", async () => {
  for (const branch of ["release/v1.0.0", "sail/v1.0.1"]) {
    const f = reuseFixture("edited", branch);
    const extra = {...f.plan.cases[0], name: f.plan.cases[0].name.replace(f.selected[0], "model-extra")};
    f.plan.jobs.push(extra);
    // Rebuild with a smaller matrix. The old case still has a successful upload.
    for (const job of f.plan.jobs) {
      if (job !== extra) f.jobs.push({...job, run_attempt: 2,
        started_at: "2026-12-01T00:00:01Z", completed_at: "2026-12-01T00:00:02Z"});
    }
    f.jobs.push({...extra, run_attempt: 2});
    f.selection.attempt = "2";
    assert.deepEqual(await reuse(f), {advice_catalog: [...f.selected, "model-extra"], executed: f.selected});
    f.selection.advice_catalog = "[]";
    assert.deepEqual(await reuse(f), {advice_catalog: [], executed: f.selected});
    f.jobs.splice(f.jobs.findIndex(job => job.name === f.plan.cases[0].name), 1);
    await assert.rejects(reuse(f), /Missing passing Model Sanity evidence/);
  }
});

test("reuse fails closed on a mismatched plan, missing source logs or missing bundle checks", async () => {
  for (const change of [
    f => { f.selection.advice_catalog = "null"; },
    f => { f.plan.needs["pr-gate"].outputs.approved = "false"; },
    f => { f.selection.push_id = "102"; },
    f => { f.selection.attempt = "2"; },
    f => { f.plan.cases[0].steps = [{name: "Upload checked public evidence", conclusion: "success"}]; },
    f => { f.plan.jobs[3].steps = []; },
    f => { f.finish.id = 100; },
    f => {
      const request = f.github.request;
      f.github.request = (route, args) => route.endsWith("/logs") ? {data: ""} : request(route, args);
    },
  ]) {
    const f = reuseFixture();
    change(f);
    await assert.rejects(reuse(f), /Model Sanity|plan does not match/, String(change));
  }
  const advisory = reuseFixture();
  assert.equal(await reuse({...advisory, checkAdvice: false}), null);
  assert.deepEqual(advisory.logs, []);
});

test("a cleanup-only retry may carry a finish only while all relevant executions are unchanged", async () => {
  const f = reuseFixture();
  f.marker.name = "Copilot timeout / release/v1.0.0 / 101 / 1";
  f.jobs.push({name: "pr-gate / approval", status: "completed", conclusion: "success", run_attempt: 2});
  for (const job of f.plan.jobs) f.jobs.push({...job, run_attempt: 2});
  for (const job of f.jobs) {
    job.started_at ??= "2026-12-01T00:00:00Z";
    job.completed_at ??= "2026-12-01T00:00:01Z";
  }
  const original = f.jobs.map(job => ({...structuredClone(job), id: 100, run_attempt: 1}));
  f.history.set(1, original);
  original.push({name: "cancel-stale-ppu-runs", run_attempt: 1, conclusion: "failure"});
  f.jobs.push({name: "cancel-stale-ppu-runs", run_attempt: 2, conclusion: "success"});
  assert.deepEqual((await reuse(f)).executed, f.selected);
  assert.deepEqual(f.logs, [100]);
  for (const name of ["release-v100 / ppu-build", "pr-gate / approval", "copilot-review-gate", f.plan.cases[0].name]) {
    const job = f.jobs.find(job => job.name === name);
    const prior = job.completed_at;
    job.completed_at = "2026-12-01T00:01:01Z";
    await assert.rejects(reuse(f), /carried PPU finish/, name);
    job.completed_at = prior;
  }
});

test("a failed retry after reuse but during final review invalidates the exact verified attempt", async () => {
  const f = reuseFixture();
  await reuse(f);
  const {run_id, attempt} = f.outputs;
  await reuse.assertCurrent(f, run_id, attempt);
  f.run.run_attempt = 3;
  f.run.conclusion = "failure";
  await assert.rejects(reuse.assertCurrent(f, run_id, attempt), /changed during verification/);
  await assert.rejects(reuse(f), /did not pass/);
  assert.deepEqual(f.outputs, {run_id, attempt: 3});
});

test("an edit cannot reuse another workflow, PR, revision, lane or metadata check", async () => {
  for (const change of [
    f => { f.runs.length = 0; },
    f => { f.run.path = ".github/workflows/other.yml"; },
    f => { f.run.event = "workflow_dispatch"; },
    f => { f.run.head_sha = other; },
    f => { f.run.head_branch = "other"; },
    f => { f.run.head_repository = {id: 999}; },
    f => { f.run.display_title = "PPU Performance for PR #268"; },
    f => { f.run.display_title = "PR Test (PPU)"; },
    f => { f.run.display_title = "PPU checks for PR #268"; },
    f => { f.context.payload.changes.base = {ref: {from: base}}; },
    f => { f.review = "failure"; },
  ]) {
    const f = reuseFixture();
    change(f);
    await assert.rejects(reuse(f), /No PPU CI dispatch|supported metadata event/, String(change));
  }
});

test("an older success cannot cover a failed or incomplete latest PPU attempt", async () => {
  for (const change of [
    f => { f.run.conclusion = "failure"; },
    f => { f.run.conclusion = "cancelled"; },
    f => {
      f.github.rest.actions.getWorkflowRun = async () => ({data: {...f.run, run_attempt: 3, conclusion: "failure"}});
    },
    f => { f.jobs.pop(); },
    f => { f.jobs.push({...f.finish}); },
    f => { f.finish.name = "release-v100 / pr-test-ppu-finish"; },
    f => { f.finish.conclusion = "skipped"; },
    f => { f.finish.status = "in_progress"; },
    f => { f.finish.run_id--; },
    f => { f.finish.head_sha = other; },
    f => { f.finish.run_attempt--; },
    f => { f.marker.name = "Copilot timeout / release/v1.0.0 / 101 / 1"; },
    f => { f.marker.name = "Copilot timeout / sail/v1.0.1 / 101 / 2"; },
    f => { f.marker.conclusion = "success"; },
    f => { f.timeoutPushId = "102"; },
    f => { f.lane.conclusion = "skipped"; },
    f => { f.reviewCheck.conclusion = "failure"; },
    f => { f.timeline[0].actor.login = "contributor"; },
  ]) {
    const f = reuseFixture();
    f.runs.push({...f.run, id: 80, run_number: 6471});
    change(f);
    await assert.rejects(reuse(f), /did not pass|top-level|did not verify|approval gate/, String(change));
  }
});

test("a rerun or a new dispatch during evidence checks invalidates the earlier verdict", async () => {
  for (const rerun of [true, false]) {
    const f = reuseFixture();
    const paginate = f.github.paginate;
    f.github.paginate = async (route, args) => {
      const rows = await paginate(route, args);
      if (route === f.github.rest.actions.listJobsForWorkflowRunAttempt) {
        if (rerun) f.github.rest.actions.getWorkflowRun = async () => ({data: {...f.run, run_attempt: 3}});
        else f.runs.push({...f.run, id: 85, run_number: 6475, status: "queued", conclusion: null});
      }
      return rows;
    };
    await assert.rejects(reuse(f), /changed during verification/);
  }
});

test("an edit waits for the running dispatch and verifies approval again before passing", async () => {
  for (const change of [null, f => { f.pr.labels = []; }, f => { f.change.id++; }]) {
    const f = reuseFixture();
    Object.assign(f.run, {status: "in_progress", conclusion: null});
    let waits = 0;
    f.wait = async () => {
      assert.equal(++waits, 1);
      Object.assign(f.run, {status: "completed", conclusion: "success"});
      change?.(f);
    };
    if (change) await assert.rejects(reuse(f), /approval gate|did not verify/, String(change));
    else await reuse(f);
    assert.equal(waits, 1);
    assert.deepEqual(f.restarts, []);
  }
});

test("a documentation waiver requires both a real waiver and a fresh documentation-only diff", async () => {
  const f = reuseFixture();
  f.pr.labels = [];
  f.pr.base.sha = other;
  f.context.payload.pull_request = structuredClone(f.pr);
  f.docs.conclusion = "success";
  f.lane.conclusion = f.reviewCheck.conclusion = "skipped";
  let file = "README.md";
  f.git = (cmd, ...args) => {
    if (cmd === "fetch") return "";
    if (cmd === "merge-base") return other;
    assert.equal(cmd, "diff");
    return args.includes("--raw") ? `:100644 100644 abc def M\0${file}\0` : `1\t0\t${file}\n`;
  };
  await reuse(f);
  file = "server.py";
  await assert.rejects(reuse(f), /documentation-only exemption/);
  file = "README.md";
  f.docs.conclusion = "skipped";
  await assert.rejects(reuse(f), /approval gate/);
  f.docs.conclusion = "success";
  f.pr.labels = [{name: f.label}];
  await assert.rejects(reuse(f), /documentation-only exemption/);
});

test("metadata review timeouts honor the same approved Fast Sanity or E2E push without dispatch", async () => {
  for (const [action, branch, perf] of [
    ["edited", "sail/v1.0.1", false], ["edited", base, false],
    ["labeled", "release/v1.0.0", true], ["unlabeled", "sail/v1.0.1", true],
  ]) {
    const f = metadataFixture(action, branch, perf);
    const snapshot = await recovery.snapshotMetadataApproval(f);
    assert.deepEqual(snapshot, {label: f.label, sha: head, targetBranch: branch, pushId: "101"});
    assert.equal(await recovery.acceptNoResponse({...f, snapshot}), head);
    assert.deepEqual(f.restarts, []);
  }
  for (const f of [metadataFixture("edited", base, true), metadataFixture("edited", "sail/future")]) {
    assert.equal(await recovery.snapshotMetadataApproval(f), null);
    await assert.rejects(recovery.acceptNoResponse({...f, snapshot: null}), /approval/);
  }
});

test("metadata review timeouts cannot follow a changed approval, push or lane", async () => {
  for (const change of [
    f => { f.pr.labels = []; },
    f => { f.pr.head.sha = other; },
    f => { f.pr.base.ref = "release/v1.0.0"; },
    f => { f.github.rest.repos.getCollaboratorPermissionLevel = async () => ({data: {permission: "read"}}); },
    f => {
      // A fresh approval of a force-push back to the same SHA is a different push.
      Object.assign(f.change, {id: 102, timestamp: "2026-11-20T10:02:00Z"});
      f.timeline.push({...f.timeline[0], created_at: "2026-11-20T10:03:00Z"});
    },
    f => {
      f.pr.labels = [{name: "run-ci-ppu-e2e-perf"}];
      f.timeline.push({...f.timeline[0], label: f.pr.labels[0]});
    },
  ]) {
    const f = metadataFixture();
    const snapshot = await recovery.snapshotMetadataApproval(f);
    change(f);
    await assert.rejects(recovery.acceptNoResponse({...f, snapshot}), /approval/, String(change));
  }
});

test("a fork approval during the metadata review wait only qualifies for a fresh check", async () => {
  const f = metadataFixture();
  f.pr.head.repo = {id: 456, owner: {login: "contributor"}, name: "sglang-fork"};
  f.context.payload.pull_request = structuredClone(f.pr);
  f.github.request = async (route, args) => {
    assert.equal(route, "GET /repos/{owner}/{repo}/activity");
    assert.equal(args.owner, "contributor");
    return {data: [f.change]};
  };
  f.timeline[0].actor.login = "github-actions[bot]";
  const snapshot = await recovery.snapshotMetadataApproval(f);
  assert.equal(snapshot, null);
  f.comments.push({node_id: "1", user: {login: "maintainer"}, body: "/approve-ci",
    created_at: "2026-11-20T10:02:00Z"});
  await assert.rejects(recovery.acceptNoResponse({...f, snapshot}), /approval/);
  const fresh = await recovery.snapshotMetadataApproval(f);
  assert.equal(await recovery.acceptNoResponse({...f, snapshot: fresh}), head);
});

test("metadata snapshots cannot override a failed gate or a PPU dispatch event", async () => {
  const f = metadataFixture();
  const snapshot = await recovery.snapshotMetadataApproval(f);
  for (const stale of [{sha: other}, {pushId: ""}, {targetBranch: base}, {label: "run-ci"}]) {
    await assert.rejects(recovery.acceptNoResponse({...f, snapshot: {...snapshot, ...stale}}), /approval/);
  }
  for (const result of ["failure", "cancelled", "success"]) {
    await assert.rejects(recovery.acceptNoResponse({...f, snapshot, gate: {result, outputs: {}}}), /approval/);
  }
  for (const event of [
    {action: "synchronize"}, {action: "edited", changes: {base: {ref: {from: base}}}},
    {action: "labeled", label: {name: "run-ci-ppu"}}, {action: "unlabeled", label: {name: "run-ci-ppu-e2e-perf"}},
  ]) {
    f.context.payload = {...event, pull_request: structuredClone(f.pr)};
    assert.equal(await recovery.snapshotMetadataApproval(f), null);
    await assert.rejects(recovery.acceptNoResponse({...f, snapshot}), /approval/);
  }
});

test("an approved timeout resumes the same run once after review clearance on each PPU lane", async () => {
  for (const [branch, perf] of [[base, false], ["release/v1.0.0", false], ["sail/v1.0.1", true]]) {
    const f = recoveryFixture(branch, perf);
    assert.deepEqual(await recovery.pending(f, () => false), []);
    const candidates = await recovery.pending(f, () => true);
    assert.equal(candidates.length, 1);
    const candidate = candidates[0];
    await recovery.resume({...f, candidate});
    await recovery.resume({...f, candidate});
    assert.deepEqual(f.restarts, [81]);
    assert.deepEqual(await recovery.pending(f, () => true), []);
  }
});

test("a valid slash approval on a fork survives a review timeout without another command", async () => {
  const f = recoveryFixture();
  f.pr.head.repo.owner.login = "contributor";
  f.github.request = async (route, args) => {
    assert.equal(route, "GET /repos/{owner}/{repo}/activity");
    assert.equal(args.owner, "contributor");
    return {data: [f.change]};
  };
  f.timeline[0].created_at = "2026-11-20T09:59:00Z";
  f.comments.push({node_id: "1", user: {login: "maintainer"}, body: "/approve-ci",
    created_at: "2026-11-20T10:02:00Z"});
  const [candidate] = await recovery.pending(f, () => true);
  await recovery.resume({...f, candidate});
  assert.deepEqual(f.restarts, [81]);
});

test("a marker alone cannot recover other failures, other PRs or a previous attempt", async () => {
  for (const change of [
    f => { f.marker.conclusion = "skipped"; },
    f => { f.jobs[0].conclusion = "success"; },
    f => { f.jobs.push({name: "other", conclusion: "failure"}); },
    f => { f.run.run_attempt++; },
    f => { f.run.conclusion = "cancelled"; },
    f => { f.run.path = ".github/workflows/other.yml"; },
    f => { f.run.event = "pull_request"; },
    f => { f.run.display_title = "PPU CI for PR #269"; },
    f => { f.run.head_repository = {id: 999}; },
    f => { f.run.created_at = "2000-01-01T00:00:00Z"; },
    f => { f.artifact.expired = true; },
    f => { f.artifact.workflow_run.id++; },
    f => { f.pr.head.sha = other; },
    f => { f.pr.labels = []; },
    f => { f.runs.push({...f.run, id: 83, conclusion: "success"}); },
  ]) {
    const f = recoveryFixture();
    change(f);
    assert.deepEqual(await recovery.pending(f, () => true), [], String(change));
  }
});

test("live approval, push identity and latest workflow attempt must still match at recovery", async () => {
  for (const change of [
    f => { f.pr.state = "closed"; },
    f => { f.pr.draft = true; },
    f => { f.pr.head.sha = other; },
    f => { f.pr.base.ref = base; },
    f => { f.pr.labels = []; },
    f => { f.timeline[0].actor.login = "contributor"; },
    f => { f.change.id++; },
    f => { f.run.run_attempt++; },
    f => { f.runs.push({...f.run, id: 83, status: "in_progress"}); },
    f => { f.github.rest.actions.getWorkflowRun = () => ({data: {...f.run, status: "queued"}}); },
  ]) {
    const f = recoveryFixture();
    const [candidate] = await recovery.pending(f, () => true);
    change(f);
    await recovery.resume({...f, candidate});
    assert.deepEqual(f.restarts, [], String(change));
  }
});

test("incomplete or edited slash comments cannot trigger PPU CI", async () => {
  const valid = {body: "/approve-ci", user: {login: "maintainer"}};
  for (const payload of [
    {action: "created"},
    {action: "created", comment: {user: valid.user}},
    {action: "created", comment: {body: valid.body}},
    {action: "edited", comment: valid},
  ]) {
    // Any GitHub API access would fail this test.
    await handlePpuCommand({github: {}, context: {issue: {number: 268}, payload}});
  }
});

function commandFixture() {
  const {github, context, pr, comments, timeline} = fixture();
  github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => ({
    data: {permission: ["maintainer", "other-writer"].includes(username) ? "write" : "read"},
  });
  pr.base.ref = "release/v1.0.0";
  pr.user = {login: "author", id: 42};
  pr.labels = [];
  context.issue = {number: pr.number};
  context.payload = {action: "created"};
  timeline[0].actor.login = "github-actions[bot]";
  const replies = [];
  const restarts = [];
  const cancellations = [];
  const waits = [];
  github.rest.issues.listCommentsForRepo = Symbol("repo-comments");
  github.rest.issues.createComment = ({body}) => replies.push(body);
  github.rest.issues.addLabels = ({labels}) => pr.labels.push(...labels.map(name => ({name})));
  github.rest.actions = {
    cancelWorkflowRun: ({run_id}) => cancellations.push(run_id),
    getWorkflowRun: () => ({data: {...run}}),
    listWorkflowRuns: async () => ({data: {workflow_runs: []}}),
    getWorkflowRunAttempt: async ({run_id, attempt_number}) => {
      assert.deepEqual(restarts.at(-1), ["failed", run_id]);
      return {data: {...run, run_attempt: attempt_number, status: "queued"}};
    },
    listJobsForWorkflowRunAttempt: Symbol("attempt-jobs"),
    listJobsForWorkflowRun: Symbol("jobs"),
    reRunWorkflow: ({run_id}) => restarts.push(["all", run_id]),
    reRunWorkflowFailedJobs: ({run_id}) => restarts.push(["failed", run_id]),
  };
  const run = {
    event: "pull_request_target", path: ".github/workflows/pr-test-ppu.yml", head_sha: head, run_attempt: 1,
    id: 12, display_title: "PPU CI for PR #268", head_repository: pr.head.repo,
    actor: {login: "author"}, created_at: "2026-11-20T10:02:01Z",
    run_started_at: "2026-11-20T10:02:01Z", updated_at: "2026-11-20T10:03:00Z",
    status: "completed", conclusion: "failure", html_url: "https://example.org/run/12",
  };
  const runs = [run, {...run, id: 11}, {...run, id: 13, display_title: "PPU CI for PR #269"}];
  const marker = {name: "PPU approval missing", conclusion: "success"};
  const jobs = [{name: "pr-gate / approval", status: "completed", conclusion: "success", steps: [marker]}];
  const paginate = github.paginate;
  github.paginate = async (route, args) => {
    if (route === github.rest.actions.listWorkflowRuns) {
      assert.equal(args.head_sha, head);
      assert.equal(args.branch, pr.head.ref);
      return runs;
    }
    if (route === github.rest.issues.listCommentsForRepo) return [];
    if (route !== github.rest.actions.listJobsForWorkflowRun) return paginate(route, args);
    assert.equal(args.run_id, run.id);
    return jobs;
  };
  github.paginate.iterator = async function* (route, args) {
    assert.equal(route, github.rest.actions.listJobsForWorkflowRunAttempt);
    assert.equal(args.run_id, run.id);
    assert.equal(args.attempt_number, run.run_attempt);
    yield {data: jobs};
  };

  async function post(body, login = "maintainer") {
    const timestamp = "2026-11-20T10:02:00Z";
    const id = comments.length + 1;
    const user = {login, id: login === "author" ? 42 : 99};
    context.payload.comment = {id, node_id: String(id), body, user, created_at: timestamp, updated_at: timestamp};
    comments.push(structuredClone(context.payload.comment));
    await handlePpuCommand({github, context, wait: async ms => waits.push(ms)});
  }
  return {post, cancellations, github, pr, comments, replies, restarts, marker, jobs, run, runs, context, waits};
}

test("both PPU commands can restart a successful documentation-only run", async () => {
  for (const command of ["/tag-and-rerun-ci ppu", "/approve-ci"]) {
    const f = commandFixture();
    f.run.conclusion = "success";
    if (command === "/approve-ci") f.pr.labels.push({name: "run-ci-ppu"});
    await f.post(command);
    assert.deepEqual(f.pr.labels, [{name: "run-ci-ppu"}]);
    assert.deepEqual(f.restarts, [["all", f.run.id]]);
  }
});

test("bare retries reach both handlers while explicit PPU commands stay isolated", () => {
  const {routeCommand} = handlePpuCommand;
  assert.equal(routeCommand("\n\u200e/rerun-failed-ci\u200f\n"), "both");
  assert.equal(routeCommand("/rerun-failed-ci ppu"), "ppu");
  assert.equal(routeCommand("/approve-ci"), "ppu");
  assert.equal(routeCommand("/tag-and-rerun-ci ppu"), "ppu");
  assert.equal(routeCommand("/run-cpu-ci"), "generic");
});

test("initial opt-in restarts the current run and approved retries target failed jobs", async () => {
  const f = commandFixture();
  await f.post("/tag-and-rerun-ci ppu");
  assert.deepEqual(f.pr.labels, [{name: "run-ci-ppu"}]);
  assert.deepEqual(f.restarts, [["all", 12]]);
  f.marker.conclusion = "skipped";
  await f.post("/rerun-failed-ci");
  assert.deepEqual(f.restarts, [["all", 12], ["failed", 12]]);
});

async function retryFixture(statuses, onSuccess = () => {}) {
  const f = commandFixture();
  await f.post("/tag-and-rerun-ci ppu");
  f.marker.conclusion = "skipped";
  f.restarts.length = 0;
  f.replies.length = 0;
  const paginate = f.github.paginate;
  f.github.paginate = async (route, args) => {
    if (route === f.github.rest.actions.listJobsForWorkflowRun) {
      const status = statuses.shift();
      if (status) throw Object.assign(new Error("private API details"), {status});
      assert.equal(args.per_page, 30);
      onSuccess(f);
    }
    return paginate(route, args);
  };
  f.github.paginate.iterator = paginate.iterator;
  return f;
}

test("PPU retry recovers from transient job list errors and restarts failed jobs once", async () => {
  const f = await retryFixture([502, 500, 503]);
  await f.post("/rerun-failed-ci ppu");
  assert.deepEqual(f.waits, [1000, 2000, 4000]);
  assert.deepEqual(f.restarts, [["failed", f.run.id]]);
  assert.deepEqual(f.replies, [`Retrying failed PPU jobs. ${f.run.html_url}\n\n<!-- ppu-rerun 12 2 2 -->`]);
});

test("PPU retry reports unavailable job lists and never retries a permission error", async () => {
  for (const status of [504, 403]) {
    const f = await retryFixture([status, status, status, status]);
    await assert.rejects(f.post("/rerun-failed-ci ppu"), {status});
    assert.deepEqual(f.waits, status === 504 ? [1000, 2000, 4000] : []);
    assert.deepEqual(f.restarts, []);
    assert.equal(f.replies.length, 1);
    assert.match(f.replies[0], new RegExp(`HTTP ${status}`));
    assert.ok(f.replies[0].includes(f.run.html_url));
    assert.match(f.replies[0], /No jobs were restarted/);
    assert.doesNotMatch(f.replies[0], /private API details/);
  }
});

test("PPU retry checks approval and run identity after the job list recovers", async () => {
  for (const change of ["approval", "attempt", "running", "gate"]) {
    const f = await retryFixture([502], current => {
      if (change === "approval") current.comments[0].lastEditedAt = current.comments[0].created_at;
      if (change === "attempt") current.run.run_attempt++;
      if (change === "running") current.run.status = "in_progress";
      if (change === "gate") current.jobs.push({name: "release-v100 / pr-gate / approval", conclusion: "failure"});
    });
    await f.post("/rerun-failed-ci");
    assert.deepEqual(f.waits, [1000]);
    assert.deepEqual(f.restarts, [], change);
  }
});

test("PPU retry rechecks the command writer even when a different maintainer approved", async () => {
  const f = await retryFixture([502], current => {
    current.github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => ({
      data: {permission: username === "maintainer" ? "write" : "read"},
    });
  });
  await f.post("/rerun-failed-ci ppu", "other-writer");
  assert.deepEqual(f.waits, [1000]);
  assert.deepEqual(f.restarts, []);
  assert.match(f.replies[0], /write access/);
});

test("PPU retry does not recommend full approval for a new attempt's pending gate", async () => {
  const f = await retryFixture([502], current => {
    current.run.run_attempt++;
    current.run.status = "in_progress";
    current.run.conclusion = null;
    current.jobs[0].status = "in_progress";
    current.jobs[0].conclusion = null;
  });
  await f.post("/rerun-failed-ci ppu");
  assert.deepEqual(f.restarts, []);
  assert.match(f.replies[0], /run changed/);
  assert.doesNotMatch(f.replies[0], /approve-ci/);
});

test("PPU retry leaves a newer matching run on the same head untouched", async () => {
  const f = await retryFixture([502], current => {
    current.runs.push({...current.run, id: 14, status: "in_progress", conclusion: null});
  });
  await f.post("/rerun-failed-ci");
  assert.deepEqual(f.restarts, []);
  assert.deepEqual(f.cancellations, []);
  assert.match(f.replies[0], /No jobs were restarted/);
});

test("PPU retry never repeats a rerun request when GitHub returns an ambiguous 502", async () => {
  const f = await retryFixture([]);
  f.github.rest.actions.reRunWorkflowFailedJobs = ({run_id}) => {
    f.restarts.push(["failed", run_id]);
    throw Object.assign(new Error("Bad Gateway"), {status: 502});
  };
  await assert.rejects(f.post("/rerun-failed-ci ppu"), {status: 502});
  assert.deepEqual(f.restarts, [["failed", f.run.id]]);
  assert.deepEqual(f.waits, []);
  assert.deepEqual(f.replies, []);
});

test("same-second edits cannot authorize the dispatcher", async () => {
  const f = commandFixture();
  await f.post("/tag-and-rerun-ci ppu");
  f.comments[0].lastEditedAt = f.comments[0].created_at;
  await f.post("/rerun-failed-ci");
  assert.deepEqual(f.restarts, [["all", 12]]);
  assert.match(f.replies.at(-1), /approve-ci/);
});

test("authorized PPU commands identify the exact retry for the cooldown exemption", async () => {
  for (const command of ["/rerun-failed-ci", "/rerun-failed-ci ppu", "/approve-ci", "/tag-and-rerun-ci ppu"]) {
    const f = commandFixture();
    await f.post("/tag-and-rerun-ci ppu");
    f.marker.conclusion = "skipped";
    f.run.run_attempt = 4;
    f.run.updated_at = new Date().toISOString();
    await f.post(command, "other-writer");
    const kind = command.startsWith("/rerun") ? "failed" : "all";
    assert.deepEqual(f.restarts, [["all", 12], [kind, 12]], command);
    assert.ok(f.replies.at(-1).endsWith("<!-- ppu-rerun 12 5 2 -->"), command);
    assert.deepEqual(f.cancellations, []);
  }
});

test("cooldown exemptions do not grant PPU command access", async () => {
  for (const permission of ["none", "read", "triage", "write", "maintain", "admin"]) {
    const f = commandFixture();
    f.github.rest.repos.getCollaboratorPermissionLevel = async () => ({data: {permission}});
    await f.post("/tag-and-rerun-ci ppu");
    if (["write", "maintain", "admin"].includes(permission)) {
      assert.deepEqual(f.restarts, [["all", 12]]);
      assert.ok(f.replies.at(-1).endsWith("<!-- ppu-rerun 12 2 1 -->"));
    } else {
      assert.deepEqual(f.restarts, []);
      assert.deepEqual(f.pr.labels, []);
      assert.match(f.replies.at(-1), /write access/);
    }
  }
});

test("fresh approval fully restarts failed, cancelled and timed-out gates", async () => {
  for (const conclusion of ["failure", "cancelled", "timed_out"]) {
    const f = commandFixture();
    f.jobs[0].conclusion = conclusion;
    await f.post("/tag-and-rerun-ci ppu");
    assert.deepEqual(f.restarts, [["all", 12]]);
  }
});

test("slow cancellation rechecks the original approval and attempt", async () => {
  for (const scenario of ["valid", "edited", "forged", "new attempt", "gate passed", "label removed"]) {
    const f = commandFixture();
    f.run.status = "in_progress";
    f.pr.labels.push({name: "run-ci-ppu"});
    await f.post("/approve-ci");
    assert.deepEqual(f.cancellations, [12]);
    assert.deepEqual(f.restarts, []);
    assert.match(f.replies[0], /ppu-retry 12 1 1/);
    f.comments.push({
      id: 2, node_id: "2", body: f.replies[0],
      user: {login: scenario === "forged" ? "contributor" : "github-actions[bot]"},
      created_at: "2026-11-20T10:03:00Z", updated_at: "2026-11-20T10:03:00Z",
    });
    f.run.status = "completed";
    const context = {repo: f.context.repo, payload: {workflow_run: structuredClone(f.run)}};
    if (scenario === "edited") f.comments[0].lastEditedAt = f.comments[0].created_at;
    if (scenario === "new attempt") f.run.run_attempt++;
    if (scenario === "label removed") f.pr.labels = [];
    if (scenario === "gate passed") f.marker.conclusion = "skipped";
    await handlePpuCommand.resumePending({github: f.github, context});
    f.run.run_attempt++;
    await handlePpuCommand.resumePending({github: f.github, context});
    assert.deepEqual(f.restarts, ["valid", "gate passed"].includes(scenario) ? [["all", 12]] : [], scenario);
    if (scenario === "label removed") assert.deepEqual(f.pr.labels, []);
  }
});

test("approval restarts every job even on a green head without touching labels", async () => {
  for (const conclusion of ["success", "failure"]) {
    const f = commandFixture();
    f.pr.labels.push({name: "run-ci-ppu"});
    f.github.rest.issues.addLabels = () => assert.fail("unexpected label change");
    f.marker.conclusion = "skipped";
    f.run.conclusion = conclusion;
    await f.post("/approve-ci");
    assert.deepEqual(f.cancellations, []);
    assert.deepEqual(f.restarts, [["all", 12]]);
  }
});

test("approval replaces active attempts and rechecks the head after cancellation", async () => {
  for (const scenario of ["running", "finished concurrently", "new push", "edited", "new attempt"]) {
    const f = commandFixture();
    f.pr.labels.push({name: "run-ci-ppu"});
    f.marker.conclusion = "skipped";
    f.jobs.push({name: "release-v100 / check-changes", conclusion: "success"});
    f.run.status = "in_progress";
    await f.post("/approve-ci", "contributor");
    await f.post("/rerun-failed-ci ppu");
    assert.deepEqual(f.cancellations, []);
    assert.deepEqual(f.restarts, []);
    f.github.rest.actions.cancelWorkflowRun = ({run_id}) => {
      f.cancellations.push(run_id);
      f.run.status = "completed";
      f.run.conclusion = "cancelled";
      if (scenario === "new push") f.pr.head.sha = "b".repeat(40);
      if (scenario === "edited") f.comments.at(-1).lastEditedAt = f.comments.at(-1).created_at;
      if (scenario === "new attempt") f.run.run_attempt++;
      if (scenario === "finished concurrently") throw Object.assign(new Error("finished"), {status: 409});
    };
    await f.post("/approve-ci");
    assert.deepEqual(f.cancellations, [12]);
    assert.deepEqual(f.restarts, ["running", "finished concurrently"].includes(scenario) ? [["all", 12]] : [], scenario);
  }
});

test("stacked PRs use the release root and normalize approval commands", async () => {
  const f = commandFixture();
  f.pr.stack = {base: {ref: "release/v1.0.0"}};
  f.pr.base.ref = "feature/parent";
  await f.post("\n\u200e/tag-and-rerun-ci ppu");
  assert.deepEqual(f.restarts, [["all", 12]]);
});

test("bare retry leaves an unlabeled PR to generic CI", async () => {
  const f = commandFixture();
  await f.post("/rerun-failed-ci", "contributor");
  assert.deepEqual(f.restarts, []);
  assert.deepEqual(f.replies, []);
});

test("a fresh initial command can recover a failed run that passed both gates", async () => {
  const f = commandFixture();
  f.marker.conclusion = "skipped";
  await f.post("/tag-and-rerun-ci ppu");
  assert.deepEqual(f.restarts, [["all", 12]]);
});

test("a passed gate cannot authorize retries after approval is revoked", async () => {
  for (const revoke of [
    f => { f.comments.length = 0; },
    f => { f.comments[0].lastEditedAt = "2026-11-20T10:03:00Z"; },
    f => {
      f.github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => ({
        data: {permission: username === "other-writer" ? "write" : "read"},
      });
    },
  ]) {
    const f = commandFixture();
    await f.post("/tag-and-rerun-ci ppu");
    f.marker.conclusion = "skipped";
    revoke(f);
    await f.post("/rerun-failed-ci", "other-writer");
    assert.deepEqual(f.restarts, [["all", 12]]);
    assert.match(f.replies.at(-1), /approve-ci/);
    await f.post("/approve-ci", "other-writer");
    assert.deepEqual(f.restarts, [["all", 12], ["all", 12]]);
  }
});

test("a skipped release gate needs a full restart even if the dispatcher passed", async () => {
  for (const name of ["release-v100", "release-v100 / check-changes"]) {
    const f = commandFixture();
    f.pr.labels.push({name: "run-ci-ppu"});
    f.marker.conclusion = "skipped";
    f.jobs.push({name, conclusion: "skipped"});
    await f.post("/approve-ci");
    await f.post("/rerun-failed-ci ppu");
    assert.match(f.replies.at(-1), /approve-ci/);
    assert.deepEqual(f.restarts, [["all", 12]]);
  }
});

test("a retry cannot approve the head or grant a third party access", async () => {
  const f = commandFixture();
  f.pr.labels.push({name: "run-ci-ppu"});
  await f.post("/rerun-failed-ci");
  assert.match(f.replies.at(-1), /approve-ci/);
  await f.post("/approve-ci");
  f.marker.conclusion = "skipped";
  await f.post("\n\u200e/rerun-failed-ci ppu", "contributor");
  assert.match(f.replies.at(-1), /write access/);
  assert.deepEqual(f.restarts, [["all", 12]]);
});

test("PR authors may retry only failed jobs after approval, including on forks", async () => {
  for (const command of ["/rerun-failed-ci", "/rerun-failed-ci ppu"]) {
    for (const fork of [false, true]) {
      const f = commandFixture();
      if (fork) {
        f.pr.head.repo = {id: 456, owner: {login: "author"}, name: "fork"};
        f.run.head_repository = f.pr.head.repo;
        f.github.request = async (_, args) => {
          assert.equal(args.owner, "author");
          assert.equal(args.repo, "fork");
          return {data: [{id: 101, after: head, ref: args.ref, timestamp: "2026-11-20T10:00:00Z"}]};
        };
      }
      await f.post("/tag-and-rerun-ci ppu", "author");
      await f.post("/approve-ci", "author");
      await f.post(command, "author");
      assert.deepEqual(f.pr.labels, []);
      assert.deepEqual(f.restarts, []);
      f.pr.labels.push({name: "run-ci-ppu"});
      await f.post(command, "author");
      assert.match(f.replies.at(-1), /approve-ci/);
      await f.post("/approve-ci");
      f.marker.conclusion = "skipped";
      await f.post(command, "author");
      assert.deepEqual(f.restarts, [["all", 12], ["failed", 12]]);
      assert.ok(f.replies.at(-1).endsWith("<!-- ppu-rerun 12 2 6 -->"));
      assert.deepEqual(f.cancellations, []);
    }
  }
});

test("a missing or edited bot retry record still counts for the author on both entry points", async () => {
  for (const cmd of ["/rerun-failed-ci", "/rerun-failed-ci ppu"]) {
    for (const change of ["intact", "edited", "deleted", "missing receipt", "edited receipt"]) {
      const f = await retryFixture([]);
      const now = Date.now();
      const iso = m => new Date(now + m * 60_000).toISOString();
      const bot = {login: "github-actions[bot]"};
      const first = {...f.run, actor: {login: "maintainer"}, created_at: iso(-180), run_started_at: iso(-180)};
      Object.assign(f.run, first, {run_attempt: 2, triggering_actor: bot, run_started_at: iso(-10)});
      f.jobs.push({started_at: iso(-9), steps: [{name: "Build native SAIL wheels", conclusion: "failure"}]});
      if (change !== "deleted") f.comments.push({
        id: 22, node_id: "cmd2", user: f.pr.user, body: cmd, lastEditedAt: change === "edited" ? iso(-3) : null,
      });
      if (change !== "missing receipt") f.comments.push({
        id: 23, node_id: "receipt2", user: bot, body: "<!-- ppu-rerun 12 2 22 -->",
        lastEditedAt: change === "edited receipt" ? iso(-3) : null,
      });
      f.github.rest.actions.getWorkflowRunAttempt = async ({attempt_number}) => ({
        data: attempt_number === 2 ? f.run : first,
      });
      await f.post(cmd, "author");
      assert.deepEqual(f.restarts, [], change);
      assert.ok(f.replies.at(-1).includes(iso(110)), change);
      f.github.rest.actions.getWorkflowRun = () => ({data: {...f.run, run_attempt: 3, run_started_at: iso(0)}});
      const denial = await guardAttempt({
        github: f.github, attempt: 3, label: "run-ci-ppu",
        context: {repo: f.context.repo, runId: 12, eventName: "pull_request_target", payload: {pull_request: f.pr}},
      });
      assert.equal(denial.reason, "cooldown");
      assert.ok(denial.message.includes(iso(110)), change);
    }
  }
});

test("partial reruns require current approval even for writers and zero-minute authors", async t => {
  const permissions = require("../../../.github/CI_PERMISSIONS.json");
  const saved = permissions.author;
  t.after(() => { if (saved) permissions.author = saved; else delete permissions.author; });
  permissions.author = {cooldown_interval_minutes: 0};
  for (const login of ["maintainer", "author"]) {
    const f = await retryFixture([]);
    const context = {repo: f.context.repo, runId: 12, eventName: "pull_request_target",
      payload: {pull_request: structuredClone(f.pr)}};
    Object.assign(f.run, {run_attempt: 2, triggering_actor: {login}});
    const check = (label, requireMultinode = false) => guardAttempt({
      github: f.github, context, attempt: 2, label, requireMultinode,
    });
    assert.equal(await check("run-ci-ppu"), undefined);
    assert.equal((await check("run-ci-ppu-nightly")).reason, "approval");
    assert.equal((await check("run-ci-ppu-e2e-perf")).reason, "approval");
    assert.equal((await check("run-ci-ppu", true)).reason, "approval");
    assert.equal((await check("")).reason, "approval");
    f.pr.labels.length = 0;
    assert.equal((await check("run-ci-ppu")).reason, "approval");
    f.pr.labels.push({name: "run-ci-ppu"});
    f.pr.head.sha = other;
    assert.equal((await check("run-ci-ppu")).reason, "approval");
  }
});

test("the sail/v1.0.1 executor keeps its writer-only retry policy", async () => {
  const f = await retryFixture([]);
  f.pr.base.ref = "sail/v1.0.1";
  await f.post("/rerun-failed-ci ppu", "author");
  assert.deepEqual(f.restarts, []);
  assert.match(f.replies.at(-1), /write access/);
  await f.post("/rerun-failed-ci ppu", "maintainer");
  assert.deepEqual(f.restarts, [["failed", 12]]);
});

test("both author commands respect the personal interval and writers bypass it", async t => {
  const permissions = require("../../../.github/CI_PERMISSIONS.json");
  const original = permissions.author;
  t.after(() => {
    if (original) permissions.author = original;
    else delete permissions.author;
  });
  const f = await retryFixture([]);
  const now = Date.now();
  f.run.run_started_at = new Date(now - 120_000).toISOString();
  f.run.created_at = f.run.run_started_at;
  f.run.updated_at = new Date(now - 60_000).toISOString();
  f.jobs.push({
    started_at: f.run.run_started_at,
    steps: [{name: "Run registered CPU tests", conclusion: "failure"}],
  });
  for (const minutes of [120, 15, 30, 60]) {
    if (minutes === 120) delete permissions.author;
    else permissions.author = {cooldown_interval_minutes: minutes};
    for (const command of ["/rerun-failed-ci ppu", "/rerun-failed-ci"]) {
      await f.post(command, "author");
      assert.ok(f.replies.at(-1).includes(`${minutes} minutes across PRs`));
      assert.ok(f.replies.at(-1).includes(new Date(now + (minutes - 2) * 60_000).toISOString()));
      assert.deepEqual(f.restarts, []);
      assert.deepEqual(f.cancellations, []);
    }
  }
  await f.post("/rerun-failed-ci ppu", "other-writer");
  assert.deepEqual(f.restarts, [["failed", 12]]);
  permissions.author = {cooldown_interval_minutes: 0};
  await f.post("/approve-ci", "author");
  await f.post("/tag-and-rerun-ci ppu", "author");
  assert.deepEqual(f.restarts, [["failed", 12]]);
  await f.post("/rerun-failed-ci ppu", "author");
  assert.deepEqual(f.restarts, [["failed", 12], ["failed", 12]]);
});

test("a Performance or Nightly job finishing during retry checks blocks the author's restart", async () => {
  for (const [workflow, lane] of [["pr-test-ppu.yml", "Performance"], ["nightly-test-ppu.yml", "Nightly"]]) {
    let finished = false;
    const f = await retryFixture([], () => { finished = true; });
    const started = new Date(Date.now() - 60_000).toISOString();
    const other = {...f.run, id: 34, display_title: `PPU ${lane} for PR #268`,
      created_at: started, run_started_at: started};
    f.github.rest.actions.listWorkflowRuns = async ({workflow_id}) => ({
      data: {workflow_runs: workflow_id === workflow ? [other] : []},
    });
    f.github.paginate.iterator = async function* (_, {run_id}) {
      assert.equal(run_id, other.id);
      yield {data: [{started_at: started, steps: [
        {name: "Run PPU job via Cluster Run action", conclusion: finished ? "failure" : null},
      ]}]};
    };
    await f.post("/rerun-failed-ci ppu", "author");
    assert.match(f.replies.at(-1), /120 minutes across PRs/);
    assert.deepEqual(f.restarts, []);
  }
});

test("a failed final history check cannot submit a retry", async () => {
  const f = await retryFixture([], current => {
    current.github.rest.actions.listWorkflowRuns = async () => {
      throw Object.assign(new Error("private API details"), {status: 502});
    };
  });
  await assert.rejects(f.post("/rerun-failed-ci", "author"), {status: 502});
  assert.deepEqual(f.restarts, []);
  assert.deepEqual(f.waits, [1000, 2000, 4000]);
  assert.match(f.replies.at(-1), /No jobs were restarted/);
  assert.doesNotMatch(f.replies.at(-1), /private API details/);
});

test("full restarts and cancellation recheck the command writer even with another valid approval", async () => {
  for (const status of ["completed", "in_progress"]) {
    const f = await retryFixture([]);
    f.run.status = status;
    let checks = 0;
    f.github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => ({
      data: {permission: username === "maintainer" || (username === "other-writer" && ++checks === 1) ? "write" : "read"},
    });
    await f.post("/approve-ci", "other-writer");
    assert.deepEqual(f.restarts, []);
    assert.deepEqual(f.cancellations, []);
    assert.match(f.replies.at(-1), /requires repository write access/);
  }
});

test("transient history failures retry only reads and an unavailable history blocks the author", async () => {
  for (const permanent of [false, true]) {
    const f = await retryFixture([]);
    f.run.run_started_at = new Date(Date.now() - 120_000).toISOString();
    f.run.updated_at = new Date(Date.now() - 60_000).toISOString();
    f.run.created_at = f.run.run_started_at;
    let reads = 0;
    f.github.paginate.iterator = async function* () {
      if (++reads === 1 || permanent) throw Object.assign(new Error("Bad Gateway"), {status: 502});
      yield {data: []};
    };
    const request = f.post("/rerun-failed-ci ppu", "author");
    if (permanent) {
      await assert.rejects(request, {status: 502});
      assert.deepEqual(f.waits, [1000, 2000, 4000]);
      assert.deepEqual(f.restarts, []);
      assert.match(f.replies.at(-1), /No jobs were restarted/);
    } else {
      await request;
      assert.deepEqual(f.waits, [1000]);
      assert.deepEqual(f.restarts, [["failed", 12]]);
    }
  }
});

test("a change during the final history refresh aborts the failed-job POST", async () => {
  for (const change of ["approval", "command", "label", "push", "attempt", "new run", "running", "author"]) {
    const f = await retryFixture([]);
    let scans = 0;
    f.github.rest.actions.listWorkflowRuns = async ({workflow_id}) => {
      if (workflow_id === "nightly-test-ppu.yml" && ++scans === 2) {
        if (change === "approval") f.comments[0].lastEditedAt = f.comments[0].created_at;
        if (change === "command") f.comments.at(-1).lastEditedAt = f.comments.at(-1).created_at;
        if (change === "label") f.pr.labels.length = 0;
        if (change === "push") f.pr.head.sha = other;
        if (change === "attempt") f.run.run_attempt++;
        if (change === "new run") f.runs.push({...f.run, id: 14});
        if (change === "running") f.run.status = "in_progress";
        if (change === "author") f.pr.user.id++;
      }
      return {data: {workflow_runs: []}};
    };
    await f.post("/rerun-failed-ci ppu", "author");
    assert.equal(scans, 2);
    assert.deepEqual(f.restarts, [], change);
    assert.deepEqual(f.cancellations, [], change);
  }
});

test("author retries revalidate the live approval, attempt and unedited command", async () => {
  for (const change of ["approval", "command", "label", "push", "attempt", "new run"]) {
    const f = await retryFixture([502], current => {
      if (change === "approval") current.comments[0].lastEditedAt = current.comments[0].created_at;
      if (change === "command") current.comments.at(-1).lastEditedAt = current.comments.at(-1).created_at;
      if (change === "label") current.pr.labels.length = 0;
      if (change === "push") current.pr.head.sha = other;
      if (change === "attempt") current.run.run_attempt++;
      if (change === "new run") current.runs.push({...current.run, id: 14});
    });
    await f.post("/rerun-failed-ci ppu", "author");
    assert.deepEqual(f.waits, [1000]);
    assert.deepEqual(f.restarts, [], change);
  }
});

test("an author cannot restart an active or green run, replace approval or retry a skipped gate", async () => {
  for (const change of ["running", "success", "gate", "unknown author", "wrong identity"]) {
    const f = await retryFixture([]);
    if (change === "running") f.run.status = "in_progress";
    if (change === "success") f.run.conclusion = "success";
    if (change === "gate") f.marker.conclusion = "success";
    if (change === "unknown author") delete f.pr.user;
    if (change === "wrong identity") f.pr.user.id = 1234;
    await f.post("/approve-ci", "author");
    await f.post("/tag-and-rerun-ci ppu", "author");
    await f.post("/rerun-failed-ci ppu", "author");
    assert.deepEqual(f.restarts, [], change);
    assert.deepEqual(f.cancellations, [], change);
  }
});

test("the default dispatcher accepts a fresh maintainer approval on the v1 release", async () => {
  const f = fixture();
  f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
  f.timeline[0].created_at = "2026-11-20T09:55:00Z";
  f.comments.push({
    node_id: "approval",
    body: "/approve-ci",
    created_at: "2026-11-20T10:01:00Z",
    updated_at: "2026-11-20T10:01:00Z",
    user: {login: "maintainer"},
  });
  assert.equal(await approved(f), true);
  f.change.timestamp = "2026-11-20T10:02:00Z";
  assert.equal(await approved(f), false);
});

test("approval fails closed when a push or label change races the comment lookup", async () => {
  for (const mutate of [
    f => { f.pr.head.sha = other; },
    f => { f.pr.labels = []; },
    f => { f.timeline.push({...f.timeline[0], id: 2}); },
    f => { f.change.id = 2; }, // Same SHA and timestamp, different push.
    f => { f.change.timestamp = "2026-11-20T10:04:00Z"; },
  ]) {
    const f = fixture();
    f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
    f.timeline[0].id = f.change.id = 1;
    f.timeline[0].actor.login = "github-actions[bot]";
    const comment = {
      node_id: "approval", body: "/approve-ci", user: {login: "maintainer"},
      created_at: "2026-11-20T10:02:00Z", updated_at: "2026-11-20T10:02:00Z",
    };
    f.github.rest.pulls.get = async () => ({data: structuredClone(f.pr)});
    f.github.request = async () => ({data: [structuredClone(f.change)]});
    f.github.paginate = async route => route === f.github.rest.issues.listEventsForTimeline
      ? structuredClone(f.timeline) : [comment];
    f.github.graphql = async () => {
      mutate(f);
      return {node: {lastEditedAt: null, body: comment.body, author: comment.user}};
    };
    assert.equal(await approved(f), false, String(mutate));
  }
});

test("the same approved SHA works for either label notification and bot reruns", async () => {
  for (const label of ["run-ci-ppu", "run-ci-ppu-nightly"]) {
    const f = fixture(label);
    for (const notification of ["run-ci", label]) {
      f.context.payload.action = "labeled";
      f.context.payload.label = {name: notification};
      assert.equal(await approved(f), true);
    }
    f.context.payload.action = "synchronize";
    delete f.context.payload.label;
    assert.equal(await approved(f), true);
  }
});

test("maintainer-approved fork PRs work for both label workflows and stay SHA-pinned", async () => {
  for (const label of ["run-ci-ppu", "run-ci-ppu-nightly"]) {
    const f = fixture(label);
    const activityCalls = [];
    const writeCalls = [];
    f.pr.head.repo = {id: 456, owner: {login: "contributor"}, name: "sglang-fork"};
    f.context.payload.pull_request.head.repo = structuredClone(f.pr.head.repo);
    f.github.request = async (route, args) => {
      assert.equal(route, "GET /repos/{owner}/{repo}/activity");
      activityCalls.push({owner: args.owner, repo: args.repo, ref: args.ref});
      return {data: [f.change]};
    };
    f.github.rest.repos.getCollaboratorPermissionLevel = async ({owner, repo, username}) => {
      writeCalls.push({owner, repo, username});
      return {data: {permission: username === "maintainer" ? "maintain" : "triage"}};
    };

    assert.deepEqual(await approved.resolve(f), expectedPrApproval(base, label));
    const expected = {owner: "contributor", repo: "sglang-fork", ref: "refs/heads/feature/topic"};
    assert.deepEqual(activityCalls, [expected, expected]);
    const permission = {owner: "t-head", repo: "sglang-for-sail", username: "maintainer"};
    assert.deepEqual(writeCalls, [permission, permission]);

    // Pushing a new commit (or force-pushing) after labeling invalidates approval.
    f.change.timestamp = "2026-11-20T10:02:00Z";
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
    f.change.timestamp = "2026-11-20T10:00:00Z";

    // Missing/empty fork activity or 404 fails closed without throwing.
    f.github.request = async () => ({data: []});
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
    f.github.request = async () => {
      const err = new Error("Not Found");
      err.status = 404;
      throw err;
    };
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});

    // Non-writer labeler on base repo is denied.
    f.github.request = async () => ({data: [f.change]});
    f.timeline[0].actor.login = "contributor";
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});

    // Deleted fork repo (head.repo = null) fails closed.
    f.timeline[0].actor.login = "maintainer";
    f.pr.head.repo = null;
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
  }
});

test("unrequested and revoked PRs stay required on all supported branches; retired yuhe/v1.0.0 is denied", async () => {
  for (const branch of [base, "release/v1.0.0", "sail/v1.0.1"]) {
    const f = fixture();
    f.pr.base.ref = f.context.payload.pull_request.base.ref = branch;
    f.pr.labels = f.context.payload.pull_request.labels = [];
    for (const action of ["opened", "synchronize", "reopened", "ready_for_review", "labeled", "unlabeled", "converted_to_draft"]) {
      f.context.payload.action = action;
      assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
    }
    f.context.payload.action = "synchronize";
    f.pr.labels = [{name: f.label}];
    assert.deepEqual(await approved.resolve(f), expectedPrApproval(branch, f.label)); // Approved since the event.
    f.pr.labels = [];
    f.context.payload.pull_request.labels = [{name: f.label}];
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""}); // Withdrawn since the event.
    f.pr.labels = f.context.payload.pull_request.labels;
    f.change.timestamp = f.timeline[0].created_at;
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""}); // Stale approval.
  }

  const retired = fixture();
  retired.pr.base.ref = retired.context.payload.pull_request.base.ref = "yuhe/v1.0.0";
  assert.deepEqual(await approved.resolve(retired), {approved: false, sha: ""});
});

test("finish can skip PPU only for documentation changes without an explicit request", async t => {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "ppu-docs-"));
  t.after(() => fs.rmSync(cwd, {recursive: true, force: true}));
  const git = (...args) => execFileSync("git", args, {cwd, encoding: "utf8"});
  git("init", "-q");
  git("config", "user.name", "Scope Test");
  git("config", "user.email", "scope@example.com");
  git("config", "core.filemode", "true");
  git("commit", "-qm", "base", "--allow-empty");

  const f = fixture("run-ci-ppu-nightly");
  const decision = await approved.resolve({...f, label: "run-ci-ppu", includeReason: true});
  const gate = {result: "success", outputs: {approved: String(decision.approved), reason: decision.reason}};
  f.needs = {"pr-gate": gate, "release-v0523": {result: "skipped"}, "release-v100": {result: "skipped"}, "sail-v101": {result: "skipped"}};
  // Both revisions are local. Run the same merge-base and diff commands as CI.
  const skip = () => approved.canSkipPpu(f, (cmd, ...args) => cmd === "fetch" ? "" : git(cmd, ...args));
  const event = f.context.payload.pull_request;
  async function check(files, expected) {
    f.pr.base.sha = git("rev-parse", "HEAD").trim();
    for (const [name, content] of Object.entries(files)) {
      const file = path.join(cwd, name);
      fs.mkdirSync(path.dirname(file), {recursive: true});
      if (content === null) fs.unlinkSync(file);
      else fs.writeFileSync(file, content);
    }
    git("add", "-A");
    git("commit", "-qm", "change", "--allow-empty");
    event.head.sha = f.pr.head.sha = git("rev-parse", "HEAD").trim();
    assert.equal(await skip(), expected, JSON.stringify(files));
  }

  await check({}, false);
  await check({"intro.MD": "a", "docs/a b\n.MdX": "b"}, true);
  const docsBase = f.pr.base.sha;
  await check({"intro.MD": "follow-up"}, true);
  f.pr.base.sha = docsBase;
  assert.equal(f.context.payload.action, "synchronize");
  for (const branch of [base, "release/v1.0.0", "sail/v1.0.1"]) {
    f.pr.base.ref = event.base.ref = branch;
    assert.equal(await skip(), true, branch);
  }
  f.pr.base.ref = event.base.ref = base;

  const requestDuringFetch = (cmd, ...args) => {
    if (cmd !== "fetch") return git(cmd, ...args);
    f.pr.labels = [{name: "run-ci-ppu"}];
  };
  assert.equal(await approved.canSkipPpu(f, requestDuringFetch), false);
  assert.equal(await skip(), false); // A rerun of finish must see the new label.
  f.pr.labels = [];
  gate.outputs.reason = "stale_label";
  assert.equal(await skip(), false);
  gate.outputs.reason = "missing_label";
  f.needs["release-v100"].result = "failure";
  assert.equal(await skip(), false);
  f.needs["release-v100"].result = "skipped";

  await check({"intro.MD": null, "guide.rst": "a"}, true);
  await check({"guide.rst": null, "tool.py": "a"}, false);
  await check({"tool.py": null, "guide.md": "a"}, false);
  await check({"guide.md": null}, true);
  await check({"README.md": "doc", ".github/workflows/lint.yml": "ci"}, false);
  const releaseBase = f.pr.base.sha;
  await check({"README.md": "more docs"}, true);
  f.github.rest.repos.getBranch = async () => ({data: {commit: {sha: releaseBase}}});
  f.pr.stack = {base: {ref: "release/v1.0.0"}};
  assert.equal(await skip(), false); // The parent changed CI.
  delete f.pr.stack;
  await check({"requirements.txt": "dep"}, false);
  await check({"image.md": "binary\0data"}, false);
  await check({"image.md": null}, false);
  fs.symlinkSync("README.md", path.join(cwd, "link.md"));
  await check({}, false);
  fs.chmodSync(path.join(cwd, "README.md"), 0o755);
  await check({}, false);
});

function fastSanityFixture(branch = base, lane = "fast_sanity") {
  const f = fixture(lane === "e2e-perf" ? "run-ci-ppu-e2e-perf" : "run-ci-ppu");
  const target = branch === base ? "release-v0523" : branch === "sail/v1.0.1" ? "sail-v101" : "release-v100";
  f.pr.base.ref = f.context.payload.pull_request.base.ref = branch;
  f.context.runId = 821;
  const child = lane === "e2e-perf" ? "ppu-e2e-perf" : "ppu-fast-sanity";
  const model = lane === "e2e-perf" ? "E2E Performance" : "Fast Sanity";
  const finish = lane === "e2e-perf" ? "pr-test-ppu-e2e-perf-finish" : "pr-test-ppu-finish";
  const jobs = [finish, child + " / plan", child + " / " + model + " (qwen)", "ppu-build"]
    .map(name => ({
      name: target + " / " + name, run_attempt: 1, head_sha: other, status: "completed", conclusion: "success",
    }));
  jobs[2].steps = ["Fetch exact candidate bundle", "Upload checked public evidence"]
    .map(name => ({name, conclusion: "success"}));
  if (target === "sail-v101") jobs[2].steps.push({name: "Check candidate download", conclusion: "success"});
  jobs[3].steps = [{name: "Upload PPU wheels", conclusion: "success"}];
  const artifacts = [{name: "ppu-wheels-821-1-" + head, expired: false, size_in_bytes: 2048}];
  const attemptCalls = [];
  const calls = {attemptCalls, getWorkflowRun: 0};
  f.github.rest.actions = {
    listJobsForWorkflowRun: Symbol("run jobs"),
    listJobsForWorkflowRunAttempt: Symbol("attempt jobs"),
    listWorkflowRunArtifacts: Symbol("run artifacts"),
    getWorkflowRun: async args => {
      assert.deepEqual(args, {...f.context.repo, run_id: 821});
      calls.getWorkflowRun += 1;
      return {data: {run_attempt: Math.max(1, ...jobs.map(job => job.run_attempt || 1))}};
    },
  };
  const paginate = f.github.paginate;
  f.github.paginate = async (route, args) => {
    if (route === f.github.rest.actions.listWorkflowRunArtifacts) {
      const {name, ...options} = args;
      assert.deepEqual(options, {...f.context.repo, run_id: 821, per_page: 100});
      assert.equal(typeof name, "string");
      return artifacts.filter(artifact => artifact.name === name);
    }
    if (route === f.github.rest.actions.listJobsForWorkflowRun) {
      assert.fail("listJobsForWorkflowRun(filter=all) must not be used");
    }
    if (route !== f.github.rest.actions.listJobsForWorkflowRunAttempt) return paginate(route, args);
    assert.ok(Number.isInteger(args.attempt_number) && args.attempt_number >= 1);
    assert.deepEqual(args, {
      ...f.context.repo, run_id: 821, attempt_number: args.attempt_number, per_page: 50,
    });
    attemptCalls.push(args.attempt_number);
    return jobs.filter(job => job.run_attempt === args.attempt_number);
  };
  f.needs = {
    "pr-gate": {result: "success", outputs: {approved: "true", sha: head, target_branch: branch, push_id: "101"}},
    [target]: {result: "success"},
  };
  if (lane === "e2e-perf") {
    f.needs["plan-performance"] = {result: "success", outputs: {has_cases: "true"}};
  }
  if (target !== "release-v0523" && lane === "fast_sanity") {
    f.needs["plan-model-sanity"] = {result: "success", outputs: {
      source: head, push_id: "101", attempt: "1", count: "0", matrix: "[]",
    }};
  }
  return {...f, lane, jobs, artifacts, target, calls};
}

test("all target branches require successful PPU execution on the approved head", async () => {
  for (const branch of [base, "release/v1.0.0", "sail/v1.0.1"]) {
    await requireFastSanity(fastSanityFixture(branch));
  }
});

test("performance approval remains current-head, label-specific and PR-only", async () => {
  const f = fixture("run-ci-ppu-e2e-perf");
  f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
  assert.deepEqual(await approved.resolve(f), expectedPrApproval("release/v1.0.0", f.label));
  for (const change of [
    f => { f.pr.draft = true; },
    f => { f.pr.state = "closed"; },
    f => { f.pr.labels = [{name: "run-ci-ppu"}]; },
    f => { f.timeline[0].label.name = "run-ci-ppu"; },
    f => { f.timeline[0].actor.login = "contributor"; },
    f => { f.timeline.push({...f.timeline[0], event: "unlabeled"}); },
    f => { f.pr.head.sha = other; },
    f => { f.change.timestamp = f.timeline[0].created_at; },
    f => { f.change.after = other; },
    f => { f.pr.base.ref = "main"; },
  ]) {
    const denied = fixture("run-ci-ppu-e2e-perf");
    denied.pr.base.ref = denied.context.payload.pull_request.base.ref = "release/v1.0.0";
    change(denied);
    assert.deepEqual(await approved.resolve(denied), {approved: false, sha: ""}, String(change));
  }
  for (const eventName of ["push", "schedule", "workflow_dispatch", "workflow_call"]) {
    assert.deepEqual(await approved.resolve({...f, context: {...f.context, eventName}}), {approved: false, sha: ""});
  }
});

test("performance and multi-node approvals reject changes during the permission lookup", async t => {
  for (const [name, update] of [
    ["label removed", f => {
      f.pr.labels = [];
      f.timeline.push({...f.timeline[0], event: "unlabeled"});
    }],
    ["label reapplied", f => {
      f.timeline.push({...f.timeline[0], event: "unlabeled", id: 2}, {...f.timeline[0], id: 3});
    }],
    ["head changed", f => { f.pr.head.sha = other; }],
  ]) {
    for (const label of ["run-ci-ppu-e2e-perf", "run-ci-ppu-multinode"]) {
      await t.test(`${label}: ${name}`, async () => {
        const f = fixture(label);
        f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
        f.timeline[0].id = 1;
        f.github.rest.pulls.get = async () => ({data: structuredClone(f.pr)});
        const permission = f.github.rest.repos.getCollaboratorPermissionLevel;
        f.github.rest.repos.getCollaboratorPermissionLevel = async args => {
          const result = await permission(args);
          update(f);
          return result;
        };
        assert.deepEqual(await approved.resolve({...f, includeReason: true}), {
          approved: false, sha: "", reason: "pr_metadata_mismatch",
        });
      });
    }
  }
});

test("a maintainer slash approval does not refresh a stale performance label", async () => {
  const f = fastSanityFixture("release/v1.0.0", "e2e-perf");
  f.change.timestamp = "2026-11-20T10:02:00Z";
  f.comments.push({
    body: "/approve-ci", node_id: "approval-comment", user: {login: "maintainer"},
    created_at: "2026-11-20T10:03:00Z",
  });
  assert.deepEqual(await approved.resolve({...f, includeReason: true}), {
    approved: false, sha: "", reason: "stale_label",
  });
});

test("each lane requires its own successful child, model, finish and approval evidence", async () => {
  for (const lane of ["fast_sanity", "e2e-perf"]) {
    await requireFastSanity(fastSanityFixture("release/v1.0.0", lane));
    for (const change of [
      f => { f.needs["pr-gate"].outputs.sha = other; },
      f => { delete f.needs["pr-gate"]; },
      f => { f.jobs.splice(2, 1); },
      f => { f.jobs[0].name = f.jobs[0].name.replace(/pr-test-ppu[^ ]*-finish/, "wrong-lane-finish"); },
      f => { f.jobs[2].name = f.jobs[2].name.replace(/Fast Sanity|E2E Performance/, "Model Sanity"); },
      f => { f.jobs.push({...f.jobs[2], name: f.jobs[2].name.replace(/Fast Sanity|E2E Performance/, "Model Sanity")}); },
      f => { f.jobs[2].steps[1].conclusion = "skipped"; },
      f => { f.artifacts[0].name += "wrong-sha"; },
      f => { f.pr.labels = [{name: f.label === "run-ci-ppu" ? "run-ci-ppu-e2e-perf" : "run-ci-ppu"}]; },
    ]) {
      const f = fastSanityFixture("release/v1.0.0", lane);
      change(f);
      await assert.rejects(requireFastSanity(f), /PPU|Sanity|Performance|approval/, String(change));
    }
    for (const index of [0, 1, 2, 3]) {
      for (const conclusion of ["failure", "cancelled", "skipped", null]) {
        const f = fastSanityFixture("release/v1.0.0", lane);
        f.jobs[index].conclusion = conclusion;
        await assert.rejects(requireFastSanity(f), /PPU|Sanity|Performance/);
      }
    }
    const f = fastSanityFixture("release/v1.0.0", lane);
    const otherLane = fastSanityFixture("release/v1.0.0", lane === "fast_sanity" ? "e2e-perf" : "fast_sanity");
    f.jobs.push(...otherLane.jobs.slice(0, 3).map(job => ({...job, conclusion: "failure"})));
    await requireFastSanity(f);
    const wrong = fastSanityFixture("release/v1.0.0", lane);
    wrong.jobs.splice(0, wrong.jobs.length, ...otherLane.jobs);
    await assert.rejects(requireFastSanity(wrong), /did not complete/);
  }
});

test("unknown lanes fail closed", async () => {
  for (const lane of ["", null, "perf", "model_sanity", "FAST_SANITY", {}, []]) {
    const f = fastSanityFixture("release/v1.0.0");
    await assert.rejects(requireFastSanity({...f, lane}), /Unsupported PPU lane/);
    assert.deepEqual(f.calls.attemptCalls, []);
  }
  const defaultLane = fastSanityFixture();
  delete defaultLane.lane;
  await requireFastSanity(defaultLane);
});

test("only an approved and successfully computed empty performance plan can skip execution", async () => {
  const f = fastSanityFixture(base, "e2e-perf");
  const plan = f.needs["plan-performance"];
  f.needs[f.target].result = "skipped";
  f.needs["release-v100"] = {result: "success"};
  await assert.rejects(requireFastSanity(f), /release\/v0.5.23 did not run E2E Performance/);
  delete f.needs["release-v100"];

  plan.outputs.has_cases = "false";
  assert.equal(await requireFastSanity(f), "no-cases");
  plan.result = "failure";
  await assert.rejects(requireFastSanity(f), /could not determine/);
  plan.result = "success";
  f.pr.labels = [];
  await assert.rejects(requireFastSanity(f), /approval or target branch changed/);
  assert.deepEqual(f.calls.attemptCalls, []);
});

test("performance partial reruns preserve wheel identity but reject carried models after a new plan", async () => {
  const f = fastSanityFixture("release/v1.0.0", "e2e-perf");
  for (const job of f.jobs) {
    job.started_at = "2026-12-04T00:01:00Z";
    job.completed_at = "2026-12-04T00:01:30Z";
  }
  f.jobs.push(...f.jobs.map(job => ({...job, run_attempt: 2})));
  await requireFastSanity({...f, runAttempt: 2});
  const fresh = f.jobs.filter(job => job.run_attempt === 2).map(job => ({...job, run_attempt: 3}));
  for (const job of fresh.slice(0, 2)) {
    job.started_at = "2026-12-04T00:03:00Z";
    job.completed_at = "2026-12-04T00:03:30Z";
  }
  f.jobs.push(...fresh);
  await assert.rejects(requireFastSanity({...f, runAttempt: 3}), /every E2E Performance model/);
  fresh[2].started_at = "2026-12-04T00:03:00Z";
  fresh[2].completed_at = "2026-12-04T00:03:30Z";
  await requireFastSanity({...f, runAttempt: 3});
  assert.equal(f.artifacts[0].name, "ppu-wheels-821-1-" + head);
});

test("retrying a failed model consumes the wheel from the build's original attempt", async () => {
  const f = fastSanityFixture();
  const [summary, plan, model, build] = f.jobs;
  // Times from Actions run 44685005679. Carried jobs have new IDs and identical execution intervals.
  Object.assign(build, {id: 136117838321, started_at: "2026-11-20T06:07:51Z", completed_at: "2026-11-20T06:16:57Z"});
  Object.assign(plan, {started_at: "2026-11-20T06:21:19Z", completed_at: "2026-11-20T06:21:25Z"});
  Object.assign(model, {started_at: "2026-11-20T07:20:52Z", completed_at: "2026-11-20T07:29:33Z", conclusion: "failure"});
  Object.assign(summary, {started_at: "2026-11-20T07:54:57Z", completed_at: "2026-11-20T07:55:00Z", conclusion: "failure"});
  const passedModel = {
    ...model, name: f.target + " / ppu-fast-sanity / Fast Sanity (deepseek-v4-flash)",
    started_at: "2026-11-20T06:28:13Z", completed_at: "2026-11-20T06:38:08Z", conclusion: "success",
  };
  f.jobs.push(passedModel);
  f.jobs.unshift(
    {...summary, run_attempt: 2, started_at: "2026-11-20T08:49:49Z", completed_at: "2026-11-20T08:49:51Z", conclusion: "success"},
    {...model, run_attempt: 2, started_at: "2026-11-20T08:39:21Z", completed_at: "2026-11-20T08:48:11Z", conclusion: "success"},
    {...plan, run_attempt: 2},
    {...build, id: 136173070353, run_attempt: 2},
    {...passedModel, run_attempt: 2},
  );
  await requireFastSanity(f);
  // Rerunning only the top-level report keeps all delegated results and the same wheel.
  f.jobs.push(...f.jobs.filter(job => job.run_attempt === 2).map(job => ({...job, run_attempt: 3})));
  await requireFastSanity(f);
});

test("a fresh build requires matching wheels and fresh model results for its plan", async () => {
  const f = fastSanityFixture();
  for (const job of f.jobs) {
    job.started_at = "2026-11-20T06:07:51Z";
    job.completed_at = "2026-11-20T06:16:57Z";
  }
  const oldModel = {...f.jobs[2], name: f.jobs[2].name.replace("qwen", "minimax")};
  f.jobs.push(oldModel);
  const rerun = f.jobs.map(job => ({
    ...job, run_attempt: 2, started_at: "2026-11-20T08:39:21Z", completed_at: "2026-11-20T08:48:11Z",
  }));
  f.jobs.push(...rerun);
  await assert.rejects(requireFastSanity(f), /wheel bundle is missing/);
  f.artifacts.push({...f.artifacts[0], name: "ppu-wheels-821-2-" + head});
  await requireFastSanity(f);
  Object.assign(rerun.at(-1), {started_at: oldModel.started_at, completed_at: oldModel.completed_at});
  await assert.rejects(requireFastSanity(f), /every Fast Sanity model/);
});

test("approval and the delegated job alone cannot satisfy the release check", async () => {
  for (const change of [
    f => { f.needs["pr-gate"].outputs.approved = "false"; },
    f => { f.needs["pr-gate"].result = "cancelled"; },
    f => { f.needs["pr-gate"].outputs.sha = other; },
    f => { delete f.needs["pr-gate"].outputs.target_branch; },
    f => { f.needs["pr-gate"].outputs.target_branch = "release/v1.0.0"; },
    f => { f.needs[f.target].result = "skipped"; },
    f => { f.jobs.length = 0; },
    f => { f.jobs.splice(2, 1); },
    f => { f.jobs[0].conclusion = "skipped"; },
    f => { f.jobs[3].conclusion = "skipped"; },
    f => { f.jobs[3].steps[0].conclusion = "skipped"; },
    f => { f.artifacts.length = 0; },
    f => { f.artifacts[0].name = "ppu-wheels-821-1-" + other; },
    f => { f.artifacts[0].name = "ppu-wheels-821-2-" + head; },
    f => { f.artifacts[0].expired = true; },
    f => { f.artifacts[0].size_in_bytes = 0; },
    f => { f.jobs[2].steps[0].conclusion = "skipped"; },
    f => { f.jobs[2].steps[1].conclusion = "skipped"; },
    f => { f.jobs[2].name = f.jobs[2].name.replace("Fast Sanity", "Model Sanity"); },
    f => { f.jobs.push({...f.jobs[2], run_attempt: 2, conclusion: "failure"}); },
    f => { f.jobs[2].run_attempt = 2; }, // The old summary predates the new model job.
    f => { f.jobs.push({...f.jobs[0], name: f.target + " / ppu-fast-sanity", run_attempt: 2, conclusion: "skipped"}); },
    f => { f.jobs[0].run_attempt = f.jobs[1].run_attempt = 2; }, // A new plan has no model results yet.
    f => { f.pr.head.sha = other; },
    f => { f.pr.labels.pop(); },
  ]) {
    const f = fastSanityFixture();
    change(f);
    await assert.rejects(requireFastSanity(f), /PPU|Fast Sanity|approval/, String(change));
  }
});

test("explicit runAttempt paginates all attempts per attempt without calling getWorkflowRun or filter=all", async () => {
  const f = fastSanityFixture("release/v1.0.0");
  const [summary, plan, modelA, build] = f.jobs;
  Object.assign(build, {id: 101, started_at: "2026-11-30T10:47:09Z", completed_at: "2026-11-30T10:59:57Z"});
  Object.assign(plan, {id: 102, started_at: "2026-11-30T11:00:10Z", completed_at: "2026-11-30T11:02:27Z"});
  Object.assign(modelA, {
    id: 103, name: f.target + " / ppu-fast-sanity / Fast Sanity (deepseek-v4-flash)",
    started_at: "2026-11-30T11:41:36Z", completed_at: "2026-11-30T12:06:35Z", conclusion: "success",
  });
  const modelB = {
    ...modelA, id: 104, name: f.target + " / ppu-fast-sanity / Fast Sanity (deepseek-v4-pro)",
    started_at: "2026-11-30T11:45:00Z", completed_at: "2026-11-30T11:55:00Z", conclusion: "failure",
  };
  Object.assign(summary, {
    id: 105, started_at: "2026-11-30T12:12:00Z", completed_at: "2026-11-30T12:12:05Z", conclusion: "failure",
  });
  f.jobs.push(modelB);

  for (let attempt = 2; attempt <= 11; attempt++) {
    f.jobs.push(
      {...build, id: 1000 + attempt * 10 + 1, run_attempt: attempt},
      {...plan, id: 1000 + attempt * 10 + 2, run_attempt: attempt},
      {...modelA, id: 1000 + attempt * 10 + 3, run_attempt: attempt},
      attempt < 7
        ? {...modelB, id: 1000 + attempt * 10 + 4, run_attempt: attempt}
        : {
            ...modelB, id: 1000 + attempt * 10 + 4, run_attempt: attempt,
            started_at: "2026-12-01T01:56:04Z", completed_at: "2026-12-01T02:07:50Z", conclusion: "success",
          },
      attempt < 7
        ? {...summary, id: 1000 + attempt * 10 + 5, run_attempt: attempt}
        : {
            ...summary, id: 1000 + attempt * 10 + 5, run_attempt: attempt,
            started_at: "2026-12-01T02:08:00Z", completed_at: "2026-12-01T02:08:03Z", conclusion: "success",
          },
    );
  }

  await requireFastSanity({...f, runAttempt: 11});
  assert.equal(f.calls.getWorkflowRun, 0);
  assert.deepEqual(f.calls.attemptCalls, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
});

test("omitted runAttempt falls back to getWorkflowRun and fetches all attempts", async () => {
  const f = fastSanityFixture();
  const [summary, plan, model, build] = f.jobs;
  Object.assign(build, {started_at: "2026-11-20T06:07:51Z", completed_at: "2026-11-20T06:16:57Z"});
  Object.assign(plan, {started_at: "2026-11-20T06:21:19Z", completed_at: "2026-11-20T06:21:25Z"});
  Object.assign(model, {started_at: "2026-11-20T07:20:52Z", completed_at: "2026-11-20T07:29:33Z"});
  Object.assign(summary, {started_at: "2026-11-20T07:54:57Z", completed_at: "2026-11-20T07:55:00Z"});
  f.jobs.push(...f.jobs.map(job => ({...job, run_attempt: 2})));

  await requireFastSanity(f);
  assert.equal(f.calls.getWorkflowRun, 1);
  assert.deepEqual(f.calls.attemptCalls, [1, 2]);
});

test("invalid runAttempt fails closed", async () => {
  for (const runAttempt of [0, -1, Number.NaN, 1.5, "abc"]) {
    const f = fastSanityFixture();
    await assert.rejects(
      requireFastSanity({...f, runAttempt}),
      /Invalid workflow run attempt/,
      String(runAttempt),
    );
  }
  for (const data of [{run_attempt: 0}, {}]) {
    const f = fastSanityFixture();
    f.github.rest.actions.getWorkflowRun = async () => ({data});
    await assert.rejects(requireFastSanity(f), /Unable to determine workflow run attempt/);
  }
});

test("reject stale, missing and withdrawn approvals", async () => {
  for (const update of [
    f => { f.pr.draft = true; },
    f => { f.pr.state = "closed"; },
    f => { f.pr.labels = [{name: "run-ci"}]; },
    f => { f.pr.labels.pop(); },
    f => { f.pr.base.ref = "main"; },
    f => { f.pr.head.sha = other; },
    f => { f.pr.head.repo.id++; },
    f => { f.ref = other; },
    f => { f.change.after = other; },
    f => { f.change.timestamp = f.timeline[0].created_at; },
    f => { f.change.timestamp = "2026-11-21T00:00:00Z"; },
    f => { f.change.timestamp = null; },
    f => { f.timeline.length = 0; },
    f => { f.timeline.push({...f.timeline[0], event: "unlabeled"}); },
    f => { f.timeline.push({...f.timeline[0], actor: {login: "contributor"}}); },
  ]) {
    const f = fixture();
    update(f);
    assert.equal(await approved(f), false, String(update));
  }
});

test("stacked PRs resolve target branch from stack root and stay TOCTOU-checked", async () => {
  for (const stackRoot of [base, "release/v1.0.0"]) {
    for (const label of ["run-ci-ppu", "run-ci-ppu-nightly"]) {
      const f = fixture(label);
      f.pr.base.ref = f.context.payload.pull_request.base.ref = "feat/dcp-bf16-candidates";
      f.pr.stack = {base: {ref: stackRoot}};
      f.context.payload.pull_request.stack = {base: {ref: stackRoot}};

      assert.deepEqual(await approved.resolve(f), expectedPrApproval(stackRoot, label));

      // Mismatch between webhook payload stack root and live PR stack root must fail closed.
      f.context.payload.pull_request.stack = {base: {ref: "main"}};
      assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
      f.context.payload.pull_request.stack = {base: {ref: stackRoot}};
    }

    // Unrequested stacked PR stays required on both release branches.
    const unrequested = fixture("run-ci-ppu");
    unrequested.pr.base.ref = unrequested.context.payload.pull_request.base.ref = "feat/dcp-bf16-candidates";
    unrequested.pr.stack = {base: {ref: stackRoot}};
    unrequested.context.payload.action = "opened";
    unrequested.pr.labels = unrequested.context.payload.pull_request.labels = [];
    assert.deepEqual(await approved.resolve(unrequested), {approved: false, sha: ""});
  }

  // Stacked PR Fast Sanity succeeds when dispatched to the stack root target branch.
  for (const stackRoot of [base, "release/v1.0.0"]) {
    const f = fastSanityFixture(stackRoot);
    f.pr.base.ref = f.context.payload.pull_request.base.ref = "feat/dcp-bf16-candidates";
    f.pr.stack = {base: {ref: stackRoot}};
    await requireFastSanity(f);

    // Changing or removing the stack root mid-run must fail the final re-verification.
    const moved = fastSanityFixture(stackRoot);
    moved.pr.base.ref = moved.context.payload.pull_request.base.ref = "feat/dcp-bf16-candidates";
    moved.pr.stack = {base: {ref: stackRoot === base ? "release/v1.0.0" : base}};
    await assert.rejects(requireFastSanity(moved), /target branch changed/);

    const detached = fastSanityFixture(stackRoot);
    detached.pr.base.ref = detached.context.payload.pull_request.base.ref = "feat/dcp-bf16-candidates";
    detached.pr.stack = null;
    await assert.rejects(requireFastSanity(detached), /target branch changed/);
  }

  // Non-stacked feature PRs and stacks targeting unsupported branches remain denied.
  for (const stack of [null, undefined, {base: {ref: "main"}}, {base: {ref: "yuhe/v1.0.0"}}]) {
    const f = fixture("run-ci-ppu");
    f.pr.base.ref = f.context.payload.pull_request.base.ref = "feat/dcp-bf16-candidates";
    f.pr.stack = stack;
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
  }

  // Stack root takes strict precedence over a whitelisted direct base, malformed stack fails closed,
  // and explicit eventPR.stack=null mismatch is rejected.
  const overridden = fixture("run-ci-ppu");
  overridden.pr.base.ref = overridden.context.payload.pull_request.base.ref = "release/v1.0.0";
  overridden.pr.stack = {base: {ref: "main"}};
  overridden.context.payload.pull_request.stack = {base: {ref: "main"}};
  assert.deepEqual(await approved.resolve(overridden), {approved: false, sha: ""});

  const malformed = fixture("run-ci-ppu");
  malformed.pr.base.ref = malformed.context.payload.pull_request.base.ref = base;
  malformed.pr.stack = {};
  assert.deepEqual(await approved.resolve(malformed), {approved: false, sha: ""});

  const eventNullStack = fixture("run-ci-ppu");
  eventNullStack.pr.base.ref = eventNullStack.context.payload.pull_request.base.ref = "feat/dcp-bf16-candidates";
  eventNullStack.pr.stack = {base: {ref: base}};
  eventNullStack.context.payload.pull_request.stack = null;
  assert.deepEqual(await approved.resolve(eventNullStack), {approved: false, sha: ""});

  const liveNullStack = fixture("run-ci-ppu");
  liveNullStack.pr.base.ref = liveNullStack.context.payload.pull_request.base.ref = base;
  liveNullStack.pr.stack = null;
  liveNullStack.context.payload.pull_request.stack = {base: {ref: base}};
  assert.deepEqual(await approved.resolve(liveNullStack), {approved: false, sha: ""});
});

test("same-repo dispatch binds the tested revision and checks both actors", async t => {
  const f = fixture();
  f.context.eventName = "workflow_dispatch";
  f.context.ref = "refs/heads/validation";
  f.context.sha = head;
  f.context.actor = "maintainer";
  // Node's test runner isolates this file's process.
  const original = process.env.GITHUB_TRIGGERING_ACTOR;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = original;
  });
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  assert.equal(await approved({...f, ref: head}), true);
  assert.equal(await approved({...f, ref: other}), false);
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.equal(await approved(f), false);
  f.context.actor = "contributor";
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  assert.equal(await approved(f), false);
});

test("a protected main schedule can call the protected release workflow", async t => {
  const f = fixture();
  const original = process.env.GITHUB_REF_PROTECTED;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_REF_PROTECTED;
    else process.env.GITHUB_REF_PROTECTED = original;
  });
  f.context.ref = "refs/heads/main";
  f.context.eventName = "schedule";
  process.env.GITHUB_REF_PROTECTED = "true";
  assert.equal(await approved({...f, ref: base}), true);
  assert.equal(await approved({...f, ref: "release/unprotected"}), false);
  f.context.eventName = "push";
  assert.equal(await approved({...f, ref: f.context.sha}), true);
  assert.equal(await approved({...f, ref: base}), false);
  process.env.GITHUB_REF_PROTECTED = "false";
  assert.equal(await approved(f), false);
  for (const eventName of ["issue_comment", "pull_request", "workflow_run"]) {
    f.context.eventName = eventName;
    assert.equal(await approved(f), false);
  }
});

test("default branch sail_ci_cd schedule can call protected release branches and denies retired yuhe/v1.0.0", async t => {
  const f = fixture("run-ci-ppu-nightly");
  const original = process.env.GITHUB_REF_PROTECTED;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_REF_PROTECTED;
    else process.env.GITHUB_REF_PROTECTED = original;
  });
  f.repo.defaultBranch = "sail_ci_cd";
  f.context.ref = "refs/heads/sail_ci_cd";
  f.context.eventName = "schedule";
  process.env.GITHUB_REF_PROTECTED = "false";
  assert.equal(await approved({...f, ref: base}), true);
  assert.equal(await approved({...f, ref: "release/v1.0.0"}), true);
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), false);
  assert.equal(await approved({...f, ref: "release/unprotected"}), false);
  assert.equal(await approved({...f, ref: "feature/untrusted"}), false);

  // Reject when sail_ci_cd is not the repository default branch.
  f.repo.defaultBranch = "main";
  assert.equal(await approved({...f, ref: "release/v1.0.0"}), false);
  f.repo.defaultBranch = "sail_ci_cd";

  // Reject when sail_ci_cd activity actor lacks write access or SHA mismatches.
  f.branchActivity["refs/heads/sail_ci_cd"].actor.login = "contributor";
  assert.equal(await approved({...f, ref: "release/v1.0.0"}), false);
  f.branchActivity["refs/heads/sail_ci_cd"].actor.login = "maintainer";
  f.branchActivity["refs/heads/sail_ci_cd"].after = head;
  assert.equal(await approved({...f, ref: "release/v1.0.0"}), false);
});

test("resolve returns pinned target SHA and admits nested schedule SHA but rejects unapproved SHA", async t => {
  const f = fixture("run-ci-ppu");
  const original = process.env.GITHUB_REF_PROTECTED;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_REF_PROTECTED;
    else process.env.GITHUB_REF_PROTECTED = original;
  });
  f.repo.defaultBranch = "sail_ci_cd";
  f.context.ref = "refs/heads/sail_ci_cd";
  f.context.eventName = "schedule";
  process.env.GITHUB_REF_PROTECTED = "false";

  const v0523Gate = await approved.resolve({...f, ref: base});
  assert.deepEqual(v0523Gate, {approved: true, sha: head});
  const nestedV0523Gate = await approved.resolve({...f, ref: v0523Gate.sha});
  assert.deepEqual(nestedV0523Gate, {approved: true, sha: head});

  const releaseGate = await approved.resolve({...f, ref: "release/v1.0.0"});
  assert.deepEqual(releaseGate, {approved: true, sha: v100Sha});
  const nestedReleaseGate = await approved.resolve({...f, ref: releaseGate.sha});
  assert.deepEqual(nestedReleaseGate, {approved: true, sha: v100Sha});

  // Unapproved 40-char SHA must fail closed.
  const unapprovedSha = "d".repeat(40);
  assert.deepEqual(await approved.resolve({...f, ref: unapprovedSha}), {approved: false, sha: ""});
});

test("default branch sail_ci_cd workflow_dispatch can target protected release branches for write actors only and denies yuhe/v1.0.0", async t => {
  const f = fixture("run-ci-ppu-nightly");
  const original = process.env.GITHUB_TRIGGERING_ACTOR;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = original;
  });
  f.repo.defaultBranch = "sail_ci_cd";
  f.context.eventName = "workflow_dispatch";
  f.context.ref = "refs/heads/sail_ci_cd";
  f.context.sha = other;
  f.context.actor = "maintainer";
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";

  assert.deepEqual(await approved.resolve({...f, ref: base}), {
    approved: true,
    sha: head,
  });
  assert.deepEqual(await approved.resolve({...f, ref: "release/v1.0.0"}), {
    approved: true,
    sha: v100Sha,
  });
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: false,
    sha: "",
  });
  assert.deepEqual(await approved.resolve({...f, ref: "feature/untrusted"}), {
    approved: false,
    sha: "",
  });
  assert.deepEqual(await approved.resolve({...f, ref: "d".repeat(40)}), {
    approved: false,
    sha: "",
  });

  // Non-default branch dispatch cannot cross-target release/v1.0.0.
  f.repo.defaultBranch = "main";
  assert.deepEqual(await approved.resolve({...f, ref: "release/v1.0.0"}), {
    approved: false,
    sha: "",
  });
  f.repo.defaultBranch = "sail_ci_cd";

  // Unauthorized actor or triggering actor must be denied.
  f.context.actor = "contributor";
  assert.deepEqual(await approved.resolve({...f, ref: "release/v1.0.0"}), {
    approved: false,
    sha: "",
  });
  f.context.actor = "maintainer";
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(await approved.resolve({...f, ref: "release/v1.0.0"}), {
    approved: false,
    sha: "",
  });
});

test("allowlisted GitHub App bots can dispatch trusted release targets without weakening PR or feature-branch gates", async t => {
  const f = fixture("run-ci-ppu-nightly");
  const originalActor = process.env.GITHUB_TRIGGERING_ACTOR;
  const originalBots = process.env.PPU_CI_ALLOWED_DISPATCH_BOTS;
  t.after(() => {
    if (originalActor === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = originalActor;
    if (originalBots === undefined) delete process.env.PPU_CI_ALLOWED_DISPATCH_BOTS;
    else process.env.PPU_CI_ALLOWED_DISPATCH_BOTS = originalBots;
  });

  const bot = "trusted-devops-app[bot]";
  // GitHub collaborator permission API returns none/404 for GitHub App bots.
  f.github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => ({
    data: {permission: username === "maintainer" ? "maintain" : "none"},
  });
  f.repo.defaultBranch = "sail_ci_cd";
  f.context.eventName = "workflow_dispatch";
  f.context.ref = "refs/heads/sail_ci_cd";
  f.context.sha = other;
  f.context.actor = bot;
  process.env.GITHUB_TRIGGERING_ACTOR = bot;
  delete process.env.PPU_CI_ALLOWED_DISPATCH_BOTS;

  // Denied by default when not allowlisted.
  assert.deepEqual(await approved.resolve({...f, ref: "release/v1.0.0"}), {
    approved: false,
    sha: "",
  });

  // Allowed for cross-branch trusted target when explicitly allowlisted (case-insensitive).
  const allowlist = ` ${bot.toUpperCase()} , contributor , * `;
  assert.deepEqual(
    await approved.resolve({...f, ref: base, allowedDispatchBots: allowlist}),
    {approved: true, sha: head},
  );
  assert.deepEqual(
    await approved.resolve({...f, ref: "release/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: v100Sha},
  );
  // Denied for retired or untrusted cross-branch targets.
  for (const deniedRef of ["yuhe/v1.0.0", "feature/untrusted"]) {
    assert.deepEqual(
      await approved.resolve({...f, ref: deniedRef, allowedDispatchBots: allowlist}),
      {approved: false, sha: ""},
    );
  }

  // Maintainer rerun of bot-triggered dispatch succeeds; non-write user rerun fails.
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  assert.deepEqual(
    await approved.resolve({...f, ref: "release/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: v100Sha},
  );
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(
    await approved.resolve({...f, ref: "release/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );

  // Non-[bot] entries or wildcards in allowlist must never grant access to humans or unknown bots.
  f.context.actor = "contributor";
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(
    await approved.resolve({...f, ref: "release/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
  f.context.actor = "unknown-app[bot]";
  process.env.GITHUB_TRIGGERING_ACTOR = "unknown-app[bot]";
  assert.deepEqual(
    await approved.resolve({...f, ref: "release/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );

  // Allowlisted bot dispatching directly (ownRef) is permitted on protected release/* branches,
  // but denied on retired yuhe/v1.0.0 and non-release branches even if protected.
  f.context.actor = bot;
  process.env.GITHUB_TRIGGERING_ACTOR = bot;
  f.context.ref = "refs/heads/release/v1.0.0";
  f.context.sha = v100Sha;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: true, sha: v100Sha},
  );
  for (const deniedRef of ["refs/heads/yuhe/v1.0.0", "refs/heads/feature/untrusted"]) {
    f.context.ref = deniedRef;
    f.context.sha = head;
    assert.deepEqual(
      await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
      {approved: false, sha: ""},
    );
  }
  const origGetBranch = f.github.rest.repos.getBranch;
  f.github.rest.repos.getBranch = async ({branch}) => ({
    data: {name: branch, protected: true, commit: {sha: head}},
  });
  f.context.ref = "refs/heads/feature/protected-topic";
  f.context.sha = head;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
  f.context.actor = "maintainer";
  process.env.GITHUB_TRIGGERING_ACTOR = bot;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
  f.github.rest.repos.getBranch = origGetBranch;

  // pull_request_target must never accept bot labels even when bot is in dispatch allowlist.
  const prFixture = fixture("run-ci-ppu");
  prFixture.timeline[0].actor.login = bot;
  prFixture.github.rest.repos.getCollaboratorPermissionLevel = async () => ({
    data: {permission: "none"},
  });
  process.env.PPU_CI_ALLOWED_DISPATCH_BOTS = bot;
  assert.deepEqual(await approved.resolve({...prFixture, allowedDispatchBots: bot}), {
    approved: false,
    sha: "",
  });
});

test("PPU approval works with workload label alone, supports run-ci-ppu-multinode, and rejects obsolete yuhe/v1.0.0 PRs", async () => {
  for (const branch of [base, "release/v1.0.0", "sail/v1.0.1"]) {
    for (const label of ["run-ci-ppu", "run-ci-ppu-nightly", "run-ci-ppu-multinode"]) {
      const single = fixture(label);
      single.pr.base.ref = single.context.payload.pull_request.base.ref = branch;
      assert.deepEqual(await approved.resolve(single), expectedPrApproval(branch, label));

      const dual = fixture(label);
      dual.pr.base.ref = dual.context.payload.pull_request.base.ref = branch;
      dual.pr.labels = [{name: "run-ci"}, {name: label}];
      assert.deepEqual(await approved.resolve(dual), expectedPrApproval(branch, label));

      const runCiOnly = fixture(label);
      runCiOnly.pr.base.ref = runCiOnly.context.payload.pull_request.base.ref = branch;
      runCiOnly.pr.labels = [{name: "run-ci"}];
      assert.equal(await approved(runCiOnly), false);
    }
  }

  const legacyPr = fixture("run-ci-ppu");
  legacyPr.pr.base.ref = legacyPr.context.payload.pull_request.base.ref = "yuhe/v1.0.0";
  assert.deepEqual(await approved.resolve(legacyPr), {approved: false, sha: ""});

  const nonArrayLabels = fixture("run-ci-ppu");
  nonArrayLabels.pr.labels = null;
  nonArrayLabels.context.payload.pull_request.labels = "unexpected";
  assert.deepEqual(await approved.resolve(nonArrayLabels), {approved: false, sha: ""});
});

test("two-event workflow routing ignores subsequent run-ci labeling and isolates run-ci-ppu-multinode", () => {
  const prWorkflow = fs.readFileSync(path.join(ROOT, ".github/workflows/pr-test-ppu.yml"), "utf8");
  const nightlyWorkflow = fs.readFileSync(path.join(ROOT, ".github/workflows/nightly-test-ppu.yml"), "utf8");

  assert.doesNotMatch(prWorkflow, /\["run-ci","run-ci-ppu"\]/);
  assert.match(prWorkflow, /!contains\(fromJSON\('\["run-ci-ppu","run-ci-ppu-e2e-perf"\]'\), github\.event\.label\.name\)\)/);
  assert.match(prWorkflow, /contains\(fromJSON\('\["run-ci-ppu","run-ci-ppu-e2e-perf"\]'\), github\.event\.label\.name\)/);

  assert.doesNotMatch(nightlyWorkflow, /\["run-ci","run-ci-ppu-nightly"/);
  assert.match(nightlyWorkflow, /contains\(fromJSON\('\["run-ci-ppu-nightly","run-ci-ppu-multinode"\]'\), github\.event\.label\.name\)/);
  assert.match(nightlyWorkflow, /format\('multinode-\{0\}', github\.event\.pull_request\.number\)/);
  assert.match(nightlyWorkflow, /pr-gate-multinode:/);
});

test("pr-check-comment appends PPU run-ci-ppu guidance only for PPU target branches on t-head/sglang-for-sail", async () => {
  const failed = [{
    check: {name: "Lint", quoteErrors: false, hint: "Run pre-commit locally."},
    run: {id: 101, html_url: "https://github.com/t-head/sglang-for-sail/actions/runs/101"},
  }];
  for (const pr of [
    {base: {ref: "release/v1.0.0"}},
    {base: {ref: "feat/child"}, stack: {base: {ref: "release/v0.5.23"}}},
  ]) {
    const theadBody = await buildBody(
      {},
      {repo: {owner: "t-head", repo: "sglang-for-sail"}},
      head,
      failed,
      pr,
    );
    assert.match(theadBody, /apply the `run-ci-ppu` label only/);
    assert.match(theadBody, /do not add `run-ci`/);
  }

  for (const pr of [{base: {ref: "sail_ci_cd"}}, {base: {ref: "main"}}, null]) {
    const nonPpuBody = await buildBody(
      {},
      {repo: {owner: "t-head", repo: "sglang-for-sail"}},
      head,
      failed,
      pr,
    );
    assert.doesNotMatch(nonPpuBody, /run-ci-ppu/);
  }

  const upstreamBody = await buildBody(
    {},
    {repo: {owner: "sgl-project", repo: "sglang"}},
    head,
    failed,
    {base: {ref: "release/v1.0.0"}},
  );
  assert.doesNotMatch(upstreamBody, /run-ci-ppu/);
});

test("resolve with includeReason returns specific PR denial reason codes", async () => {
  const cases = [
    ["missing_label", f => { f.pr.labels = []; }],
    ["missing_label_has_run_ci", f => { f.pr.labels = [{name: "run-ci"}]; }],
    ["draft_pr", f => { f.pr.draft = true; }],
    ["draft_pr", f => { f.pr.draft = true; f.pr.labels = []; }],
    ["stale_label", f => { f.change.timestamp = f.timeline[0].created_at; }],
    ["stale_label", f => { f.change.timestamp = "2026-11-21T00:00:00Z"; }],
    ["activity_timestamp_invalid", f => { f.change.timestamp = null; }],
    ["label_actor_not_authorized", f => { f.timeline.push({...f.timeline[0], actor: {login: "contributor"}}); }],
    ["head_moved", f => { f.pr.head.sha = other; }],
    ["pr_not_open", f => { f.pr.state = "closed"; }],
    ["unsupported_target_branch", f => { f.pr.base.ref = f.context.payload.pull_request.base.ref = "main"; }],
    ["missing_label_event", f => { f.timeline.length = 0; }],
    ["missing_label_event", f => { f.timeline.push({...f.timeline[0], event: "unlabeled"}); }],
    ["head_activity_unavailable", f => {
      f.github.request = async () => {
        const err = new Error("Not Found");
        err.status = 404;
        throw err;
      };
    }],
    ["head_activity_unavailable", f => {
      f.github.request = async () => ({data: []});
    }],
    ["head_activity_mismatch", f => { f.change.after = other; }],
    ["pr_metadata_mismatch", f => { f.pr.head.repo.id++; }],
    ["invalid_pr_event", f => { f.ref = other; }],
  ];
  for (const [expectedReason, update] of cases) {
    const f = fixture();
    update(f);
    assert.deepEqual(
      await approved.resolve({...f, includeReason: true}),
      {approved: false, sha: "", reason: expectedReason},
      expectedReason,
    );
    // Default resolve() stays backward-compatible without reason.
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
  }
});

test("requireFastSanity and formatDenialMessage emit actionable messages and sanitize untrusted inputs", async () => {
  const cases = [
    ["missing_label", /does not have the `run-ci-ppu` label/],
    ["missing_label_has_run_ci", /has `run-ci` but is missing `run-ci-ppu`/],
    ["stale_label", /predates the latest push.*remove and re-apply `run-ci-ppu`/],
    ["draft_pr", /is a draft.*Ready for review/],
    ["label_actor_not_authorized", /without repository write permission/],
  ];
  for (const [reason, pattern] of cases) {
    const f = fastSanityFixture();
    f.needs["pr-gate"] = {result: "success", outputs: {approved: "false", sha: "", target_branch: "", reason}};
    await assert.rejects(requireFastSanity(f), pattern, reason);
  }

  const cancelled = fastSanityFixture();
  cancelled.needs["pr-gate"] = {result: "cancelled", outputs: {approved: "false", sha: "", target_branch: ""}};
  await assert.rejects(requireFastSanity(cancelled), /gate was cancelled/);

  const fallback = fastSanityFixture();
  fallback.needs["pr-gate"] = {result: "success", outputs: {approved: "false", sha: "", target_branch: "", reason: "unknown_code"}};
  await assert.rejects(requireFastSanity(fallback), /^Error: Fast Sanity requires fresh run-ci-ppu approval for the current PR head\.$/);

  const midRunStale = fastSanityFixture();
  midRunStale.change.timestamp = "2026-11-21T00:00:00Z";
  await assert.rejects(
    requireFastSanity(midRunStale),
    /PR approval or target branch changed while Fast Sanity was running\. PPU Fast Sanity approval gate .*predates the latest push/,
  );

  // formatDenialMessage ignores untrusted label and sha inputs.
  const sanitized = approved.formatDenialMessage("missing_label", {
    label: "evil`label",
    sha: "not-a-sha",
  });
  assert.match(sanitized, /`run-ci-ppu`/);
  assert.doesNotMatch(sanitized, /evil|not-a-sha/);
  assert.match(approved.formatDenialMessage("missing_label", {label: "run-ci-ppu", sha: head}), new RegExp(`head \\(${head.slice(0, 8)}\\)`));
});

test("requireFastSanity surfaces approval revocation reason when delegated workflow skips", async () => {
  for (const branch of [base, "release/v1.0.0", "sail/v1.0.1"]) {
    // Counterexample: top-level gate approved, then labeler permission downgraded to read so release gate skipped.
    const revoked = fastSanityFixture(branch);
    revoked.jobs.length = 0;
    revoked.github.rest.repos.getCollaboratorPermissionLevel = async () => ({data: {permission: "read"}});
    await assert.rejects(
      requireFastSanity(revoked),
      /PR approval or target branch changed while Fast Sanity was running\. PPU Fast Sanity approval gate: .*without repository write permission.*remove and re-apply `run-ci-ppu`/,
      `counterexample failed for ${branch}`,
    );

    // Control: delegated jobs skipped/missing while approval remains valid still reports incomplete Fast Sanity.
    const validMissingJobs = fastSanityFixture(branch);
    validMissingJobs.jobs.length = 0;
    await assert.rejects(
      requireFastSanity(validMissingJobs),
      /The delegated workflow did not complete Fast Sanity for this PR head\./,
      `control failed for ${branch}`,
    );
  }
});

test("performance approval preserves structured denial reasons and default result shape", async () => {
  const cases = [
    ["missing_label", f => { f.pr.labels = [{name: "run-ci-ppu"}]; }],
    ["missing_label", f => { f.pr.labels = [{name: "run-ci"}]; }],
    ["draft_pr", f => { f.pr.draft = true; f.pr.labels = []; }],
    ["stale_label", f => { f.change.timestamp = f.timeline[0].created_at; }],
    ["label_actor_not_authorized", f => { f.timeline[0].actor.login = "contributor"; }],
    ["head_moved", f => { f.pr.head.sha = other; }],
    ["missing_label_event", f => { f.timeline[0].label.name = "run-ci-ppu"; }],
  ];
  for (const [reason, update] of cases) {
    const f = fastSanityFixture("release/v1.0.0", "e2e-perf");
    update(f);
    assert.deepEqual(await approved.resolve({...f, includeReason: true}), {approved: false, sha: "", reason});
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
  }
  const f = fastSanityFixture("release/v1.0.0", "e2e-perf");
  assert.deepEqual(await approved.resolve({...f, includeReason: true}), {
    approved: true, sha: head, targetBranch: "release/v1.0.0", pushId: "101",
  });
});

test("performance gate diagnostics retain the selected lane and label", async () => {
  for (const [reason, pattern] of [
    ["missing_label", /does not have the `run-ci-ppu-e2e-perf` label/],
    ["stale_label", /predates the latest push.*remove and re-apply `run-ci-ppu-e2e-perf`/],
    ["draft_pr", /is a draft.*Ready for review/],
    ["label_actor_not_authorized", /without repository write permission/],
    ["unknown_code", /^E2E Performance requires fresh run-ci-ppu-e2e-perf approval for the current PR head\.$/],
  ]) {
    const f = fastSanityFixture("release/v1.0.0", "e2e-perf");
    f.needs["pr-gate"] = {result: "success", outputs: {approved: "false", sha: "", reason}};
    await assert.rejects(requireFastSanity(f), error => {
      assert.match(error.message, /E2E Performance/);
      assert.match(error.message, pattern);
      assert.doesNotMatch(error.message, /Fast Sanity/);
      return true;
    });
    assert.deepEqual(f.calls.attemptCalls, []);
  }
  const cancelled = fastSanityFixture("release/v1.0.0", "e2e-perf");
  cancelled.needs["pr-gate"] = {result: "cancelled"};
  await assert.rejects(requireFastSanity(cancelled), /PPU E2E Performance approval gate was cancelled/);
  const missing = fastSanityFixture("release/v1.0.0", "e2e-perf");
  delete missing.needs["pr-gate"];
  await assert.rejects(requireFastSanity(missing), /^Error: E2E Performance requires fresh run-ci-ppu-e2e-perf approval/);
  for (const reason of ["pr_not_open", "unsupported_target_branch", "gate_cancelled"]) {
    const message = approved.formatDenialMessage(reason, {label: "run-ci-ppu-e2e-perf", sha: head});
    assert.match(message, /^PPU E2E Performance approval gate/);
    assert.doesNotMatch(message, /Fast Sanity/);
  }
});

test("performance completion explains live revocation even when delegated jobs are missing", async () => {
  for (const missingJobs of [false, true]) {
    for (const [update, pattern] of [
      [f => { f.pr.labels = [{name: "run-ci-ppu"}]; }, /does not have the `run-ci-ppu-e2e-perf` label/],
      [f => { f.change.timestamp = f.timeline[0].created_at; }, /predates the latest push/],
      [f => { f.timeline[0].actor.login = "contributor"; }, /without repository write permission/],
    ]) {
      const f = fastSanityFixture("release/v1.0.0", "e2e-perf");
      if (missingJobs) f.jobs.length = 0;
      update(f);
      await assert.rejects(requireFastSanity(f), error => {
        assert.match(error.message, /^PR approval or target branch changed while E2E Performance was running\. PPU E2E Performance approval gate/);
        assert.match(error.message, pattern);
        assert.doesNotMatch(error.message, /Fast Sanity/);
        return true;
      });
    }
  }
  const valid = fastSanityFixture("release/v1.0.0", "e2e-perf");
  valid.jobs.length = 0;
  await assert.rejects(requireFastSanity(valid), /^Error: The delegated workflow did not complete E2E Performance for this PR head\.$/);
});


function selectedFixture(branch = "release/v1.0.0") {
  const f = fastSanityFixture(branch);
  const rows = [
    {model: "qwen3.8-flash-next", board: "ZW-M890P", nnodes: 1, ppu_count: 8},
    {model: "glm-5.3-flash-810e-w8a8", board: "OAM-810E", nnodes: 1, ppu_count: 8},
  ];
  const prefix = f.target + " / ppu-model-sanity / ";
  Object.assign(f.needs["plan-model-sanity"].outputs, {count: "2", matrix: JSON.stringify(rows)});
  f.needs[f.target].outputs = {"model-sanity-result": "success"};
  const plan = {...f.jobs[1], name: prefix + "plan",
    steps: [{name: "Require the exact approved PR matrix and wheel", conclusion: "success"}]};
  const cases = rows.map(row => ({...f.jobs[2], name: prefix + `Model Sanity (${row.model})`}));
  f.jobs.push(plan, ...cases);
  return {...f, rows, plan, cases};
}

test("a partial rerun cannot reuse a Copilot timeout from another push of the same SHA", async () => {
  for (const [branch, lane, empty] of [
    [base, "fast_sanity"], ["release/v1.0.0", "fast_sanity"],
    ["release/v1.0.0", "e2e-perf"], ["sail/v1.0.1", "e2e-perf", true],
  ]) {
    const f = fastSanityFixture(branch, lane);
    if (empty) {
      f.needs[f.target].result = "skipped";
      f.needs["plan-performance"].outputs.has_cases = "false";
    }
    const timeout = {timeout_sha: head, timeout_push_id: "101"};
    f.needs["copilot-review-gate"] = {result: "success", outputs: timeout};
    const retry = {...f, runAttempt: 2};
    assert.equal(await requireFastSanity(retry), empty ? "no-cases" : undefined);
    delete timeout.timeout_push_id;
    await assert.rejects(requireFastSanity(retry), /timeout.*push/);
    timeout.timeout_push_id = "101";
    // A fresh label and the same SHA do not transfer the earlier timeout.
    Object.assign(f.change, {id: 103, timestamp: "2026-11-20T10:03:00Z"});
    f.timeline.push(
      {...f.timeline[0], id: 2, event: "unlabeled", created_at: "2026-11-20T10:04:00Z"},
      {...f.timeline[0], id: 3, created_at: "2026-11-20T10:05:00Z"},
    );
    await assert.rejects(requireFastSanity(retry), /previous push/);
    f.needs["pr-gate"].outputs.push_id = "103";
    await assert.rejects(requireFastSanity(retry), /timeout.*push/);
  }
});

test("a fresh approval after a force-push back to the same SHA cannot reuse old evidence", async () => {
  for (const f of [fastSanityFixture("release/v1.0.0"), selectedFixture()]) {
    await requireFastSanity(f);
    const retry = {...f, runAttempt: 2};
    await requireFastSanity(retry); // Same push, only finish reran.
    Object.assign(f.change, {id: 102, after: other, timestamp: "2026-11-20T10:02:00Z"});
    f.pr.head.sha = other;
    await assert.rejects(requireFastSanity(retry));
    Object.assign(f.change, {id: 103, after: head, timestamp: "2026-11-20T10:03:00Z"});
    f.pr.head.sha = head;
    f.timeline.push(
      {...f.timeline[0], id: 2, event: "unlabeled", created_at: "2026-11-20T10:04:00Z"},
      {...f.timeline[0], id: 3, created_at: "2026-11-20T10:05:00Z"},
    );
    await assert.rejects(requireFastSanity(retry), /push/);
    f.needs["pr-gate"].outputs.push_id = "103";
    await assert.rejects(requireFastSanity(retry), /push/);
    Object.assign(f.needs["plan-model-sanity"].outputs, {push_id: "103", attempt: "2"});
    await assert.rejects(requireFastSanity(retry), /build|evidence/);
    // A full rerun on the newly approved push can pass with fresh evidence.
    f.jobs.push(...f.jobs.map(job => ({...job, run_attempt: 2,
      started_at: "2026-11-20T10:06:00Z", completed_at: "2026-11-20T10:07:00Z"})));
    f.artifacts.push({...f.artifacts[0], name: "ppu-wheels-821-2-" + head});
    await requireFastSanity(retry);
  }
});

test("required PR selection fails closed without the push identity or planning attempt", async () => {
  for (const mutate of [
    f => delete f.change.id,
    f => delete f.needs["pr-gate"].outputs.push_id,
    f => delete f.needs["plan-model-sanity"].outputs.push_id,
    f => delete f.needs["plan-model-sanity"].outputs.attempt,
    f => {f.needs["plan-model-sanity"].outputs.attempt = "0";},
  ]) {
    const f = selectedFixture();
    mutate(f);
    await assert.rejects(requireFastSanity(f));
  }
});

test("only a verified empty selection can omit PR Model Sanity", async () => {
  await requireFastSanity(fastSanityFixture("release/v1.0.0"));
  for (const mutate of [
    f => delete f.needs["plan-model-sanity"],
    f => {f.needs["plan-model-sanity"].result = "skipped";},
    f => {f.needs["plan-model-sanity"].outputs.source = other;},
    f => {f.needs["plan-model-sanity"].outputs.matrix = "";},
    f => {f.needs["plan-model-sanity"].outputs.count = "1";},
    f => {f.needs[f.target].outputs = {"model-sanity-result": "success"};},
  ]) {
    const f = fastSanityFixture("release/v1.0.0");
    mutate(f);
    await assert.rejects(requireFastSanity(f));
  }
});

test("required selected policies need exact approved build, jobs and checked evidence", async () => {
  await requireFastSanity(selectedFixture());
  for (const mutate of [
    f => {f.needs["plan-model-sanity"].result = "failure";},
    f => {f.needs["plan-model-sanity"].outputs.matrix = JSON.stringify([f.rows[0], f.rows[0]]);},
    f => delete f.needs[f.target].outputs,
    f => {f.needs[f.target].outputs["model-sanity-result"] = "failure";},
    f => {f.plan.steps = [];},
    f => {f.plan.conclusion = "skipped";},
    f => {f.jobs.pop();},
    f => {f.cases[0].steps = f.cases[0].steps.slice(1);},
    f => {f.cases[1].steps = f.cases[1].steps.slice(0, 1);},
    f => {f.cases[0].name = f.cases[0].name.replace("ppu-model-sanity", "ppu-fast-sanity");},
    ...["failure", "cancelled", "timed_out", "skipped"].map(status => f => {f.cases[0].conclusion = status;}),
  ]) {
    const f = selectedFixture();
    mutate(f);
    await assert.rejects(requireFastSanity(f));
  }
});

test("a retired yuhe-v100 job cannot supply evidence for release-v100", async () => {
  // Nightly may de-duplicate historical jobs across the #616 cutover. The PR
  // gate must match the same dispatcher as the approved build and Fast Sanity.
  for (const kind of ["plan", "case"]) {
    const f = selectedFixture();
    const job = kind === "plan" ? f.plan : f.cases[0];
    job.name = job.name.replace(/^release-v100 \//, "yuhe-v100 /");
    await assert.rejects(requireFastSanity(f), kind === "plan"
      ? /Missing successful Model Sanity execution/
      : /Missing passing Model Sanity evidence/);
  }
});

test("selected Model Sanity retries honor the most recent plan", async () => {
  const f = selectedFixture();
  f.cases[0].conclusion = "failure";
  f.jobs.push({...f.cases[0], run_attempt: 2, conclusion: "success",
    started_at: "2026-12-15T10:01:00Z", completed_at: "2026-12-15T10:02:00Z"});
  await requireFastSanity({...f, runAttempt: 2});
  f.jobs.push({...f.plan, run_attempt: 2,
    started_at: "2026-12-15T10:00:00Z", completed_at: "2026-12-15T10:00:30Z"});
  await assert.rejects(requireFastSanity({...f, runAttempt: 2}), /Missing passing Model Sanity/);
});

test("selected multi-node cases require current run-ci-ppu and checked evidence", async () => {
  const f = selectedFixture();
  f.rows[0].nnodes = 2;
  f.cases[0].name = f.cases[0].name.replace(")", ", 2x8)");
  f.needs["plan-model-sanity"].outputs.matrix = JSON.stringify(f.rows);
  assert.deepEqual(f.pr.labels, [{name: "run-ci-ppu"}]);
  await requireFastSanity(f);
  f.cases[0].conclusion = "failure";
  await assert.rejects(requireFastSanity(f), /Missing passing Model Sanity evidence/);
  f.cases[0].conclusion = "success";
  f.pr.labels = [{name: "run-ci-ppu-multinode"}];
  await assert.rejects(requireFastSanity(f), /PR approval or target branch changed/);
});

test("one bot notice tracks approved multi-node plans without copying PR markup", async () => {
  const {notifyMultinode} = require("./pr_model_sanity.cjs");
  const f = fixture();
  f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
  Object.assign(f.context, {runId: 123, serverUrl: "https://github.com"});
  const single = {model: "single", board: "ZW-M890P", nnodes: 1, ppu_count: 8};
  const multi = {...single, model: "qwen3.8-2.4t-mxfp4", nnodes: 2};
  const reasons = {[multi.model]: {source: "Rules", rule: "Communication changed. @user |\n[link](url)"}};
  const notify = rows => notifyMultinode({...f, rows, reasons, pushId: "101"});
  const marker = "<!-- ppu-pr-model-sanity-multinode -->";
  f.comments.push({id: 1, user: {login: "author", type: "User"}, body: marker});
  const writes = [];
  f.github.rest.issues.createComment = async ({issue_number, body}) => {
    assert.equal(issue_number, 268);
    writes.push("create");
    f.comments.push({id: 2, user: {login: "github-actions[bot]", type: "Bot"}, body});
  };
  f.github.rest.issues.updateComment = async ({comment_id, body}) => {
    assert.equal(comment_id, 2);
    writes.push("update");
    f.comments[1].body = body;
  };
  await notify([]);
  await notify([single]);
  assert.deepEqual(writes, []);
  await notify([single, multi]);
  await notify([multi]);
  assert.deepEqual(writes, ["create"]);
  const body = f.comments[1].body;
  assert.match(body, /qwen3\.8-2\.4t-mxfp4.*ZW-M890P.*2 × 8.*16.*Communication changed/);
  assert.match(body, /actions\/runs\/123/);
  assert.match(body, /No additional label/);
  assert.doesNotMatch(body, /single|@user|\[link\]|run-ci-ppu-multinode/);
  await notify([single]);
  assert.match(f.comments[1].body, /no longer includes/);
  f.change.id = 102;
  await notify([multi]);
  f.change.id = 101;
  f.pr.head.sha = other;
  await notify([multi]);
  assert.deepEqual(writes, ["create", "update"]);
  assert.equal(f.comments[0].body, marker);
});

test("sail/v1.0.1 uses only its own approved PR evidence, including retried downloads", async () => {
  const branch = "sail/v1.0.1";
  const f = selectedFixture(branch);
  await requireFastSanity(f);
  await requireFastSanity(fastSanityFixture(branch, "e2e-perf"));
  const model = f.cases[0];
  model.steps = [
    {name: "Retry fetching the exact candidate bundle", conclusion: "success"},
    {name: "Upload checked public evidence", conclusion: "success"},
  ];
  await assert.rejects(requireFastSanity(f), /Missing passing Model Sanity/);
  model.steps.push({name: "Check candidate download", conclusion: "success"});
  await requireFastSanity(f);
  model.name = model.name.replace("sail-v101", "release-v100");
  await assert.rejects(requireFastSanity(f), /Missing passing Model Sanity/);
  const stale = selectedFixture(branch);
  stale.change.id++;
  await assert.rejects(requireFastSanity(stale), /previous push/);
  const stacked = fixture();
  stacked.pr.stack = {base: {ref: branch}};
  assert.deepEqual(await approved.resolve(stacked), expectedPrApproval(branch, stacked.label));
  stacked.github.rest.repos.getBranch = async () => ({data: {name: branch, protected: false, commit: {sha: head}}});
  assert.equal((await approved.resolve({...stacked, includeReason: true})).reason, "unprotected_target");
  stacked.pr.stack.base.ref = "sail/other";
  assert.equal(await approved(stacked), false);
});

test("sail/v1.0.1 commands ignore the skipped v1.0.0 sibling and recheck their own gate", async () => {
  const f = commandFixture();
  f.pr.base.ref = "sail/v1.0.1";
  await f.post("/tag-and-rerun-ci ppu");
  f.marker.conclusion = "skipped";
  f.jobs.push({name: "release-v100", conclusion: "skipped"});
  await f.post("/rerun-failed-ci ppu");
  assert.deepEqual(f.restarts, [["all", 12], ["failed", 12]]);
  f.jobs.push({name: "sail-v101 / check-changes", conclusion: "skipped"});
  await f.post("/rerun-failed-ci ppu");
  assert.match(f.replies.at(-1), /approve-ci/);
  assert.equal(f.restarts.length, 2);
});

test("the multi-node guard verifies both labels against the same final PR, timeline and push", async () => {
  for (const change of ["none", "remove nightly", "replace nightly", "remove multi", "replace multi", "repush"]) {
    const f = fixture("run-ci-ppu-nightly");
    f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
    const multi = {name: "run-ci-ppu-multinode"};
    f.pr.labels.push(multi);
    f.timeline[0].id = 111;
    f.timeline.push({...f.timeline[0], id: 112, label: multi, actor: {login: "second-approver"}});
    f.context.runId = 42;
    f.github.rest.actions = {getWorkflowRun: async () => ({data: {
      run_attempt: 2, head_sha: head, triggering_actor: {login: "writer"},
    }})};
    f.github.rest.pulls.get = async () => ({data: structuredClone(f.pr)});
    const activity = f.github.request;
    f.github.request = async (...args) => structuredClone(await activity(...args));
    const paginate = f.github.paginate;
    f.github.paginate = async (...args) => structuredClone(await paginate(...args));
    f.github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => {
      if (username === "second-approver") {
        const index = change.endsWith("multi") ? 1 : 0;
        if (change.startsWith("remove")) f.pr.labels.splice(index, 1);
        if (change.startsWith("replace")) f.timeline.push({...f.timeline[index], id: 113});
        if (change === "repush") f.change.id++;
      }
      return {data: {permission: "write"}};
    };
    const denial = await guardAttempt({...f, attempt: 2, requireMultinode: true});
    assert.equal(denial?.reason, change === "none" ? undefined : "approval", change);
  }
});

test("only an explicit release cooldown denial permits a failed gate retry after expiry", async () => {
  for (const change of ["expired", "API failure", "no marker", "wrong step", "outer gate", "missing approval",
    "no longer approved", "executor skipped", "other executor", "cancelled", "still cooling",
    "failure", "timed_out", "cancelled cleanup", "incomplete"]) {
    const f = await retryFixture([]);
    const release = {name: "release-v100 / pr-gate / approval", conclusion: "failure", steps: [
      {name: "Check PPU rerun cooldown", conclusion: "failure"},
      {name: "PPU cooldown denied", conclusion: "success"},
    ]};
    f.jobs.push(release, {name: "release-v100 / check-changes", conclusion: "skipped"});
    const cleanup = {failure: "failure", timed_out: "timed_out", "cancelled cleanup": "cancelled", incomplete: null};
    release.steps.push({name: "Post Run actions/checkout@v4", conclusion: change in cleanup ? cleanup[change] : "success"});
    if (change === "API failure") release.steps[1].conclusion = "skipped";
    if (change === "no marker") release.steps.splice(1, 1);
    if (change === "wrong step") release.steps[0].conclusion = "skipped";
    if (change === "outer gate") f.jobs[0].conclusion = "failure";
    if (change === "missing approval") f.marker.conclusion = "success";
    if (change === "no longer approved") f.comments[0].lastEditedAt = f.comments[0].created_at;
    if (change === "executor skipped") f.jobs.push({name: "release-v100", conclusion: "skipped"});
    if (change === "cancelled") release.conclusion = "cancelled";
    if (change === "other executor") {
      f.pr.base.ref = "sail/v1.0.1";
      for (const job of f.jobs) job.name = job.name.replace("release-v100", "sail-v101");
    }
    const active = change === "still cooling";
    const created_at = new Date(Date.now() - (active ? 5 : 121) * 60_000).toISOString();
    const other = {...f.run, id: 51, created_at, run_started_at: created_at, display_title: "PPU CI for PR #51"};
    f.github.rest.actions.listWorkflowRuns = async () => ({data: {workflow_runs: [other]}});
    f.github.paginate.iterator = async function* () {
      yield {data: [{started_at: created_at, steps: [{name: "Run registered CPU tests", conclusion: "failure"}]}]};
    };
    await f.post("/rerun-failed-ci ppu", change === "other executor" ? "maintainer" : "author");
    assert.deepEqual(f.restarts, change === "expired" ? [["failed", 12]] : [], change);
    if (active) assert.match(f.replies.at(-1), /120 minutes/);
  }
});

test("the slash workflow queues retries by requester as well as by PR", () => {
  const workflow = fs.readFileSync(path.join(ROOT, ".github/workflows/slash-command-handler.yml"), "utf8");
  const queue = workflow.split("\njobs:", 1)[0];
  assert.match(queue, /github.event.issue.pull_request[^]*'ppu-retry-user-\{0\}', github.event.comment.user.id[^]*queue: max/);
  assert.doesNotMatch(queue, /comment\.body/);
  assert.equal(handlePpuCommand.routeCommand("/rerun-fail\u200bed-ci ppu"), "ppu");
  assert.match(workflow, /slash_command:\s+concurrency:\s+group: 'ppu-command-PPU CI for PR #\$\{\{ github.event.issue.number \}\}'/);
});

test("visibility polling retries reads by attempt ID without repeating the accepted POST", async () => {
  for (const status of [404, 500, 502, 503, 504]) {
    const f = await retryFixture([]);
    let polls = 0;
    f.github.rest.actions.getWorkflowRunAttempt = async ({run_id, attempt_number}) => {
      assert.match(f.replies.at(-1), /ppu-rerun 12 2/);
      assert.deepEqual([run_id, attempt_number], [12, 2]);
      if (++polls === 1) throw Object.assign(new Error("not visible"), {status});
      return {data: polls === 2 ? f.run : {...f.run, run_attempt: 2, status: "queued"}};
    };
    await f.post("/rerun-failed-ci ppu", "author");
    assert.deepEqual(f.waits, [1000, 2000]);
    assert.deepEqual(f.restarts, [["failed", 12]]);
    assert.equal(f.replies.length, 1);
  }
});

test("a persistent visibility failure retains one receipt and reports an unverifiable retry", async () => {
  const f = await retryFixture([]);
  f.github.rest.actions.getWorkflowRunAttempt = async () => {
    throw Object.assign(new Error("Bad Gateway"), {status: 502});
  };
  await assert.rejects(f.post("/rerun-failed-ci ppu", "author"), /12\/2 was accepted but could not be verified/);
  assert.deepEqual(f.waits, [1000, 2000, 4000, 8000]);
  assert.deepEqual(f.restarts, [["failed", 12]]);
  assert.equal(f.replies.length, 1);
  assert.match(f.replies[0], /ppu-rerun 12 2/);
});

test("losing Write during a second approval lookup invalidates the entire approval", async () => {
  for (const viaCommand of [false, true]) {
    const f = fixture(viaCommand ? "run-ci-ppu" : "run-ci-ppu-nightly");
    f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
    const multi = {name: "run-ci-ppu-multinode"};
    f.pr.labels.push(multi);
    f.timeline.push({...f.timeline[0], label: multi, actor: {login: "second"}});
    if (viaCommand) {
      f.timeline[0].actor.login = "github-actions[bot]";
      f.comments.push({node_id: "approval", user: {login: "maintainer"}, body: "/approve-ci",
        created_at: "2026-11-20T10:02:00Z"});
    }
    let revoked = false;
    f.github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => {
      if (username === "second") revoked = true;
      const writer = username === "second" || (username === "maintainer" && !revoked);
      return {data: {permission: writer ? "write" : "read"}};
    };
    const result = await approved.resolve({...f, requireMultinode: true, includeReason: true});
    assert.ok(revoked);
    assert.equal(result.approved, false);
    assert.equal(result.reason, "pr_metadata_mismatch");
  }
});
