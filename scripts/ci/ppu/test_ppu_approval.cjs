// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const approved = require("./ppu_approval.cjs");
const requireFastSanity = require("./ppu_pr_result.cjs");
const {buildBody} = require("../../../.github/scripts/pr-check-comment.cjs");

const ROOT = path.resolve(__dirname, "../../..");

const head = "a".repeat(40);
const other = "b".repeat(40);
const yuheSha = "c".repeat(40);
const base = "release/v0.5.23";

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
  const change = {after: head, ref: "refs/heads/feature/topic", timestamp: "2026-11-20T10:00:00Z"};
  const branchActivity = {
    "refs/heads/sail_ci_cd": {after: other, ref: "refs/heads/sail_ci_cd", actor: {login: "maintainer"}},
    "refs/heads/yuhe/v1.0.0": {after: yuheSha, ref: "refs/heads/yuhe/v1.0.0", actor: {login: "maintainer"}},
  };
  const github = {
    rest: {
      pulls: {get: async () => ({data: pr})},
      issues: {listEventsForTimeline: Symbol("timeline")},
      repos: {
        get: async () => ({data: {default_branch: repo.defaultBranch}}),
        getCollaboratorPermissionLevel: async ({username}) => ({
          data: {permission: username === "maintainer" ? "maintain" : "triage"},
        }),
        getBranch: async ({branch}) => ({
          data: {
            name: branch,
            protected: branch === base || branch === "release/v1.0.0",
            commit: {sha: branch === "yuhe/v1.0.0" ? yuheSha : head},
          },
        }),
        listBranches: Symbol("listBranches"),
      },
    },
    paginate: async (route, args) => {
      if (route === github.rest.repos.listBranches) {
        assert.deepEqual(args, {owner: repo.owner, repo: repo.repo, protected: true, per_page: 100});
        return [
          {name: "main", protected: true, commit: {sha: other}},
          {name: base, protected: true, commit: {sha: head}},
          {name: "release/v1.0.0", protected: true, commit: {sha: head}},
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
  return {github, context, label, pr, timeline, change, repo, branchActivity};
}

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

    assert.deepEqual(await approved.resolve(f), {approved: true, sha: head, targetBranch: base});
    assert.deepEqual(activityCalls, [
      {owner: "contributor", repo: "sglang-fork", ref: "refs/heads/feature/topic"},
    ]);
    assert.deepEqual(writeCalls, [
      {owner: "t-head", repo: "sglang-for-sail", username: "maintainer"},
    ]);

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

test("an unrequested release/v1.0.0 check is optional; release/v0.5.23 and revoked requests stay required", async () => {
  for (const branch of [base, "release/v1.0.0"]) {
    const f = fixture();
    f.pr.base.ref = f.context.payload.pull_request.base.ref = branch;
    for (const unrequestedLabels of [[], [{name: "run-ci"}]]) {
      f.pr.labels = f.context.payload.pull_request.labels = unrequestedLabels;
      for (const action of ["opened", "synchronize", "reopened", "ready_for_review", "labeled"]) {
        f.context.payload.action = action;
        const result = await approved.resolve(f);
        assert.equal(result.approved, false);
        assert.equal(result.skipOptionalCheck === true, branch === "release/v1.0.0");
      }
    }
    f.pr.labels = f.context.payload.pull_request.labels = [];
    for (const action of ["unlabeled", "converted_to_draft"]) {
      f.context.payload.action = action;
      assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
    }
    f.context.payload.action = "synchronize";
    f.pr.labels = [{name: f.label}];
    assert.deepEqual(await approved.resolve(f), {approved: true, sha: head, targetBranch: branch}); // Approved since the event.
    f.pr.labels = [];
    f.context.payload.pull_request.labels = [{name: f.label}];
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""}); // Withdrawn since the event.
    f.pr.labels = f.context.payload.pull_request.labels;
    f.change.timestamp = f.timeline[0].created_at;
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""}); // Stale approval.
  }
});

function fastSanityFixture(branch = base) {
  const f = fixture();
  const target = branch === base ? "release-v0523" : "release-v100";
  f.pr.base.ref = f.context.payload.pull_request.base.ref = branch;
  f.context.runId = 821;
  const jobs = ["pr-test-ppu-finish", "ppu-fast-sanity / plan", "ppu-fast-sanity / Fast Sanity (qwen)", "ppu-build"]
    .map(name => ({
      name: target + " / " + name, run_attempt: 1, head_sha: other, status: "completed", conclusion: "success",
    }));
  jobs[2].steps = ["Fetch exact candidate bundle", "Upload checked public evidence"]
    .map(name => ({name, conclusion: "success"}));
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
    "pr-gate": {result: "success", outputs: {approved: "true", sha: head, target_branch: branch}},
    [target]: {result: "success"},
  };
  return {...f, jobs, artifacts, target, calls};
}

test("both target branches require successful PPU execution on the approved head", async () => {
  for (const branch of [base, "release/v1.0.0"]) {
    await requireFastSanity(fastSanityFixture(branch));
  }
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

      assert.deepEqual(await approved.resolve(f), {
        approved: true,
        sha: head,
        targetBranch: stackRoot,
      });

      // Mismatch between webhook payload stack root and live PR stack root must fail closed.
      f.context.payload.pull_request.stack = {base: {ref: "main"}};
      assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
      f.context.payload.pull_request.stack = {base: {ref: stackRoot}};
    }

    // Unrequested stacked PR inherits stack root's optional/required check policy.
    const unrequested = fixture("run-ci-ppu");
    unrequested.pr.base.ref = unrequested.context.payload.pull_request.base.ref = "feat/dcp-bf16-candidates";
    unrequested.pr.stack = {base: {ref: stackRoot}};
    unrequested.context.payload.action = "opened";
    unrequested.pr.labels = unrequested.context.payload.pull_request.labels = [];
    const res = await approved.resolve(unrequested);
    assert.equal(res.approved, false);
    assert.equal(res.skipOptionalCheck === true, stackRoot === "release/v1.0.0");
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
  for (const stack of [null, undefined, {base: {ref: "main"}}]) {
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

test("default branch sail_ci_cd schedule can call yuhe/v1.0.0 and protected release branches", async t => {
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
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), true);
  assert.equal(await approved({...f, ref: "release/v1.0.0"}), true);
  assert.equal(await approved({...f, ref: "release/unprotected"}), false);
  assert.equal(await approved({...f, ref: "feature/untrusted"}), false);

  // Reject when sail_ci_cd is not the repository default branch.
  f.repo.defaultBranch = "main";
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), false);
  f.repo.defaultBranch = "sail_ci_cd";

  // Reject when yuhe/v1.0.0 activity actor lacks write access or SHA mismatches.
  f.branchActivity["refs/heads/yuhe/v1.0.0"].actor.login = "contributor";
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), false);
  f.branchActivity["refs/heads/yuhe/v1.0.0"].actor.login = "maintainer";
  f.branchActivity["refs/heads/yuhe/v1.0.0"].after = head;
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), false);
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

  const parentGate = await approved.resolve({...f, ref: "yuhe/v1.0.0"});
  assert.deepEqual(parentGate, {approved: true, sha: yuheSha});
  const nestedGate = await approved.resolve({...f, ref: parentGate.sha});
  assert.deepEqual(nestedGate, {approved: true, sha: yuheSha});

  const releaseGate = await approved.resolve({...f, ref: "release/v1.0.0"});
  assert.deepEqual(releaseGate, {approved: true, sha: head});
  const nestedReleaseGate = await approved.resolve({...f, ref: releaseGate.sha});
  assert.deepEqual(nestedReleaseGate, {approved: true, sha: head});

  // Unapproved 40-char SHA must fail closed.
  const unapprovedSha = "d".repeat(40);
  assert.deepEqual(await approved.resolve({...f, ref: unapprovedSha}), {approved: false, sha: ""});
});

test("default branch sail_ci_cd workflow_dispatch can target yuhe/v1.0.0 and protected release branches for write actors only", async t => {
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

  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: true,
    sha: yuheSha,
  });
  assert.deepEqual(await approved.resolve({...f, ref: "release/v1.0.0"}), {
    approved: true,
    sha: head,
  });
  assert.deepEqual(await approved.resolve({...f, ref: "feature/untrusted"}), {
    approved: false,
    sha: "",
  });
  assert.deepEqual(await approved.resolve({...f, ref: "d".repeat(40)}), {
    approved: false,
    sha: "",
  });

  // Non-default branch dispatch cannot cross-target yuhe/v1.0.0.
  f.repo.defaultBranch = "main";
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: false,
    sha: "",
  });
  f.repo.defaultBranch = "sail_ci_cd";

  // Unauthorized actor or triggering actor must be denied.
  f.context.actor = "contributor";
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: false,
    sha: "",
  });
  f.context.actor = "maintainer";
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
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
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: false,
    sha: "",
  });

  // Allowed for cross-branch trusted target when explicitly allowlisted (case-insensitive).
  const allowlist = ` ${bot.toUpperCase()} , contributor , * `;
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: yuheSha},
  );
  assert.deepEqual(
    await approved.resolve({...f, ref: "release/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: head},
  );
  // Still denied for untrusted cross-branch target.
  assert.deepEqual(
    await approved.resolve({...f, ref: "feature/untrusted", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );

  // Maintainer rerun of bot-triggered dispatch succeeds; non-write user rerun fails.
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: yuheSha},
  );
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );

  // Non-[bot] entries or wildcards in allowlist must never grant access to humans or unknown bots.
  f.context.actor = "contributor";
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
  f.context.actor = "unknown-app[bot]";
  process.env.GITHUB_TRIGGERING_ACTOR = "unknown-app[bot]";
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );

  // Allowlisted bot dispatching directly (ownRef) is permitted on trusted yuhe/v1.0.0
  // and protected release/* branches, but denied on non-release branches even if protected.
  f.context.actor = bot;
  process.env.GITHUB_TRIGGERING_ACTOR = bot;
  f.context.ref = "refs/heads/yuhe/v1.0.0";
  f.context.sha = yuheSha;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: true, sha: yuheSha},
  );
  f.context.ref = "refs/heads/release/v1.0.0";
  f.context.sha = head;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: true, sha: head},
  );
  f.context.ref = "refs/heads/feature/untrusted";
  f.context.sha = head;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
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
  for (const branch of [base, "release/v1.0.0"]) {
    for (const label of ["run-ci-ppu", "run-ci-ppu-nightly", "run-ci-ppu-multinode"]) {
      const single = fixture(label);
      single.pr.base.ref = single.context.payload.pull_request.base.ref = branch;
      assert.deepEqual(await approved.resolve(single), {
        approved: true,
        sha: head,
        targetBranch: branch,
      });

      const dual = fixture(label);
      dual.pr.base.ref = dual.context.payload.pull_request.base.ref = branch;
      dual.pr.labels = [{name: "run-ci"}, {name: label}];
      assert.deepEqual(await approved.resolve(dual), {
        approved: true,
        sha: head,
        targetBranch: branch,
      });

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
  assert.match(prWorkflow, /!contains\(fromJSON\('\["run-ci-ppu"\]'\), github\.event\.label\.name\)\)/);
  assert.match(prWorkflow, /contains\(fromJSON\('\["run-ci-ppu"\]'\), github\.event\.label\.name\)/);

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
