// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {test} = require("node:test");
const approved = require("./ppu_approval.cjs");
const handlePpuCommand = require("../../../.github/scripts/ppu-slash-command.cjs");
const requireFastSanity = require("./ppu_pr_result.cjs");
const {buildBody} = require("../../../.github/scripts/pr-check-comment.cjs");

const ROOT = path.resolve(__dirname, "../../..");

const head = "a".repeat(40);
const other = "b".repeat(40);
const v100Sha = "c".repeat(40);
const base = "release/v0.5.23";
const finishJob = {name: "pr-test-ppu-finish", conclusion: "success"};
const awaitingJob = {name: "pr-test-ppu-awaiting-approval", conclusion: "success"};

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
  const change = {after: head, ref: "refs/heads/feature/topic", timestamp: "2026-11-20T10:00:00Z"};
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
            protected: branch === base || branch === "release/v1.0.0",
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
  pr.labels = [];
  context.issue = {number: pr.number};
  context.payload = {action: "created"};
  timeline[0].actor.login = "github-actions[bot]";
  const replies = [];
  const restarts = [];
  const cancellations = [];
  const waits = [];
  github.rest.issues.createComment = ({body}) => replies.push(body);
  github.rest.issues.addLabels = ({labels}) => pr.labels.push(...labels.map(name => ({name})));
  github.rest.actions = {
    cancelWorkflowRun: ({run_id}) => cancellations.push(run_id),
    getWorkflowRun: () => ({data: {...run}}),
    listWorkflowRuns: Symbol("runs"),
    listJobsForWorkflowRun: Symbol("jobs"),
    reRunWorkflow: ({run_id}) => restarts.push(["all", run_id]),
    reRunWorkflowFailedJobs: ({run_id}) => restarts.push(["failed", run_id]),
  };
  const run = {
    event: "pull_request_target", path: ".github/workflows/pr-test-ppu.yml", head_sha: head, run_attempt: 1,
    id: 12, display_title: "PPU CI for PR #268", head_repository: pr.head.repo,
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
    if (route !== github.rest.actions.listJobsForWorkflowRun) return paginate(route, args);
    assert.equal(args.run_id, run.id);
    return jobs;
  };

  async function post(body, login = "maintainer") {
    const timestamp = "2026-11-20T10:02:00Z";
    const id = comments.length + 1;
    context.payload.comment = {id, node_id: String(id), body, user: {login}, created_at: timestamp, updated_at: timestamp};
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
  return f;
}

test("PPU retry recovers from transient job list errors and restarts failed jobs once", async () => {
  const f = await retryFixture([502, 500, 503]);
  await f.post("/rerun-failed-ci ppu");
  assert.deepEqual(f.waits, [1000, 2000, 4000]);
  assert.deepEqual(f.restarts, [["failed", f.run.id]]);
  assert.deepEqual(f.replies, [`Retrying failed PPU jobs. ${f.run.html_url}`]);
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

test("retry cannot approve a new head and requires a writer even with a valid approval", async () => {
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

    assert.deepEqual(await approved.resolve(f), {approved: true, sha: head, targetBranch: base});
    const expected = {owner: "contributor", repo: "sglang-fork", ref: "refs/heads/feature/topic"};
    assert.deepEqual(activityCalls, label === "run-ci-ppu" ? [expected, expected] : [expected]);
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
    if (label === "run-ci-ppu") {
      f.context.payload.action = "labeled";
      mockFinishHistory(f);
      const denial = await approved.resolve({...f, includeReason: true});
      assert.deepEqual(denial, {approved: false, sha: "", reason: "head_activity_unavailable"});
      const finishMode = await approved.classifyUnapprovedFastSanity({...f, reason: denial.reason});
      assert.equal(finishMode, "enforce_failure");
      f.needs = {"pr-gate": {result: "success", outputs: {approved: "false", reason: denial.reason, finish_mode: finishMode}}};
      await assert.rejects(requireFastSanity(f), /could not verify push activity/);
    }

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

test("unrequested and revoked PRs stay required on both release branches; retired yuhe/v1.0.0 is denied", async () => {
  for (const branch of [base, "release/v1.0.0"]) {
    const f = fixture();
    f.pr.base.ref = f.context.payload.pull_request.base.ref = branch;
    f.pr.labels = f.context.payload.pull_request.labels = [];
    for (const action of ["opened", "synchronize", "reopened", "ready_for_review", "labeled", "unlabeled", "converted_to_draft"]) {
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

  const retired = fixture();
  retired.pr.base.ref = retired.context.payload.pull_request.base.ref = "yuhe/v1.0.0";
  assert.deepEqual(await approved.resolve(retired), {approved: false, sha: ""});
});

function mockFinishHistory(f, {runs = [], runJobs = {}, attemptJobs = {}} = {}) {
  f.context.runId ??= 821;
  const calls = [];
  const routes = {
    listWorkflowRunsForRepo: () => runs,
    listJobsForWorkflowRun: ({run_id}) => runJobs[run_id] || [],
    listJobsForWorkflowRunAttempt: ({attempt_number}) => attemptJobs[attempt_number] || [],
  };
  Object.assign(f.github.rest.actions ??= {}, routes);
  const paginate = f.github.paginate;
  f.github.paginate = async (route, args) => {
    const method = Object.keys(routes).find(key => routes[key] === route);
    if (!method) return paginate(route, args);
    calls.push([method, args]);
    return route(args);
  };
  return calls;
}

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
  f.needs = {"pr-gate": gate, "release-v0523": {result: "skipped"}, "release-v100": {result: "skipped"}};
  // Both revisions are local. Run the same merge-base and diff commands as CI.
  const localGit = (cmd, ...args) => cmd === "fetch" ? "" : git(cmd, ...args);
  const skip = () => approved.canSkipPpu(f, localGit);
  const classify = (reason = gate.outputs.reason, readGit = localGit) =>
    approved.classifyUnapprovedFastSanity({...f, reason}, readGit);
  const runs = [];
  const attemptJobs = {};
  const historyCalls = mockFinishHistory(f, {runs, runJobs: {11: [awaitingJob], 12: [finishJob]}, attemptJobs});
  const listedPr = () => ({
    number: f.pr.number, state: f.pr.state, head: {sha: f.pr.head.sha}, base: {ref: f.pr.base.ref},
  });
  let openPages;
  let openScans = 0;
  f.github.rest.pulls.list = Symbol("listPulls");
  f.github.paginate.iterator = async function* (route, args) {
    assert.equal(route, f.github.rest.pulls.list);
    assert.deepEqual(args, {...f.context.repo, state: "open", per_page: 100});
    openScans++;
    for (const data of openPages ?? [[listedPr()]]) {
      if (data instanceof Error) throw data;
      yield {data};
    }
  };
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
  for (const reason of ["missing_label", "missing_label_has_run_ci", "draft_pr"]) {
    assert.equal(await classify(reason), "docs_skip", reason);
  }
  await t.test("a later-page PR on another fork and base invalidates a same-head docs waiver", async t => {
    const current = listedPr();
    const sibling = {
      number: current.number + 1, state: "open", base: {ref: "release/v1.0.0"},
      head: {sha: current.head.sha, ref: "another/topic", repo: {id: 456}},
    };
    const unrelated = {...sibling, number: current.number + 2, head: {...sibling.head, sha: other}};
    openPages = [[current], [unrelated]];
    t.after(() => {
      openPages = undefined;
      runs.pop();
      delete gate.outputs.finish_mode;
    });
    gate.outputs.finish_mode = await classify();
    assert.equal(gate.outputs.finish_mode, "docs_skip");
    assert.equal(await skip(), true);

    openPages[1].push(sibling);
    runs.push({id: 11, status: "completed"}); // The sibling has no required finish job.
    assert.equal(await skip(), false); // Finish must not reuse the gate's earlier waiver.
    assert.equal(await classify(), "enforce_failure");
    await assert.rejects(requireFastSanity(f), /does not have the `run-ci-ppu` label/);
  });
  await t.test("unverifiable open PR listings fail closed at gate and finish", async t => {
    const current = listedPr();
    t.after(() => {
      openPages = undefined;
      delete gate.outputs.finish_mode;
    });
    gate.outputs.finish_mode = await classify();
    assert.equal(gate.outputs.finish_mode, "docs_skip");
    for (const [name, pages] of Object.entries({
      "API error on later page": [[current], new Error("Service unavailable")],
      "malformed page": [[current], {pulls: []}],
      "unknown head": [[current, {...current, number: current.number + 1, head: {}}]],
      "missing current PR": [[{...current, number: current.number + 1, head: {sha: other}}]],
      "inconsistent current head": [[{...current, head: {sha: other}}]],
      "inconsistent current base": [[{...current, base: {ref: "release/v1.0.0"}}]],
      "duplicate PR across pages": [[current], [current]],
    })) {
      openPages = pages;
      assert.equal(await classify(), "enforce_failure", name);
      assert.equal(await skip(), false, name);
    }
  });
  await t.test("docs skip cannot override revocation or a transient gate failure", async () => {
    f.context.payload.action = "unlabeled";
    assert.equal(await classify(), "enforce_failure");
    f.context.payload.action = "synchronize";

    runs.push({id: 12});
    assert.equal(await classify(), "enforce_failure");
    runs.pop();

    const get = f.github.rest.pulls.get;
    f.github.rest.pulls.get = async () => {
      throw Object.assign(new Error("Service Unavailable"), {status: 503});
    };
    gate.outputs.finish_mode = await classify();
    assert.equal(gate.outputs.finish_mode, "enforce_failure");
    f.github.rest.pulls.get = get;
    assert.equal(await skip(), false); // The same docs PR is visible again; the gate stays authoritative.
    await assert.rejects(requireFastSanity(f), /does not have the `run-ci-ppu` label/);

    gate.outputs.finish_mode = "awaiting_approval";
    assert.equal(await skip(), false);
    gate.outputs.finish_mode = await classify();
    assert.equal(gate.outputs.finish_mode, "docs_skip");
    assert.equal(await skip(), true);
    gate.outputs.finish_mode = "";
    assert.equal(await skip(), true); // Older snapshots may omit the mode or carry an empty output.
    delete gate.outputs.finish_mode;
  });
  await t.test("finish rechecks revocation and same-head history for a docs skip", async t => {
    gate.outputs.finish_mode = await classify();
    t.after(() => { delete gate.outputs.finish_mode; });
    assert.equal(gate.outputs.finish_mode, "docs_skip");
    assert.equal(await skip(), true);

    const expectDenied = async (readGit = localGit) => {
      assert.equal(await approved.canSkipPpu(f, readGit), false);
      await assert.rejects(requireFastSanity(f), /does not have the `run-ci-ppu` label/);
    };
    await t.test("a required check appears after pr-gate", async t => {
      runs.push({id: 12});
      t.after(() => { runs.pop(); });
      const beforeFinish = historyCalls.length;
      await expectDenied();
      assert.deepEqual(historyCalls[beforeFinish], ["listWorkflowRunsForRepo", {
        ...f.context.repo, head_sha: f.pr.head.sha, per_page: 100,
      }]);
    });
    await t.test("a required check appears during the finish fetch", async t => {
      t.after(() => { runs.length = 0; });
      await expectDenied((cmd, ...args) => {
        if (cmd === "fetch") {
          runs.push({id: 12});
          return "";
        }
        return localGit(cmd, ...args);
      });
    });
    await t.test("a finish-only rerun sees an earlier attempt's required check", async t => {
      const original = process.env.GITHUB_RUN_ATTEMPT;
      t.after(() => {
        if (original === undefined) delete process.env.GITHUB_RUN_ATTEMPT;
        else process.env.GITHUB_RUN_ATTEMPT = original;
        delete attemptJobs[1];
      });
      process.env.GITHUB_RUN_ATTEMPT = "2";
      attemptJobs[1] = [finishJob];
      await expectDenied();
    });
    await t.test("history API errors fail closed", async t => {
      const paginate = f.github.paginate;
      t.mock.method(f.github, "paginate", (route, args) => {
        if (route === f.github.rest.actions.listWorkflowRunsForRepo) throw new Error("API unavailable");
        return paginate(route, args);
      });
      f.github.paginate.iterator = paginate.iterator;
      await expectDenied();
    });
    await t.test("a label removal cannot reuse a docs skip", async t => {
      f.context.payload.action = "unlabeled";
      t.after(() => { f.context.payload.action = "synchronize"; });
      await expectDenied();
    });
    await t.test("an event without a head SHA cannot reuse a docs skip", async t => {
      const eventHead = event.head;
      delete event.head;
      t.after(() => { event.head = eventHead; });
      await expectDenied();
    });
  });
  assert.equal(await classify("missing_label", () => { throw new Error("fetch failed"); }), "enforce_failure");
  const docsBase = f.pr.base.sha;
  await check({"intro.MD": "follow-up"}, true);
  f.pr.base.sha = docsBase;
  assert.equal(f.context.payload.action, "synchronize");
  for (const branch of [base, "release/v1.0.0"]) {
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
  assert.equal(await classify("missing_label", requestDuringFetch), "awaiting_approval");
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
  const scansBeforeNonDocs = openScans;
  await check({"README.md": "doc", ".github/workflows/lint.yml": "ci"}, false);
  for (const action of ["opened", "synchronize", "reopened", "ready_for_review"]) {
    f.context.payload.action = action;
    for (const reason of ["missing_label", "missing_label_has_run_ci", "draft_pr"]) {
      assert.equal(await classify(reason), "awaiting_approval", `${action}: ${reason}`);
    }
  }
  gate.outputs.finish_mode = await classify();
  assert.equal(await skip(), false);
  assert.equal((await requireFastSanity(f)).status, "awaiting-approval");
  assert.equal(openScans, scansBeforeNonDocs);
  delete gate.outputs.finish_mode;
  const releaseBase = f.pr.base.sha;
  await check({"README.md": "more docs"}, true);
  f.pr.stack = {base: {ref: "release/v1.0.0"}};
  f.pr.base.ref = event.base.ref = "feature/parent";
  f.github.rest.repos.getBranch = async () => ({data: {commit: {sha: f.pr.base.sha}}});
  assert.equal(await classify(), "docs_skip");
  assert.equal(await skip(), true);
  f.github.rest.repos.getBranch = async () => ({data: {commit: {sha: releaseBase}}});
  assert.equal(await skip(), false); // The parent changed CI.
  delete f.pr.stack;
  f.pr.base.ref = event.base.ref = base;
  await check({"requirements.txt": "dep"}, false);
  await check({"image.md": "binary\0data"}, false);
  await check({"image.md": null}, false);
  fs.symlinkSync("README.md", path.join(cwd, "link.md"));
  await check({}, false);
  fs.chmodSync(path.join(cwd, "README.md"), 0o755);
  await check({}, false);
});

test("stale approval stays pending only when the same head has no prior required finish", async () => {
  const f = {...fixture(), reason: "stale_label"};
  const runJobs = {11: [awaitingJob], 12: [finishJob], 13: [awaitingJob]};
  const calls = mockFinishHistory(f, {
    runs: [
      {id: 11, path: ".github/workflows/pr-test-ppu.yml@refs/heads/sail_ci_cd"},
      {id: 12, path: ".github/workflows/nightly-test-ppu.yml", status: "in_progress"},
      {id: 13}, // Older run snapshots can omit path.
    ],
    runJobs,
  });
  assert.equal(await approved.classifyUnapprovedFastSanity(f), "awaiting_approval");
  assert.deepEqual(calls[0], ["listWorkflowRunsForRepo", {...f.context.repo, head_sha: head, per_page: 100}]);
  assert.deepEqual(calls.filter(([method]) => method === "listJobsForWorkflowRun"), [11, 13].map(run_id =>
    ["listJobsForWorkflowRun", {...f.context.repo, run_id, filter: "all", per_page: 100}],
  ));
  runJobs[11].push(finishJob);
  assert.equal(await approved.classifyUnapprovedFastSanity(f), "enforce_failure");
  runJobs[11].pop();
  runJobs[13].push(finishJob);
  assert.equal(await approved.classifyUnapprovedFastSanity(f), "enforce_failure");
});

test("active same-head runs block awaiting approval until their finish rules out a required check", async () => {
  const f = {...fixture(), reason: "stale_label"};
  const run = {id: 12, path: ".github/workflows/pr-test-ppu.yml", run_attempt: 1};
  const runJobs = {12: []};
  mockFinishHistory(f, {runs: [run], runJobs});
  const classify = () => approved.classifyUnapprovedFastSanity(f);
  for (const status of ["queued", "in_progress"]) {
    run.status = status;
    assert.equal(await classify(), "enforce_failure", status);
  }
  const job = {...awaitingJob, status: "in_progress", run_attempt: 1};
  runJobs[12].push(job);
  assert.equal(await classify(), "enforce_failure");

  job.status = "completed";
  for (const conclusion of ["failure", "cancelled"]) {
    job.conclusion = conclusion;
    assert.equal(await classify(), "enforce_failure", conclusion); // Revoke may still run.
  }
  job.conclusion = "success";
  assert.equal(await classify(), "awaiting_approval");
  for (const name of ["ignored-ppu-dispatch-finish", "pr-test-ppu-e2e-perf-finish"]) {
    job.name = name;
    assert.equal(await classify(), "awaiting_approval", name);
  }

  run.run_attempt = 2;
  assert.equal(await classify(), "enforce_failure"); // The terminal job is from an older attempt.
  run.status = "completed";
  assert.equal(await classify(), "awaiting_approval");
});

test("reruns look for the required finish in earlier attempts, not the current attempt", async t => {
  const original = process.env.GITHUB_RUN_ATTEMPT;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_RUN_ATTEMPT;
    else process.env.GITHUB_RUN_ATTEMPT = original;
  });
  process.env.GITHUB_RUN_ATTEMPT = "2";
  const f = {...fixture(), reason: "stale_label"};
  Object.assign(f.context, {runId: 821, runAttempt: 1});
  const attemptJobs = {1: [awaitingJob], 2: [finishJob]};
  const runs = [{id: f.context.runId, status: "in_progress"}];
  const calls = mockFinishHistory(f, {runs, attemptJobs, runJobs: {821: [finishJob]}});
  assert.equal(await approved.classifyUnapprovedFastSanity(f), "awaiting_approval");
  assert.deepEqual(calls.slice(1), [["listJobsForWorkflowRunAttempt", {
    ...f.context.repo, run_id: 821, attempt_number: 1, per_page: 100,
  }]]);
  attemptJobs[1].push(finishJob);
  assert.equal(await approved.classifyUnapprovedFastSanity(f), "enforce_failure");
  runs.pop(); // The current run can be missing from the filtered listing.
  delete process.env.GITHUB_RUN_ATTEMPT;
  f.context.runAttempt = 2;
  assert.equal(await approved.classifyUnapprovedFastSanity(f), "enforce_failure");
});

test("unlabeling and unavailable same-head history fail closed", async () => {
  const f = {...fixture(), reason: "stale_label"};
  const calls = mockFinishHistory(f, {runs: [{id: 12}]});
  f.context.payload.action = "unlabeled";
  assert.equal(await approved.classifyUnapprovedFastSanity(f), "enforce_failure");
  f.context.payload.action = "synchronize";
  delete f.context.payload.pull_request.head;
  assert.equal(await approved.classifyUnapprovedFastSanity(f), "enforce_failure");
  assert.deepEqual(calls, []);
  f.context.payload.pull_request.head = f.pr.head;

  const paginate = f.github.paginate;
  for (const endpoint of ["listWorkflowRunsForRepo", "listJobsForWorkflowRun"]) {
    f.github.paginate = async (route, args) => {
      if (route === f.github.rest.actions[endpoint]) throw new Error("API unavailable");
      return paginate(route, args);
    };
    assert.equal(await approved.classifyUnapprovedFastSanity(f), "enforce_failure", endpoint);
  }
});

function fastSanityFixture(branch = base, lane = "fast_sanity") {
  const f = fixture(lane === "e2e-perf" ? "run-ci-ppu-e2e-perf" : "run-ci-ppu");
  const target = branch === base ? "release-v0523" : "release-v100";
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
  if (lane === "e2e-perf") {
    f.needs["plan-performance"] = {result: "success", outputs: {has_cases: "true"}};
  }
  return {...f, lane, jobs, artifacts, target, calls};
}

test("only a successful Fast Sanity denial explicitly awaiting approval can finish without tests", async () => {
  const f = fixture();
  const gate = {result: "success", outputs: {approved: "false", reason: "stale_label"}};
  f.needs = {"pr-gate": gate};
  const message = approved.formatDenialMessage("stale_label", {sha: head});
  const denied = {name: "Error", message};
  const runs = [];
  const calls = mockFinishHistory(f, {runs, runJobs: {12: [finishJob]}});
  gate.outputs.finish_mode = await approved.classifyUnapprovedFastSanity({...f, reason: gate.outputs.reason});
  assert.equal(gate.outputs.finish_mode, "awaiting_approval");
  assert.deepEqual(await requireFastSanity(f), {status: "awaiting-approval", reason: "stale_label", message});

  // History changed between the policy step and finish. Do not report success.
  runs.push({id: 12});
  await assert.rejects(requireFastSanity(f), denied);
  runs.pop();
  f.github.paginate = async () => { throw new Error("API unavailable"); };
  await assert.rejects(requireFastSanity(f), denied);

  // These paths must deny even when the history query would return no jobs.
  const deniedCalls = mockFinishHistory(f);
  for (const mode of [undefined, "", "enforce_failure", "docs_skip"]) {
    gate.outputs.finish_mode = mode;
    await assert.rejects(requireFastSanity(f), denied);
  }
  gate.outputs.finish_mode = "awaiting_approval";
  gate.result = "cancelled";
  await assert.rejects(requireFastSanity(f), /gate was cancelled/);
  gate.result = "success";
  f.context.payload.action = "unlabeled";
  await assert.rejects(requireFastSanity(f), denied);
  f.context.payload.action = "synchronize";
  await assert.rejects(requireFastSanity({...f, lane: "e2e-perf"}), /E2E Performance.*predates the latest push/);
  delete f.context.payload.pull_request;
  await assert.rejects(requireFastSanity(f), /predates the latest push/);
  assert.ok(calls.some(([method]) => method === "listWorkflowRunsForRepo"));
  assert.deepEqual(deniedCalls, []);
});

test("gate and finish both reject unexpected denial reasons before checking history", async () => {
  const f = fixture();
  const calls = mockFinishHistory(f);
  const outputs = {approved: "false", finish_mode: "awaiting_approval"};
  f.needs = {"pr-gate": {result: "success", outputs}};
  for (const reason of [
    "head_activity_unavailable", "head_activity_mismatch", "activity_timestamp_invalid",
    "pr_metadata_mismatch", "invalid_pr_event", "head_moved", "pr_not_open",
    "unsupported_target_branch", "missing_label_event", "gate_cancelled", "unknown_code", "", undefined,
  ]) {
    outputs.reason = reason;
    assert.equal(await approved.classifyUnapprovedFastSanity({...f, reason}), "enforce_failure", reason);
    await assert.rejects(requireFastSanity(f), {message: approved.formatDenialMessage(reason, {sha: head})});
  }
  assert.deepEqual(calls, []);

  outputs.reason = "label_actor_not_authorized";
  assert.equal(await approved.classifyUnapprovedFastSanity({...f, reason: outputs.reason}), "awaiting_approval");
  assert.equal((await requireFastSanity(f)).status, "awaiting-approval");
});

test("both target branches require successful PPU execution on the approved head", async () => {
  for (const branch of [base, "release/v1.0.0"]) {
    await requireFastSanity(fastSanityFixture(branch));
  }
});

test("performance approval remains current-head, label-specific and PR-only", async () => {
  const f = fixture("run-ci-ppu-e2e-perf");
  f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
  assert.deepEqual(await approved.resolve(f), {approved: true, sha: head, targetBranch: "release/v1.0.0"});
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

test("performance approval rejects PR changes during the permission lookup", async t => {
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
    await t.test(name, async () => {
      const f = fastSanityFixture("release/v1.0.0", "e2e-perf");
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
  for (const branch of [base, "release/v1.0.0"]) {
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
    approved: true, sha: head, targetBranch: "release/v1.0.0",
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
