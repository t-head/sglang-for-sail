// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const {test} = require("node:test");
const {checkAttempt} = require("./cooldown.cjs");
const {findCooldown} = require("./history.cjs");

const repo = {owner: "t-head", repo: "sglang-for-sail"};
const pr = {number: 42, head: {sha: "a".repeat(40), repo: {id: 123}}};
const time = minutes => Date.UTC(2026, 11, 22, 12, minutes);
const iso = minutes => new Date(time(minutes)).toISOString();

function attempt(n, end, fields = {}) {
  return {
    id: 7, run_attempt: n, run_started_at: iso(end - 5), updated_at: iso(end),
    conclusion: "failure", head_sha: pr.head.sha, head_repository: pr.head.repo,
    display_title: "PPU CI for PR #42", ...fields,
  };
}

function fixture(attempts, others = []) {
  const run = attempts.at(-1);
  const comments = [];
  const actions = {
    getWorkflowRun: async () => ({data: run}),
    listWorkflowRuns: Symbol("runs"),
    listJobsForWorkflowRunAttempt: Symbol("jobs"),
    getWorkflowRunAttempt: async ({attempt_number, run_id}) => {
      const prior = attempts.find(item => item.run_attempt === attempt_number && item.id === run_id);
      assert.ok(prior);
      return {data: prior};
    },
  };
  const github = {
    rest: {actions, repos: {}, issues: {listComments: Symbol("comments")}},
    paginate: async (route, args) => {
      if (route === github.rest.issues.listComments) {
        assert.deepEqual(args, {...repo, issue_number: pr.number, per_page: 100});
        return [...comments];
      }
      assert.equal(route, actions.listWorkflowRuns);
      assert.equal(args.event, "pull_request_target");
      assert.equal(args.head_sha, pr.head.sha);
      return args.workflow_id === "pr-test-ppu.yml" ? [run, ...others] : [];
    },
  };
  const inspected = [];
  github.paginate.iterator = async function* (route, {run_id, attempt_number, per_page}) {
    assert.equal(route, actions.listJobsForWorkflowRunAttempt);
    assert.equal(per_page, 30);
    inspected.push([run_id, attempt_number]);
    const item = [...attempts, ...others].find(a => a.id === run_id && a.run_attempt === attempt_number);
    yield {data: [{started_at: item.run_started_at, steps: [{name: "PPU approval missing", conclusion: "success"}]}]};
    yield {data: item.jobs ?? [{
      started_at: item.run_started_at,
      steps: [{name: "Run PPU job via Cluster Run action", conclusion: "failure"}],
    }]};
  };
  const context = {repo, runId: run.id, payload: {pull_request: pr}};
  return {
    github, inspected, comments,
    history: at => findCooldown({github, repo, pr, run, at}),
    manual: () => checkAttempt({github, context, attempt: run.run_attempt}),
  };
}

test("15/30/60 minute cooldowns expire at the exact boundary and cap at three failures", async () => {
  for (const [count, minutes] of [[1, 15], [2, 30], [3, 60], [5, 60]]) {
    const attempts = Array.from({length: count}, (_, i) => attempt(i + 1, (i + 1 - count) * 90));
    const f = fixture(attempts);
    assert.match(await f.history(time(minutes) - 1), new RegExp(minutes + " minutes"));
    assert.equal(f.inspected.length, Math.min(count, 3));
    assert.equal(await f.history(time(minutes)), undefined);
  }
});

test("a new SHA, different PR or different fork cannot throttle this PR", async () => {
  const f = fixture([attempt(1, 1, {conclusion: null})], [
    attempt(1, -1, {id: 1, head_sha: "b".repeat(40)}),
    attempt(1, -1, {id: 2, display_title: "PPU CI for PR #43", pull_requests: [{number: 42}]}),
    attempt(1, -1, {id: 3, head_repository: {id: 456}}),
  ]);
  assert.equal(await f.manual(), undefined);
  assert.equal(await f.history(time(2)), undefined);
  assert.deepEqual(f.inspected, []);
});

test("approval-only failure does not delay the first approved run, even on attempt two", async () => {
  const f = fixture([attempt(1, 0, {jobs: []}), attempt(2, 6, {conclusion: null})]);
  assert.equal(await f.manual(), undefined);
  assert.deepEqual(f.inspected, [[7, 1]]);
});

test("manual failed-job retries use attempt start even if the queue outlasts cooldown", async () => {
  const f = fixture([attempt(1, 0), attempt(2, 90, {run_started_at: iso(1), conclusion: null})]);
  assert.match(await f.manual(), /15 minutes.*12:15:00/);
  assert.deepEqual(f.inspected, [[7, 1]]);
});

test("only the current requester's repository permission can exempt a retry", async () => {
  for (const permission of ["write", "maintain", "admin", "read", "triage", "none", "404"]) {
    const f = fixture([attempt(1, 0), attempt(2, 6, {
      actor: {login: "original"}, triggering_actor: {login: "requester"}, conclusion: null,
    })]);
    f.github.rest.repos.getCollaboratorPermissionLevel = async args => {
      assert.deepEqual(args, {...repo, username: "requester"});
      if (permission === "404") throw Object.assign(new Error("missing"), {status: 404});
      return {data: {permission}};
    };
    if (["write", "maintain", "admin"].includes(permission)) {
      assert.equal(await f.manual(), undefined);
      assert.deepEqual(f.inspected, []);
    } else {
      assert.match(await f.manual(), /15 minutes/);
    }
  }
});

test("bot retries need an unedited receipt and a current writer on the same PR and attempt", async () => {
  for (const scenario of ["valid", "revoked", "wrong run", "old attempt", "forged",
    "edited receipt", "edited command", "missing command", "unrelated comment", "no receipt"]) {
    const bot = "github-actions[bot]";
    const f = fixture([attempt(1, 0), attempt(2, 6, {triggering_actor: {login: bot}, conclusion: null})]);
    const command = {id: 21, node_id: "command", user: {login: "writer"}, body: "/rerun-failed-ci ppu"};
    if (scenario === "unrelated comment") command.body = "Looks good";
    const receipt = {
      node_id: "receipt", user: {login: scenario === "forged" ? "reader" : bot},
      body: `Retrying failed PPU jobs.\n\n<!-- ppu-rerun ${scenario === "wrong run" ? 8 : 7} ${scenario === "old attempt" ? 1 : 2} 21 -->`,
    };
    if (scenario !== "missing command") f.comments.push(command);
    if (scenario !== "no receipt") f.comments.push(receipt);
    f.github.graphql = async (_, {id}) => ({node: {
      body: f.comments.find(item => item.node_id === id).body,
      lastEditedAt: scenario === "edited " + id ? iso(0) : null,
    }});
    f.github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => {
      assert.equal(username, "writer");
      return {data: {permission: scenario === "revoked" ? "read" : "write"}};
    };
    if (scenario === "valid") assert.equal(await f.manual(), undefined);
    else assert.match(await f.manual(), /15 minutes/, scenario);
  }
});

test("denials, cancellations and carried-over green jobs never move the deadline", async () => {
  const f = fixture([
    attempt(1, 0),
    attempt(2, 6, {conclusion: "cancelled"}),
    attempt(3, 13, {jobs: [
      {started_at: iso(-4), steps: [{name: "Build native SAIL wheels", conclusion: "success"}]},
      {started_at: iso(9), steps: [
        {name: "Recheck PPU cooldown on partial reruns", conclusion: "failure"},
        {name: "Run registered CPU tests", conclusion: "skipped"},
      ]},
    ]}),
  ]);
  assert.match(await f.history(time(14)), /15 minutes.*12:15:00/);
  assert.equal(await f.history(time(15)), undefined);
  assert.ok(f.inspected.every(([, n]) => n !== 2));
});

test("relabeling and rerunning older runs share failed attempts in completion order", async () => {
  const f = fixture([
    attempt(1, -45), attempt(2, 10, {conclusion: null}),
  ], [attempt(1, 0, {id: 3, jobs: [
    {started_at: iso(-4), steps: [{name: "Orchestrate PPU Pod with private logs", conclusion: "failure"}]},
  ]})]);
  assert.match(await f.manual(), /30 minutes.*12:30:00/);
  assert.deepEqual(f.inspected, [[3, 1], [7, 1]]);
});

test("a stale manual run cannot use a different revision's history", async () => {
  const f = fixture([attempt(1, 0, {head_sha: "b".repeat(40)})]);
  await assert.rejects(f.manual(), /no longer matches/);
});

test("one timed-out attempt with multiple test shards counts once", async () => {
  const job = {
    started_at: iso(-3), conclusion: "timed_out",
    steps: [{name: "Run registered CPU tests", conclusion: "cancelled"}],
  };
  const f = fixture([attempt(1, 0, {conclusion: "timed_out", jobs: [job, job]})]);
  assert.match(await f.history(time(1)), /15 minutes/);
  assert.equal(await f.history(time(15)), undefined);
});

test("a retry after an hour avoids any job-history requests", async () => {
  const f = fixture([attempt(12, 0)]);
  assert.equal(await f.history(time(60)), undefined);
  assert.deepEqual(f.inspected, []);
});
