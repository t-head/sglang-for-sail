// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const {test} = require("node:test");
const {checkAttempt} = require("./cooldown.cjs");
const {findCooldown} = require("./history.cjs");
const permissions = require("../../CI_PERMISSIONS.json");

const repo = {owner: "t-head", repo: "sglang-for-sail"};
const pr = {number: 42, user: {login: "author"}, head: {sha: "a".repeat(40), repo: {id: 123}}};
const time = minutes => Date.UTC(2026, 11, 22, 12, minutes);
const iso = minutes => new Date(time(minutes)).toISOString();

function attempt(n, start, fields = {}) {
  return {
    event: "pull_request_target", path: ".github/workflows/pr-test-ppu.yml",
    id: 7, run_attempt: n, created_at: iso(start), run_started_at: iso(start), updated_at: iso(start + 5),
    actor: {login: "author"}, triggering_actor: {login: "author"},
    conclusion: "failure", head_sha: pr.head.sha, head_repository: pr.head.repo,
    display_title: "PPU CI for PR #42", ...fields,
  };
}

function fixture(attempts, others = []) {
  const run = attempts.at(-1);
  const comments = [];
  const receipts = [];
  const actions = {
    getWorkflowRun: async () => ({data: run}),
    listWorkflowRuns: async args => {
      assert.equal(args.event, undefined);
      assert.equal(args.per_page, 100);
      assert.equal(args.head_sha, undefined);
      return {data: {workflow_runs: [run, ...others].filter(item =>
        (item.workflow || "pr-test-ppu.yml") === args.workflow_id
      ).slice((args.page - 1) * 100, args.page * 100)}};
    },
    listJobsForWorkflowRunAttempt: Symbol("jobs"),
    getWorkflowRunAttempt: async ({attempt_number, run_id}) => {
      const prior = [...attempts, ...others].find(item => item.run_attempt === attempt_number && item.id === run_id);
      assert.ok(prior);
      return {data: prior};
    },
  };
  const github = {
    rest: {
      actions, repos: {getCollaboratorPermissionLevel: async () => ({data: {permission: "read"}})},
      issues: {listComments: Symbol("comments"), listCommentsForRepo: Symbol("receipts")},
    },
    paginate: async (route, args) => {
      if (route === github.rest.issues.listCommentsForRepo) return receipts;
      assert.equal(route, github.rest.issues.listComments);
      assert.equal(args.per_page, 100);
      return comments.filter(c => (c.issue_number || pr.number) === args.issue_number);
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
    github, inspected, comments, receipts,
    history: (at, requester = "author") => findCooldown({github, repo, run, at, requester}),
    manual: () => checkAttempt({github, context, attempt: run.run_attempt}),
  };
}

test("the requester's interval is fixed across failures and expires at the exact boundary", async t => {
  const login = "ppu-test-requester";
  t.after(() => delete permissions[login]);
  for (const value of [undefined, 15, 30, 60, "15", -1, 45, 180]) {
    permissions[login] = {cooldown_interval_minutes: value};
    const minutes = [15, 30, 45, 60].includes(value) ? value : 120;
    for (const count of [1, 2, 5]) {
      const attempts = Array.from({length: count}, (_, i) =>
        attempt(i + 1, (i + 1 - count) * 6, {actor: {login}, triggering_actor: undefined}));
      const f = fixture(attempts);
      assert.match(await f.history(time(minutes) - 1, login), new RegExp(minutes + " minutes"));
      assert.equal(await f.history(time(minutes), login), undefined);
      assert.deepEqual(f.inspected, [[7, count]]);
    }
  }
});

test("a configured zero skips the wait and does not inspect history", async t => {
  const login = "ppu-test-zero";
  permissions[login] = {cooldown_interval_minutes: 0};
  t.after(() => delete permissions[login]);
  const f = fixture([attempt(1, 0), attempt(2, 1, {triggering_actor: {login}})]);
  f.github.rest.actions.listWorkflowRuns = () => assert.fail("unexpected history read");
  assert.equal(await f.history(time(2), login), undefined);
  assert.equal(await f.manual(), undefined);
});

test("successful work on another PR, commit or fork counts only for the same user", async () => {
  for (const fields of [
    {head_sha: "b".repeat(40)},
    {display_title: "PPU CI for PR #43", head_repository: {id: 456}},
    {display_title: "PPU Nightly for PR #44", workflow: "nightly-test-ppu.yml"},
  ]) {
    const current = attempt(1, 20, {conclusion: null, jobs: []});
    const previous = attempt(1, 0, {...fields, id: 9, conclusion: "success",
      run_started_at: iso(3), updated_at: iso(8),
      jobs: [{started_at: iso(4), steps: [{name: "Run registered CPU tests", conclusion: "success"}]}],
    });
    const f = fixture([current], [previous]);
    assert.match(await f.manual(), /120 minutes.*14:00:00/);
    assert.equal(await f.history(time(21), "unrelated"), undefined);
    assert.deepEqual(f.inspected, [[9, 1]]);
  }
});

test("legacy fork runs count by actor without a PR title or association", async () => {
  for (const [workflow, display_title] of [
    ["pr-test-ppu.yml", "PR Test (PPU)"], ["nightly-test-ppu.yml", "Nightly Test (PPU)"],
  ]) {
    const other = attempt(1, 0, {
      id: 9, workflow, display_title, pull_requests: [], head_repository: {id: 456},
    });
    const f = fixture([attempt(1, 5, {jobs: []})], [other]);
    assert.match(await f.manual(), /120 minutes.*14:00:00/);
    assert.equal(await f.history(time(6), "unrelated"), undefined);
  }
});

test("legacy bot work on a fork requires a unique trusted PR head", async () => {
  const fork = {id: 456, owner: {login: "fork-owner"}};
  const head = {repo: fork, ref: "feature", sha: "b".repeat(40)};
  const other = attempt(1, 0, {
    id: 9, workflow: "nightly-test-ppu.yml", display_title: "Nightly Test (PPU)", pull_requests: [],
    head_repository: fork, head_branch: head.ref, head_sha: head.sha,
    actor: {login: "github-actions[bot]"}, triggering_actor: {login: "github-actions[bot]"},
  });
  const f = fixture([attempt(1, 5, {jobs: []})], [other]);
  const candidates = [
    {number: 11, head: {...head, repo: {id: 789}}},
    {number: 12, head: {...head, sha: pr.head.sha}},
    {number: 13, head: {...head, ref: "different"}},
  ];
  f.github.rest.pulls = {list: Symbol("pulls")};
  const paginate = f.github.paginate;
  f.github.paginate = async (route, args) => {
    if (route !== f.github.rest.pulls.list) return paginate(route, args);
    assert.equal(route, f.github.rest.pulls.list);
    assert.deepEqual(args, {...repo, state: "all", head: "fork-owner:feature", per_page: 100});
    return candidates;
  };
  f.github.paginate.iterator = paginate.iterator;
  await assert.rejects(f.manual(), /attribute.*PPU run/);
  candidates.push({number: 43, head, user: pr.user});
  assert.match(await f.manual(), /120 minutes.*14:00:00/);
  assert.equal(await f.history(time(6), "fork-owner"), undefined);
  other.run_attempt = 2;
  f.comments.push(
    {issue_number: 43, id: 3, node_id: "cmd", user: {login: "reviewer"}, body: "/rerun-failed-ci ppu"},
    {issue_number: 43, node_id: "receipt", user: {login: "github-actions[bot]"}, body: "<!-- ppu-rerun 9 2 3 -->"},
  );
  f.github.graphql = async (_, {id}) => ({node: {
    body: f.comments.find(c => c.node_id === id).body, lastEditedAt: null,
  }});
  assert.match(await f.history(time(6), "reviewer"), /120 minutes.*14:00:00/);
  other.run_attempt = 1;
  candidates.push({number: 44, head, user: {login: "other"}});
  await assert.rejects(f.manual(), /attribute.*PPU run/);
  other.jobs = [];
  assert.equal(await f.manual(), undefined);
});

test("nightly plan selftests count only if they ran", async () => {
  const step = {name: "Validate policies and public failure fixtures", conclusion: "skipped"};
  const f = fixture([attempt(1, 0, {jobs: [{started_at: iso(1), steps: [step]}]})]);
  assert.equal(await f.history(time(5)), undefined);
  step.conclusion = "failure";
  assert.match(await f.history(time(5)), /120 minutes.*14:00:00/);
});

test("a verified comment on another PR attributes the bot attempt to its requester", async () => {
  const other = attempt(2, 0, {
    id: 9, display_title: "PPU CI for PR #43", actor: {login: "somebody"},
    triggering_actor: {login: "github-actions[bot]"},
  });
  const f = fixture([attempt(1, 2, {jobs: []})], [other]);
  f.comments.push(
    {issue_number: 43, id: 3, node_id: "cmd", user: {login: "author"}, body: "/rerun-failed-ci"},
    {issue_number: 43, node_id: "receipt", user: {login: "github-actions[bot]"}, body: "<!-- ppu-rerun 9 2 3 -->"},
  );
  f.github.graphql = async (_, {id}) => ({node: {
    body: f.comments.find(c => c.node_id === id).body, lastEditedAt: null,
  }});
  assert.match(await f.manual(), /120 minutes.*14:00:00/);
});

test("only unattributed bot work needs a PR author lookup, which must fail closed", async () => {
  const previous = attempt(1, -180, {actor: {login: "maintainer"}});
  const retry = attempt(2, 0, {
    actor: previous.actor, triggering_actor: {login: "github-actions[bot]"},
    display_title: "Nightly Test (PPU)", pull_requests: [{number: 43}], jobs: [],
  });
  const f = fixture([previous, retry]);
  assert.equal(await f.history(time(5)), undefined);
  delete retry.jobs;
  f.github.rest.pulls = {get: async args => {
    assert.deepEqual(args, {...repo, pull_number: 43});
    return {data: {user: null}};
  }};
  await assert.rejects(f.history(time(5)), /attribute PPU run/);
  f.github.rest.pulls.get = async () => { throw Object.assign(new Error("Not Found"), {status: 404}); };
  await assert.rejects(f.history(time(5)), {status: 404});
  f.comments.push(
    {issue_number: 43, id: 3, node_id: "cmd", user: {login: "other"}, body: "/rerun-failed-ci ppu"},
    {issue_number: 43, node_id: "receipt", user: {login: "github-actions[bot]"}, body: "<!-- ppu-rerun 7 2 3 -->"},
  );
  f.github.graphql = async (_, {id}) => ({node: {
    body: f.comments.find(c => c.node_id === id).body, lastEditedAt: null,
  }});
  f.github.paginate.iterator = () => assert.fail("unexpected job lookup for another user's retry");
  assert.equal(await f.history(time(5)), undefined);
});

test("approval-only failure does not delay the first approved run, even on attempt two", async () => {
  const f = fixture([attempt(1, 0, {jobs: []}), attempt(2, 6, {conclusion: null})]);
  assert.equal(await f.manual(), undefined);
  assert.deepEqual(f.inspected, [[7, 1]]);
});

test("manual failed-job retries use attempt start even if the queue outlasts cooldown", async () => {
  const f = fixture([attempt(1, 0), attempt(2, 150, {run_started_at: iso(1), conclusion: null})]);
  assert.match(await f.manual(), /120 minutes.*14:00:00/);
  assert.deepEqual(f.inspected, [[7, 1]]);
});

test("the current requester's repository role controls the writer exemption", async () => {
  for (const permission of ["write", "maintain", "admin", "read", "triage", "none", "404"]) {
    const f = fixture([attempt(1, 0, {triggering_actor: {login: "requester"}}), attempt(2, 6, {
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
      assert.match(await f.manual(), /120 minutes/);
    }
  }
});

test("manual reruns use the triggering actor's interval, never the original actor's", async t => {
  const login = "ppu-test-manual";
  permissions[login] = {cooldown_interval_minutes: 30};
  t.after(() => delete permissions[login]);
  for (const requester of [login, "unlisted"]) {
    const f = fixture([attempt(1, 0, {triggering_actor: {login: requester}}), attempt(2, 6, {
      actor: {login}, triggering_actor: {login: requester}, conclusion: null,
    })]);
    f.github.rest.repos.getCollaboratorPermissionLevel = async () => ({data: {permission: "read"}});
    assert.match(await f.manual(), requester === login ? /30 minutes/ : /120 minutes/);
  }
});

test("bot retries need an unedited receipt to use the commenter's interval or exemption", async t => {
  permissions["ppu-test-writer"] = {cooldown_interval_minutes: 60};
  t.after(() => delete permissions["ppu-test-writer"]);
  for (const scenario of ["valid", "revoked", "wrong run", "old attempt", "forged",
    "edited receipt", "edited command", "missing command", "unrelated comment", "no receipt"]) {
    const bot = "github-actions[bot]";
    const previous = scenario === "revoked" ? "ppu-test-writer" : "author";
    const f = fixture([
      attempt(1, 0, {triggering_actor: {login: previous}}),
      attempt(2, 6, {triggering_actor: {login: bot}, conclusion: null}),
    ]);
    const command = {id: 21, node_id: "command", user: {login: "ppu-test-writer"}, body: "/rerun-failed-ci ppu"};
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
      return {data: {permission: username === "ppu-test-writer" && scenario !== "revoked" ? "write" : "read"}};
    };
    if (scenario === "valid") assert.equal(await f.manual(), undefined);
    else assert.match(await f.manual(), scenario === "revoked" ? /60 minutes/ : /120 minutes/, scenario);
  }
});

test("denials, cancellations and carried-over green jobs never move the deadline", async () => {
  const f = fixture([
    attempt(1, 0),
    attempt(2, 6, {conclusion: "cancelled", jobs: []}),
    attempt(3, 13, {jobs: [
      {started_at: iso(-4), steps: [{name: "Build native SAIL wheels", conclusion: "success"}]},
      {started_at: iso(9), steps: [
        {name: "Recheck PPU cooldown on partial reruns", conclusion: "failure"},
        {name: "Run registered CPU tests", conclusion: "skipped"},
      ]},
    ]}),
  ]);
  assert.match(await f.history(time(119)), /120 minutes.*14:00:00/);
  assert.equal(await f.history(time(120)), undefined);
  assert.deepEqual(f.inspected.slice(0, 3), [[7, 3], [7, 2], [7, 1]]);
});

test("relabeling and rerunning older runs use the most recent start", async () => {
  const f = fixture([
    attempt(1, -45), attempt(2, 10, {conclusion: null}),
  ], [attempt(1, 0, {id: 3, jobs: [
    {started_at: iso(1), steps: [{name: "Orchestrate PPU Pod with private logs", conclusion: "failure"}]},
  ]})]);
  assert.match(await f.manual(), /120 minutes.*14:00:00/);
  assert.deepEqual(f.inspected, [[3, 1]]);
});

test("a stale workflow event cannot select an unrelated PR head", async () => {
  const f = fixture([attempt(1, 0, {head_sha: "b".repeat(40)})]);
  await assert.rejects(f.manual(), /no longer matches/);
});

test("exclude only the current ID and attempt, even when the same run has five attempts", async () => {
  const current = attempt(5, 40, {conclusion: null});
  const f = fixture([
    attempt(1, 0),
    attempt(2, 10),
    attempt(3, 20, {jobs: []}),
    attempt(4, 30, {jobs: []}),
    current,
  ]);
  assert.match(await f.manual(), /120 minutes.*14:10:00/);
  assert.deepEqual(f.inspected, [[7, 4], [7, 3], [7, 2]]);
  // Unlike a running guard, a comment checks the last attempt itself.
  current.conclusion = "failure";
  assert.match(await f.history(time(46)), /120 minutes.*14:40:00/);
});

test("one timed-out attempt with multiple test shards counts once", async () => {
  const job = {
    started_at: iso(1), conclusion: "timed_out",
    steps: [{name: "Run registered CPU tests", started_at: iso(1), conclusion: "cancelled"}],
  };
  const f = fixture([attempt(1, 0, {conclusion: "timed_out", jobs: [job, job]})]);
  assert.match(await f.history(time(1)), /120 minutes/);
  assert.equal(await f.history(time(120)), undefined);
});

test("a retry after two hours avoids any job-history requests", async () => {
  const f = fixture([attempt(12, 0)]);
  assert.equal(await f.history(time(120)), undefined);
  assert.deepEqual(f.inspected, []);
});

test("only a started workload step counts during a run on another PR", async () => {
  const step = {name: "Run PPU job via Cluster Run action", status: "queued", conclusion: null};
  const other = attempt(1, 0, {
    id: 9, display_title: "PPU CI for PR #43", status: "in_progress", conclusion: null,
    jobs: [{started_at: iso(1), steps: [{name: "Checkout", status: "in_progress"}, step]}],
  });
  const f = fixture([attempt(1, 5, {jobs: []})], [other]);
  assert.equal(await f.history(time(6)), undefined);
  step.status = "in_progress";
  assert.match(await f.history(time(6)), /120 minutes.*14:00:00/);
  assert.match(await f.manual(), /120 minutes.*14:00:00/);
  assert.equal(await f.history(time(6), "somebody-else"), undefined);
});

test("overlapping retries share one reservation per attempt and release it without work", async () => {
  const earlier = attempt(1, -180, {id: 3, jobs: []});
  const pending = attempt(2, 0, {
    id: 3, status: "queued", conclusion: null, display_title: "PPU CI for PR #43", jobs: [],
  });
  const current = attempt(2, 0, {status: "in_progress", conclusion: null, jobs: []});
  const old = attempt(1, -180, {jobs: []});
  const f = fixture([old, current], [earlier, pending]);
  assert.match(await f.manual(), /pending.*run 3, attempt 2/);
  const first = fixture([earlier, pending], [old, current]);
  assert.equal(await first.manual(), undefined);
  assert.equal(await first.manual(), undefined);
  assert.equal(await f.history(time(1), "unrelated"), undefined);
  Object.assign(pending, {status: "completed", conclusion: "failure"});
  assert.equal(await f.manual(), undefined);
});

test("a writer's manual retry never resets the original author's deadline", async () => {
  const f = fixture([attempt(1, 0), attempt(2, 100, {triggering_actor: {login: "maintainer"}})]);
  assert.match(await f.history(time(110)), /14:00:00/);
  assert.equal(await f.history(time(120)), undefined);
  assert.match(await f.history(time(120), "maintainer"), /15:40:00/);
});

test("an isolated EvalScope wheel failure counts without copied native builds or skipped models", async () => {
  const wheel = {name: "Prepare the isolated offline EvalScope wheelhouse", conclusion: "skipped"};
  const f = fixture([attempt(1, -180), attempt(2, 0, {jobs: [
    {started_at: iso(-178), steps: [{name: "Build native SAIL wheel and Recipe bundle", conclusion: "success"}]},
    {started_at: iso(1), steps: [wheel]},
    {started_at: iso(4), steps: [{name: "Run PPU job via Cluster Run action", conclusion: "skipped"}]},
  ]})]);
  assert.equal(await f.history(time(5)), undefined);
  wheel.conclusion = "failure";
  assert.match(await f.history(time(5)), /120 minutes.*14:00:00/);
  assert.equal(await f.history(time(120)), undefined);
});

test("a truncated page does not silently clear the cooldown", async () => {
  const f = fixture([attempt(1, 0, {jobs: []})]);
  f.github.rest.actions.listWorkflowRuns = async () => ({data: {total_count: 101, workflow_runs: []}});
  await assert.rejects(f.manual(), /Incomplete PPU run history/);
});

test("an accepted retry on an old run is found past both page one and the filtered 1000-run cap", async () => {
  const filler = Array.from({length: 1000}, (_, i) =>
    attempt(1, -180 - i, {id: i + 100, actor: {login: "other"}, jobs: []}));
  const other = attempt(2, 3, {
    id: 9, created_at: iso(-2000), display_title: "PPU CI for PR #43",
    status: "in_progress", conclusion: null, jobs: [],
  });
  const f = fixture([attempt(1, 5, {jobs: []})], [...filler, other]);
  assert.match(await f.history(time(6)), /pending.*run 9, attempt 2/);
  assert.match(await f.manual(), /pending.*run 9, attempt 2/);
  other.jobs.push({started_at: iso(4), steps: [{name: "Run registered CPU tests", conclusion: "failure"}]});
  other.status = "completed";
  assert.match(await f.manual(), /14:03:00/);
  assert.match(await f.history(time(6)), /14:03:00/);
});

test("a validated cross-PR receipt finds a missing attempt by ID or fails closed", async () => {
  const bot = {login: "github-actions[bot]"};
  const other = attempt(2, 2, {
    id: 19, triggering_actor: bot, status: "queued", jobs: [], display_title: "PPU CI for PR #43",
  });
  const f = fixture([attempt(1, 4, {jobs: []})], [other]);
  f.github.rest.actions.listWorkflowRuns = async () => ({data: {workflow_runs: []}});
  const receipt = {
    issue_number: 43, created_at: iso(2), node_id: "receipt", user: bot, body: "<!-- ppu-rerun 19 2 3 -->",
  };
  f.receipts.push(receipt);
  f.comments.push(receipt, {
    issue_number: 43, id: 3, node_id: "cmd", user: {login: "author"}, body: "/rerun-failed-ci ppu",
  });
  f.github.graphql = async (_, {id}) => ({node: {
    body: f.comments.find(c => c.node_id === id).body, lastEditedAt: null,
  }});
  const real = f.github.rest.actions.getWorkflowRunAttempt;
  f.github.rest.actions.getWorkflowRunAttempt = async () => {
    throw Object.assign(new Error("attempt unavailable"), {status: 404});
  };
  await assert.rejects(f.history(time(5)), {status: 404});
  await assert.rejects(f.manual(), {status: 404});
  f.github.rest.actions.getWorkflowRunAttempt = real;
  assert.match(await f.manual(), /pending.*run 19, attempt 2/);
  assert.match(await f.history(time(5)), /pending.*run 19, attempt 2/);
  other.jobs.push({started_at: iso(3), steps: [{name: "Run registered CPU tests", status: "in_progress"}]});
  assert.match(await f.history(time(5)), /14:02:00/);
  assert.match(await f.manual(), /14:02:00/);
});

test("bot refreshes of metadata checks never reserve the author's cross-PR retry slot", async () => {
  const other = attempt(2, 0, {
    id: 9, triggering_actor: {login: "github-actions[bot]"}, status: "in_progress", conclusion: null,
    display_title: "PPU checks for PR #43", pull_requests: [{number: 43}], jobs: [],
  });
  const f = fixture([attempt(1, -180)], [other]);
  f.github.rest.pulls = {get: async () => ({data: {user: pr.user}})};
  assert.equal(await f.history(time(5)), undefined);
  assert.equal(await f.history(time(121)), undefined);
  assert.deepEqual(f.inspected, []);

  other.display_title = "PPU CI for PR #43";
  assert.match(await f.history(time(121)), /pending.*run 9, attempt 2/);
});

test("an idle reservation outlives the interval and is released on a no-work completion", async t => {
  const login = "ppu-test-queue";
  permissions[login] = {cooldown_interval_minutes: 15};
  t.after(() => delete permissions[login]);
  const other = attempt(2, 0, {id: 9, triggering_actor: {login}, status: "queued", jobs: []});
  const f = fixture([attempt(1, 16, {jobs: [], triggering_actor: {login}})], [other]);
  assert.match(await f.history(time(16), login), /pending/);
  assert.match(await f.manual(), /pending/);
  other.status = "completed";
  assert.equal(await f.manual(), undefined);
  assert.equal(await f.history(time(16), login), undefined);
});

test("a cancelled workload counts only when the step started on this attempt", async () => {
  const step = {name: "Prepare the isolated offline EvalScope wheelhouse", conclusion: "cancelled"};
  const f = fixture([attempt(1, 0, {conclusion: "cancelled", jobs: [
    {started_at: iso(1), conclusion: "cancelled", steps: [step]},
  ]})]);
  for (const started_at of [null, iso(-1), iso(2)]) {
    step.started_at = started_at;
    const message = await f.history(time(6));
    if (started_at === iso(2)) assert.match(message, /14:00:00/);
    else assert.equal(message, undefined);
  }
});
