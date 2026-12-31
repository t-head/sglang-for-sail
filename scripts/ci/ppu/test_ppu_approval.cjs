// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const approved = require("./ppu_approval.cjs");
const {buildBody} = require("../../../.github/scripts/pr-check-comment.cjs");

const ROOT = path.resolve(__dirname, "../../..");

const head = "a".repeat(40);
const other = "b".repeat(40);
const yuheSha = "c".repeat(40);
const base = "release/v0.5.23";

async function checkCallerProtection(request, sha) {
  const original = process.env.GITHUB_REF_PROTECTED;
  try {
    process.env.GITHUB_REF_PROTECTED = "false";
    assert.deepEqual(await approved.resolve(request), {approved: true, sha});
    process.env.GITHUB_REF_PROTECTED = "true";
    assert.deepEqual(await approved.resolve(request), {
      approved: true, sha, protectedTarget: true, protectedBranch: request.context.ref.slice("refs/heads/".length),
    });
  } finally {
    if (original === undefined) delete process.env.GITHUB_REF_PROTECTED;
    else process.env.GITHUB_REF_PROTECTED = original;
  }
}

function fixture(label = "run-ci-ppu") {
  const repo = {owner: "t-head", repo: "sglang-for-sail", defaultBranch: "main"};
  const pr = {
    number: 268, state: "open", draft: false, base: {ref: base},
    head: {sha: head, ref: "feature/topic", repo: {id: 123, owner: {login: "contributor"}, name: "fork"}},
    labels: [{name: "run-ci"}, {name: label}],
  };
  const context = {
    repo: {owner: repo.owner, repo: repo.repo},
    eventName: "pull_request_target", actor: "github-actions[bot]",
    ref: "refs/heads/" + base, sha: other,
    payload: {action: "synchronize", pull_request: structuredClone(pr)},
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
        owner: "contributor", repo: "fork", ref: "refs/heads/feature/topic",
        direction: "desc", per_page: 1,
      });
      return {data: [change]};
    },
  };
  return {github, context, label, pr, timeline, change, repo, branchActivity};
}

test("approval fails closed when a push or label change races the comment lookup", async () => {
  for (const mutate of [
    f => { f.pr.head.sha = other; },
    f => { f.pr.labels = []; },
    f => { f.timeline.push({...f.timeline[0], id: 2}); },
    f => { f.change.id = 2; }, // Same SHA and timestamp, different push.
    f => { f.change.timestamp = "2026-11-20T10:04:00Z"; },
  ]) {
    const f = fixture();
    f.pr.base.ref = f.context.payload.pull_request.base.ref = "sail/v1.0.1";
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
  for (const label of ["run-ci-ppu", "run-ci-ppu-nightly", "run-ci-cpu-unit"]) {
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

test("CPU unit approval still requires run-ci and run-ci-cpu-unit", async () => {
  const f = fixture("run-ci-cpu-unit");
  assert.equal(await approved(f), true);
  f.pr.labels = [{name: "run-ci-cpu-unit"}];
  assert.equal(await approved(f), false);
});

test("approved PR cache target uses the live stack root even when the event omits it", async () => {
  const f = fixture();
  f.pr.base.ref = f.context.payload.pull_request.base.ref = "feature/parent";
  f.pr.stack = {base: {ref: "release/v1.0.0"}};
  assert.deepEqual(await approved.resolve(f), {approved: true, sha: head, targetBranch: "release/v1.0.0"});
  f.context.payload.pull_request.stack = {base: {ref: "release/other"}};
  assert.equal(await approved(f), false);
});

test("release Fast Sanity authorizes only a fresh, unedited maintainer comment", async () => {
  const f = fixture();
  f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
  f.timeline[0].created_at = "2026-11-20T09:55:00Z";
  const comment = {
    node_id: "approval",
    body: "/approve-ci",
    created_at: "2026-11-20T10:01:00Z",
    updated_at: "2026-11-20T10:01:00Z",
    user: {login: "maintainer"},
  };
  const paginate = f.github.paginate;
  f.github.graphql = async () => ({node: {lastEditedAt: comment.lastEditedAt ?? null, body: comment.body}});
  const comments = Symbol("comments");
  f.github.rest.issues.listComments = comments;
  f.github.paginate = async (route, args) => route === comments ? [comment] : paginate(route, args);
  assert.equal(await approved(f), true);
  f.change.timestamp = "2026-11-20T10:02:00Z";
  assert.equal(await approved(f), false, "a force-push back to the same SHA still requires approval");
  f.change.timestamp = "2026-11-20T10:00:00Z";
  comment.lastEditedAt = "2026-11-20T10:03:00Z";
  assert.equal(await approved(f), false, "an edited comment does not approve");
  comment.lastEditedAt = null;
  comment.user.login = "contributor";
  assert.equal(await approved(f), false, "an unprivileged commenter does not approve");
  comment.user.login = "maintainer";
  comment.body = "/rerun-failed-ci";
  assert.equal(await approved(f), false, "retry does not approve");

  // The initial command precedes the label applied by the handler.
  f.timeline[0].actor.login = "github-actions[bot]";
  f.timeline[0].created_at = "2026-11-20T10:02:00Z";
  comment.body = "/approve-ci";
  assert.equal(await approved(f), false, "approval requires an existing label");
  comment.body = "/tag-and-rerun-ci ppu";
  assert.equal(await approved(f), true, "the maintainer's initial command approves the head");
  f.github.graphql = async () => ({node: {
    lastEditedAt: comment.created_at, body: comment.body, author: comment.user,
  }});
  assert.equal(await approved(f), false, "same-second edit invalidates approval");
  f.github.graphql = async () => ({node: null});
  assert.equal(await approved(f), false, "missing edit history cannot approve");
});

test("author retries can reuse a maintainer's approval but cannot replace it after a push", async () => {
  const f = fixture();
  f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
  f.pr.user = {login: "contributor"};
  f.timeline[0].actor.login = "github-actions[bot]";
  const comments = [];
  const paginate = f.github.paginate;
  f.github.rest.issues.listComments = Symbol("comments");
  f.github.paginate = async (route, args) => route === f.github.rest.issues.listComments
    ? [...comments] : paginate(route, args);
  f.github.graphql = async (_, {id}) => ({
    node: {lastEditedAt: null, body: comments.find(item => item.node_id === id).body},
  });
  function post(user, body, minute) {
    comments.push({
      node_id: String(comments.length), user, body,
      created_at: `2026-11-20T10:0${minute}:00Z`,
    });
  }
  post({login: "maintainer"}, "/approve-ci", 2);
  post(f.pr.user, "/rerun-failed-ci ppu", 3);
  assert.equal(await approved(f), true);
  f.change.timestamp = "2026-11-20T10:04:00Z";
  for (const body of ["/rerun-failed-ci", "/rerun-failed-ci ppu", "/approve-ci", "/tag-and-rerun-ci ppu"]) {
    post(f.pr.user, body, 5);
    assert.equal(await approved(f), false, body);
  }
  post({login: "maintainer"}, "/approve-ci", 6);
  assert.equal(await approved(f), true);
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

test("publication rechecks the approved branch within the same attempt", async t => {
  const f = fixture();
  const branch = "release/v1.0.0";
  const live = {name: branch, protected: true, commit: {sha: head}};
  f.repo.defaultBranch = "sail_ci_cd";
  Object.assign(f.context, {ref: "refs/heads/sail_ci_cd", eventName: "schedule"});
  const getBranch = t.mock.method(f.github.rest.repos, "getBranch", async () => ({data: live}));
  const plan = await approved.resolve({...f, ref: branch});
  const request = {
    github: f.github, repo: f.context.repo, branch: plan.protectedBranch,
    sha: head, protectedSha: plan.sha,
  };
  assert.equal(await approved.canPublishCache(request), true);
  assert.deepEqual(getBranch.mock.calls.at(-1).arguments, [{...f.context.repo, branch}]);
  assert.equal(await approved.canPublishCache({...request, branch: ""}), false);
  assert.equal(await approved.canPublishCache({...request, sha: other}), false);
  assert.equal(await approved.canPublishCache({...request, protectedSha: ""}), false);

  // Keep the saved approval unchanged throughout the matrix.
  live.commit.sha = other;
  assert.equal(await approved.canPublishCache(request), false);
  live.commit.sha = head;
  live.protected = false;
  assert.equal(await approved.canPublishCache(request), false);
  live.protected = true;
  live.name = base;
  assert.equal(await approved.canPublishCache(request), false);
  for (const status of [403, 404, 429, 503]) {
    f.github.rest.repos.getBranch = async () => { throw Object.assign(new Error(), {status}); };
    assert.equal(await approved.canPublishCache(request), false);
  }
});

test("same-branch reruns can publish only from the current protected head", async t => {
  const original = process.env.GITHUB_TRIGGERING_ACTOR;
  const protection = process.env.GITHUB_REF_PROTECTED;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = original;
    if (protection === undefined) delete process.env.GITHUB_REF_PROTECTED;
    else process.env.GITHUB_REF_PROTECTED = protection;
  });
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  process.env.GITHUB_REF_PROTECTED = "true";
  for (const eventName of ["workflow_dispatch", "schedule", "push"]) {
    const f = fixture();
    const branch = eventName === "schedule" ? f.repo.defaultBranch : base;
    Object.assign(f.context, {eventName, actor: "maintainer", ref: `refs/heads/${branch}`, sha: head});
    const live = {name: branch, protected: true, commit: {sha: head}};
    f.github.rest.repos.getBranch = async args => {
      assert.deepEqual(args, {...f.context.repo, branch});
      return {data: live};
    };
    assert.deepEqual(await approved.resolve(f), {approved: true, sha: head, protectedTarget: true, protectedBranch: branch});

    // A rerun retains the event's original SHA and protection flag.
    const readOnly = {approved: true, sha: head};
    live.commit.sha = other;
    for (const ref of ["", head, branch, f.context.ref]) {
      assert.deepEqual(await approved.resolve({...f, ref}), readOnly);
    }
    live.commit.sha = head;
    live.protected = false;
    assert.deepEqual(await approved.resolve(f), readOnly);
    live.protected = true;
    live.name = "renamed";
    assert.deepEqual(await approved.resolve(f), readOnly);
    for (const status of [404, 429, 503, undefined]) {
      f.github.rest.repos.getBranch = async () => { throw Object.assign(new Error(), {status}); };
      assert.deepEqual(await approved.resolve(f), readOnly);
    }
  }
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
  // Cross-branch callers need a successful lookup to authorize the job itself.
  const getBranch = f.github.rest.repos.getBranch;
  const outage = Object.assign(new Error("unavailable"), {status: 503});
  f.github.rest.repos.getBranch = async () => { throw outage; };
  await assert.rejects(approved.resolve({...f, ref: base}), outage);
  f.github.rest.repos.getBranch = getBranch;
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
  assert.deepEqual(parentGate, {approved: true, sha: yuheSha, sourceBranch: "yuhe/v1.0.0"});
  const nestedGate = await approved.resolve({...f, ref: parentGate.sha});
  assert.deepEqual(nestedGate, {approved: true, sha: yuheSha});

  const releaseGate = await approved.resolve({...f, ref: "release/v1.0.0"});
  assert.deepEqual(releaseGate, {
    approved: true, sha: head, protectedTarget: true,
    protectedBranch: "release/v1.0.0", sourceBranch: "release/v1.0.0",
  });
  // Unapproved 40-char SHA must fail closed.
  const unapprovedSha = "d".repeat(40);
  assert.deepEqual(await approved.resolve({...f, ref: unapprovedSha}), {approved: false, sha: ""});

  // Two protected branches contain this SHA. Only a named source or a
  // unique match can identify which head to recheck after the matrix.
  const pinned = {...f, ref: releaseGate.sha};
  assert.deepEqual(await approved.resolve(pinned), {approved: true, sha: head});
  const expected = {approved: true, sha: head, protectedTarget: true, protectedBranch: releaseGate.sourceBranch};
  assert.deepEqual(await approved.resolve({...pinned, sourceBranch: releaseGate.sourceBranch}), expected);
  f.github.paginate = async () => [{name: releaseGate.sourceBranch, protected: true, commit: {sha: head}}];
  assert.deepEqual(await approved.resolve(pinned), releaseGate);

  const yuhe = {name: "yuhe/v1.0.0", protected: true, commit: {sha: head}};
  f.github.rest.repos.getBranch = async () => ({data: yuhe});
  assert.deepEqual(await approved.resolve(pinned), {approved: true, sha: head});
  f.github.paginate = async () => { throw new Error("unavailable"); };
  assert.deepEqual(await approved.resolve(pinned), {approved: true, sha: head});
});

test("a pinned head shared by a release and an ordinary branch keeps its original approval", async t => {
  const f = fixture("run-ci-ppu");
  const release = "sail/v1.0.1";
  const ordinary = "yuhe/v1.0.0";
  f.repo.defaultBranch = "sail_ci_cd";
  Object.assign(f.context, {ref: "refs/heads/sail_ci_cd", actor: "maintainer"});
  f.branchActivity["refs/heads/" + ordinary].after = head;
  t.mock.method(f.github.rest.repos, "getBranch", async ({branch}) => ({
    data: {name: branch, protected: branch === release, commit: {sha: head}},
  }));
  const original = process.env.GITHUB_TRIGGERING_ACTOR;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = original;
  });
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  const denied = {approved: false, sha: ""};
  for (const eventName of ["schedule", "workflow_dispatch"]) {
    f.context.eventName = eventName;
    for (const ref of [ordinary, release]) {
      const parent = await approved.resolve({...f, ref});
      assert.equal(parent.sourceBranch, ref);
      const pinned = {...f, ref: parent.sha, sourceBranch: parent.sourceBranch};
      const nested = await approved.resolve(pinned);
      assert.equal(nested.approved, true);
      assert.equal(nested.sha, head);
      assert.equal(nested.protectedTarget === true, ref === release);
      assert.deepEqual(await approved.resolve({...pinned, ref: other}), denied);
    }
    // A bare SHA has no evidence of which coincident head was selected.
    assert.deepEqual(await approved.resolve({...f, ref: head}), {approved: true, sha: head});
    assert.deepEqual(await approved.resolve({...f, ref: head, sourceBranch: "feature/x"}), denied);
  }
  f.github.rest.repos.getBranch = async ({branch}) => ({
    data: {name: branch, protected: false, commit: {sha: head}},
  });
  assert.deepEqual(await approved.resolve({...f, ref: head, sourceBranch: release}), denied);
});

test("the default Nightly dispatcher pins the verified sail head even when yuhe shares it", async t => {
  const f = fixture("run-ci-ppu-nightly");
  const branch = "sail/v1.0.1";
  f.repo.defaultBranch = "sail_ci_cd";
  Object.assign(f.context, {ref: "refs/heads/sail_ci_cd", eventName: "schedule"});
  f.branchActivity["refs/heads/yuhe/v1.0.0"].after = head;
  t.mock.method(f.github.rest.repos, "getBranch", async ({branch: name}) => ({
    data: {name, protected: name === branch, commit: {sha: head}},
  }));
  const request = {
    ...f, ref: head, dispatchTarget: head,
    callerWorkflow: "t-head/sglang-for-sail/.github/workflows/nightly-dispatch-ppu.yml@refs/heads/sail_ci_cd",
  };
  assert.deepEqual(await approved.resolve(request), {approved: true, sha: head, protectedTarget: true, protectedBranch: branch});
  assert.deepEqual(await approved.resolve({...request, dispatchTarget: ""}), {approved: true, sha: head});
  assert.deepEqual(await approved.resolve({...request, callerWorkflow: "other"}), {approved: true, sha: head});
  f.context.payload.inputs = {target_ref: "yuhe/v1.0.0"};
  assert.deepEqual(await approved.resolve(request), {approved: false, sha: ""});
  delete f.context.payload.inputs;
  assert.deepEqual(await approved.resolve({...request, dispatchTarget: other, ref: other}), {approved: false, sha: ""});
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
    sourceBranch: "yuhe/v1.0.0",
  });
  assert.deepEqual(await approved.resolve({...f, ref: "release/v1.0.0"}), {
    approved: true,
    sha: head,
    protectedTarget: true,
    protectedBranch: "release/v1.0.0",
    sourceBranch: "release/v1.0.0",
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

test("manual E2E performance pins full SHAs from protected release history only", async t => {
  const f = fixture("run-ci-ppu-e2e-perf");
  const branch = "release/v1.0.0";
  const sha = "d".repeat(40);
  const bot = "trusted-app[bot]";
  const denied = {approved: false, sha: ""};
  const invalid = /full commit SHA from protected release/;
  const original = process.env.GITHUB_TRIGGERING_ACTOR;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = original;
  });
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  const request = (ref = sha, overrides = {}, collection = "e2e_perf") => ({
    ...f, ref, allowedDispatchBots: bot,
    context: {
      ...f.context, eventName: "workflow_dispatch", actor: "maintainer",
      ref: `refs/heads/${branch}`, sha: head,
      payload: {inputs: {collection, target_ref: ref}}, ...overrides,
    },
  });
  let comparison = {status: "behind", merge_base_commit: {sha}};
  f.github.rest.repos.compareCommitsWithBasehead = async args => {
    assert.deepEqual(args, {...f.context.repo, basehead: `${head}...${sha}`, per_page: 1});
    if (comparison instanceof Error) throw comparison;
    return {data: comparison};
  };
  assert.deepEqual(await approved.resolve(request()), {approved: true, sha});
  assert.deepEqual(await approved.resolve(request(head)), {approved: true, sha: head});
  await checkCallerProtection(request(""), head);
  for (const status of ["diverged", "ahead"]) {
    comparison = {status, merge_base_commit: {sha: head}};
    await assert.rejects(approved.resolve(request()), invalid);
  }
  comparison = {status: "behind", merge_base_commit: {sha: other}};
  await assert.rejects(approved.resolve(request()), invalid);
  comparison = Object.assign(new Error("Not found"), {status: 404});
  await assert.rejects(approved.resolve(request()), invalid);
  for (const ref of [sha.slice(0, 8), branch, "1.0.0+v0.1.0"]) {
    await assert.rejects(approved.resolve(request(ref)), invalid);
  }
  for (const candidate of [
    {...request(), ref: head},
    {...request(), label: "run-ci-ppu-multinode"},
    request(sha, {actor: "contributor"}),
    request(sha, {actor: bot}),
    request(sha, {ref: `refs/heads/${base}`}),
    request(sha, {ref: "refs/heads/feature/perf"}),
    request(sha, {eventName: "schedule"}),
    request(sha, {}, "ptg"),
  ]) {
    assert.deepEqual(await approved.resolve(candidate), denied);
  }
  for (const actor of ["contributor", bot]) {
    process.env.GITHUB_TRIGGERING_ACTOR = actor;
    assert.deepEqual(await approved.resolve(request()), denied);
  }
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  f.github.rest.repos.getBranch = async () => ({data: {name: branch, protected: false, commit: {sha: head}}});
  await assert.rejects(approved.resolve(request(head)), invalid);
});

test("manual unit tests and light perf can pin an approved release from a workflow branch", async t => {
  const f = fixture();
  const original = process.env.GITHUB_TRIGGERING_ACTOR;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = original;
  });
  f.context.eventName = "workflow_dispatch";
  f.context.ref = "refs/heads/ci/ut_perf";
  f.context.actor = "maintainer";
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";

  const denied = {approved: false, sha: ""};
  assert.deepEqual(await approved.resolve({...f, ref: base}), denied);
  for (const label of ["run-ci-ppu", "run-ci-ppu-multinode"]) {
    const request = {...f, label, allowReleaseTarget: true};
    assert.deepEqual(await approved.resolve(request), {approved: true, sha: other});
    for (const [ref, sha] of [[base, head], [head, head], ["yuhe/v1.0.0", yuheSha]]) {
      const result = await approved.resolve({...request, ref});
      assert.equal(result.approved, true);
      assert.equal(result.sha, sha);
      assert.equal(result.protectedTarget === true, ref === base);
    }
    for (const ref of ["feature/untrusted", "release/unprotected", "d".repeat(40)]) {
      assert.deepEqual(await approved.resolve({...request, ref}), denied);
    }
  }
  const request = {...f, ref: base, allowReleaseTarget: true};
  assert.deepEqual(await approved.resolve({...request, label: "run-ci-ppu-nightly"}), denied);
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(await approved.resolve(request), denied);
  process.env.GITHUB_TRIGGERING_ACTOR = "trusted-app[bot]";
  assert.deepEqual(await approved.resolve({
    ...request, allowedDispatchBots: "trusted-app[bot]",
  }), denied);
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
    {approved: true, sha: yuheSha, sourceBranch: "yuhe/v1.0.0"},
  );
  assert.deepEqual(
    await approved.resolve({...f, ref: "release/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: head, protectedTarget: true, protectedBranch: "release/v1.0.0", sourceBranch: "release/v1.0.0"},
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
    {approved: true, sha: yuheSha, sourceBranch: "yuhe/v1.0.0"},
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
    {approved: true, sha: head, protectedTarget: true, protectedBranch: "release/v1.0.0"},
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

test("multinode host-access approval requires dedicated run-ci-ppu-multinode label on PRs", async () => {
  // Standard PR approval (run-ci + run-ci-ppu) must NOT satisfy run-ci-ppu-multinode.
  const std = fixture("run-ci-ppu");
  assert.equal(await approved({...std, label: "run-ci-ppu-multinode"}), false);

  // Dedicated fresh run-ci-ppu-multinode label from a maintainer approves the PR SHA.
  const multi = fixture("run-ci-ppu-multinode");
  assert.deepEqual(await approved.resolve(multi), {approved: true, sha: head, targetBranch: base});
});

test("multi-node dispatch rejects approval withdrawn or replaced during the permission check", async () => {
  for (const reapply of [false, true]) {
    const f = fixture("run-ci-ppu-multinode");
    f.pr.base.ref = f.context.payload.pull_request.base.ref = "release/v1.0.0";
    f.timeline[0].id = 1;
    f.github.rest.pulls.get = async () => ({data: structuredClone(f.pr)});
    f.github.rest.repos.getCollaboratorPermissionLevel = async () => {
      f.timeline.push({...f.timeline[0], id: 2, event: "unlabeled"});
      if (reapply) f.timeline.push({...f.timeline[0], id: 3});
      else f.pr.labels = [];
      return {data: {permission: "maintain"}};
    };
    assert.equal(await approved(f), false);
  }
});

test("PPU approval works with workload label alone and preserves dual-label compatibility", async () => {
  for (const label of ["run-ci-ppu", "run-ci-ppu-nightly", "run-ci-ppu-multinode", "run-ci-ppu-e2e-perf"]) {
    const single = fixture(label);
    single.pr.labels = [{name: label}];
    assert.deepEqual(await approved.resolve(single), {approved: true, sha: head, targetBranch: base});

    const dual = fixture(label);
    dual.pr.labels = [{name: "run-ci"}, {name: label}];
    assert.deepEqual(await approved.resolve(dual), {approved: true, sha: head, targetBranch: base});

    const runCiOnly = fixture(label);
    runCiOnly.pr.labels = [{name: "run-ci"}];
    assert.equal(await approved(runCiOnly), false);
  }
});

test("performance workload label alone binds fresh current-head approval for every PR event", async () => {
  for (const action of ["labeled", "synchronize", "reopened"]) {
    const f = fixture("run-ci-ppu-e2e-perf");
    f.pr.labels = [{name: f.label}];
    f.context.payload.pull_request.labels = structuredClone(f.pr.labels);
    f.context.payload.action = action;
    f.context.payload.label = {name: f.label};
    assert.deepEqual(await approved.resolve(f), {approved: true, sha: head, targetBranch: base});
    assert.equal(await approved({...f, label: "run-ci-ppu-multinode"}), false);
    assert.equal(await approved({...f, label: "run-ci-ppu"}), false);
    assert.equal(await approved({...f, ref: other}), false);
    f.change.timestamp = f.timeline[0].created_at;
    assert.deepEqual(await approved.resolve(f), {approved: false, sha: ""});
    f.change.timestamp = "2026-11-20T10:00:00Z";
    f.timeline[0].actor.login = "contributor";
    assert.equal(await approved(f), false);
    f.timeline[0].actor.login = "maintainer";
    f.pr.head.sha = other;
    assert.equal(await approved(f), false);
  }
});

test("two-event workflow routing ignores subsequent run-ci labeling on release/v1.0.0", () => {
  const prWorkflow = fs.readFileSync(path.join(ROOT, ".github/workflows/pr-test-ppu.yml"), "utf8");
  const nightlyWorkflow = fs.readFileSync(path.join(ROOT, ".github/workflows/nightly-test-ppu.yml"), "utf8");

  assert.doesNotMatch(prWorkflow, /\["run-ci","run-ci-ppu"\]/);
  assert.match(prWorkflow, /contains\(fromJSON\('\["run-ci-ppu","run-ci-ppu-e2e-perf"\]'\), github\.event\.label\.name\)/);
  assert.doesNotMatch(nightlyWorkflow, /\["run-ci","run-ci-ppu-nightly","run-ci-ppu-multinode"\]/);
  assert.match(nightlyWorkflow, /contains\(fromJSON\('\["run-ci-ppu-nightly","run-ci-ppu-multinode"\]'\), github\.event\.label\.name\)/);
});

test("pr-check-comment appends PPU run-ci-ppu guidance only for PPU target branches on t-head/sglang-for-sail", async () => {
  const failed = [{
    check: {name: "Lint", quoteErrors: false, hint: "Run pre-commit locally."},
    run: {id: 101, html_url: "https://github.com/t-head/sglang-for-sail/actions/runs/101"},
  }];
  for (const pr of [
    {base: {ref: "release/v1.0.0"}},
    {base: {ref: "sail/v1.0.1"}},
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

test("overlapping run-ci-ppu-nightly and run-ci-ppu-multinode label events give single-run ownership across both orders", async () => {
  for (const [firstLabel, secondLabel] of [
    ["run-ci-ppu-nightly", "run-ci-ppu-multinode"],
    ["run-ci-ppu-multinode", "run-ci-ppu-nightly"],
  ]) {
    // 1) Second label lands before first inner approval reads live PR labels / timeline.
    const firstOverlap = fixture(firstLabel);
    firstOverlap.context.payload.action = "labeled";
    firstOverlap.context.payload.label = {name: firstLabel};
    firstOverlap.context.payload.pull_request.labels = [{name: firstLabel}];
    firstOverlap.pr.labels = [{name: firstLabel}, {name: secondLabel}];
    firstOverlap.timeline.splice(
      0,
      firstOverlap.timeline.length,
      {event: "labeled", label: {name: firstLabel}, actor: {login: "maintainer"}, created_at: "2026-11-20T10:01:00Z"},
      {event: "labeled", label: {name: secondLabel}, actor: {login: "maintainer"}, created_at: "2026-11-20T10:02:00Z"},
    );
    assert.deepEqual(await approved.resolve({...firstOverlap, label: firstLabel}), {approved: true, sha: head, targetBranch: base});
    assert.deepEqual(await approved.resolve({...firstOverlap, label: secondLabel}), {approved: false, sha: ""});

    // 2) Both labels appear in webhook snapshot simultaneously (first event still defers second label).
    firstOverlap.context.payload.pull_request.labels = [{name: firstLabel}, {name: secondLabel}];
    assert.deepEqual(await approved.resolve({...firstOverlap, label: firstLabel}), {approved: true, sha: head, targetBranch: base});
    assert.deepEqual(await approved.resolve({...firstOverlap, label: secondLabel}), {approved: false, sha: ""});

    // 3) Second label event approves both labels and owns multi-node scheduling.
    const secondEvent = fixture(secondLabel);
    secondEvent.context.payload.action = "labeled";
    secondEvent.context.payload.label = {name: secondLabel};
    secondEvent.context.payload.pull_request.labels = [{name: firstLabel}, {name: secondLabel}];
    secondEvent.pr.labels = [{name: firstLabel}, {name: secondLabel}];
    secondEvent.timeline.splice(0, secondEvent.timeline.length, ...firstOverlap.timeline);
    assert.deepEqual(await approved.resolve({...secondEvent, label: firstLabel}), {approved: true, sha: head, targetBranch: base});
    assert.deepEqual(await approved.resolve({...secondEvent, label: secondLabel}), {approved: true, sha: head, targetBranch: base});

    // 4) Non-paired synchronize / run-ci notifications preserve dual-label approval.
    const syncEvent = fixture(firstLabel);
    syncEvent.context.payload.action = "synchronize";
    delete syncEvent.context.payload.label;
    syncEvent.pr.labels = [{name: firstLabel}, {name: secondLabel}];
    syncEvent.timeline.splice(0, syncEvent.timeline.length, ...firstOverlap.timeline);
    assert.deepEqual(await approved.resolve({...syncEvent, label: firstLabel}), {approved: true, sha: head, targetBranch: base});
    assert.deepEqual(await approved.resolve({...syncEvent, label: secondLabel}), {approved: true, sha: head, targetBranch: base});
  }
});

test("sail branch dispatch requires the protected v1.0.1 head, including for bots", async t => {
  const f = fixture();
  const branch = "sail/v1.0.1";
  const sha = "d".repeat(40);
  const bot = "ci[bot]";
  f.repo.defaultBranch = "sail_ci_cd";
  f.allowedDispatchBots = bot;
  t.mock.method(f.github.rest.repos, "getBranch", async ({branch: name}) => ({
    data: {name, protected: true, commit: {sha}},
  }));
  f.github.paginate = async () => [{name: branch, protected: true, commit: {sha}}];
  const previous = process.env.GITHUB_TRIGGERING_ACTOR;
  t.after(() => {
    if (previous === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = previous;
  });
  process.env.GITHUB_TRIGGERING_ACTOR = bot;
  Object.assign(f.context, {eventName: "workflow_dispatch", actor: bot, ref: "refs/heads/sail_ci_cd"});
  assert.deepEqual(await approved.resolve({...f, ref: branch}), {
    approved: true, sha, protectedTarget: true, protectedBranch: branch, sourceBranch: branch,
  });
  // The bot supplied no branch and both protected heads share this SHA.
  assert.deepEqual(await approved.resolve({...f, ref: sha}), {approved: true, sha});
  for (const ref of ["sail/other", "sail/v1.0.10", "e".repeat(40)]) {
    assert.equal(await approved({...f, ref}), false);
  }
  Object.assign(f.context, {ref: "refs/heads/" + branch, sha});
  assert.equal(await approved(f), true);
  f.github.rest.repos.getBranch = async () => ({data: {name: branch, protected: false, commit: {sha}}});
  assert.equal(await approved(f), false);
});
