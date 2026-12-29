// SPDX-License-Identifier: Apache-2.0
const {retryCommenter} = require("../../../scripts/ci/ppu/ppu_slash_approval.cjs");
const DEFAULT_MINUTES = 120;
const MINUTE = 60_000;
const ACTIVE = new Set(["queued", "in_progress", "pending", "waiting", "requested"]);

function cooldownMinutes(requester) {
  // Both entry points load this module from sail_ci_cd. Resolve the policy
  // alongside it, never from the candidate checkout or a fork.
  try {
    const permissions = require("../../CI_PERMISSIONS.json");
    const minutes = permissions[requester]?.cooldown_interval_minutes;
    return Number.isFinite(minutes) && minutes >= 0 ? Math.min(DEFAULT_MINUTES, minutes) : DEFAULT_MINUTES;
  } catch {
    console.warn("Could not read CI_PERMISSIONS.json. Using the default PPU cooldown.");
    return DEFAULT_MINUTES;
  }
}

// Only steps from the trusted release workflows qualify. A failed approval,
// finish-only retry or cooldown rejection must never start another cooldown.
const WORK_STEPS = new Set([
  "Run Recipe and PPU infrastructure selftests",
  "Validate policies and public failure fixtures",
  "Prepare the isolated offline EvalScope wheelhouse",
  "Build native SAIL wheels",
  "Build native SAIL wheel and Recipe bundle",
  "Run registered CPU tests",
  "Orchestrate PPU Pod with private logs",
  "Run PPU job via Cluster Run action",
  "Run multi-node PPU Pods via Cluster Run action",
]);

async function ranWork(github, target, attempt) {
  const started = Date.parse(attempt.run_started_at);
  if (!Number.isFinite(started)) throw new Error("Missing PPU attempt start time");
  // Partial reruns copy green jobs (and their old timestamps) into a new
  // attempt. Use attempt-specific pages, since filter=all can return 502.
  for await (const {data} of github.paginate.iterator(
    github.rest.actions.listJobsForWorkflowRunAttempt, {...target, per_page: 30},
  )) {
    for (const job of data) {
      if (!(Date.parse(job.started_at) >= started)) continue;
      for (const step of job.steps || []) {
        if (!WORK_STEPS.has(step.name)) continue;
        if (step.status === "in_progress") return true;
        if (["success", "failure", "timed_out", "action_required"].includes(step.conclusion)) return true;
        if (job.conclusion === "timed_out" && step.conclusion === "cancelled") return true;
      }
    }
  }
  return false;
}

async function legacyPullRequest(github, repo, item) {
  // Old fork runs may have neither a PR number in the title nor an API
  // association. The fork owner is not necessarily the PR author.
  const owner = item.head_repository?.owner?.login;
  const candidates = owner && item.head_repository.id && item.head_branch && item.head_sha
    ? await github.paginate(github.rest.pulls.list, {
      ...repo, state: "all", head: `${owner}:${item.head_branch}`, per_page: 100,
    }) : [];
  const matches = candidates.filter(({head}) => head.repo?.id === item.head_repository.id &&
    head.ref === item.head_branch && head.sha === item.head_sha);
  if (matches.length !== 1 || !matches[0].user?.login) {
    throw new Error(`Cannot safely attribute legacy PPU run ${item.id}`);
  }
  return matches[0];
}

// A rerun retains the initial actor even when someone else clicks Re-run.
function triggeringLogin(run) {
  return run.triggering_actor?.login || run.actor?.login;
}

// Reserve an accepted retry until GitHub reports the first workload step.
// An attempt that ends at the gate releases its slot without starting a timer.
async function requesterWork(github, repo, target, item, requester, reserve) {
  const actor = triggeringLogin(item);
  const bot = actor === "github-actions[bot]";
  if (!bot && actor !== requester) return;
  const match = /^PPU (?:CI|Performance|Nightly) for PR #(\d+)$/.exec(item.display_title);
  const number = match ? Number(match[1]) : item.pull_requests?.[0]?.number;
  const commenter = bot && number && await retryCommenter(github, repo, number, item);
  if (commenter && commenter !== requester) return;

  const worked = await ranWork(github, target, item);
  if (!worked && !reserve) return;
  if (bot && !commenter) {
    // Missing or edited receipts cannot erase work. Avoid an author lookup
    // for completed attempts that never got past approval.
    const pr = number
      ? (await github.rest.pulls.get({...repo, pull_number: number})).data
      : await legacyPullRequest(github, repo, item);
    if (!pr?.user?.login) throw new Error(`Cannot safely attribute PPU run ${item.id}`);
    const legacy = !number && await retryCommenter(github, repo, pr.number, item);
    if ((legacy || pr.user.login) !== requester) return;
  }
  return worked ? "started" : "pending";
}

async function recentRuns(github, repo, workflow_id) {
  const {data} = await github.rest.actions.listWorkflowRuns({
    ...repo, workflow_id, event: "pull_request_target", per_page: 100,
  });
  return data.workflow_runs;
}

async function findCooldown({github, repo, run, requester, at = Date.now(), running = false}) {
  if (!Number.isFinite(at)) throw new Error("Missing PPU retry time");
  if (!requester) throw new Error("Missing PPU requester");
  const minutes = cooldownMinutes(requester);
  if (minutes === 0) return;

  // As in pr-gate, inspect the user's recent runs across PRs and commits,
  // including successful work. GitHub lists only the latest attempt per run.
  const actions = github.rest.actions;
  const runs = new Map();
  for (const workflow_id of ["pr-test-ppu.yml", "nightly-test-ppu.yml"]) {
    for (const item of await recentRuns(github, repo, workflow_id)) runs.set(String(item.id), item);
  }
  // The list endpoint can lag behind the current attempt.
  runs.set(String(run.id), run);
  const pending = [...runs.values()];
  const start = item => Date.parse(item.run_attempt === 1 ? item.created_at : item.run_started_at);
  while (pending.length) {
    pending.sort((a, b) => start(a) - start(b));
    const item = pending.pop();
    const started = start(item);
    if (!Number.isFinite(started)) throw new Error("Missing PPU run time");
    const until = started + minutes * MINUTE;
    if (until <= at) return;
    const target = {...repo, run_id: item.id, attempt_number: item.run_attempt};
    // Reruns reuse a run ID. Skip only the attempt executing this guard.
    // A comment is checked before starting a retry, so nothing is excluded.
    const current = running && String(item.id) === String(run.id) && item.run_attempt === run.run_attempt;
    if (!current && started <= at) {
      // The lower run ID wins a same-second race before either starts work.
      // Every shard of the current attempt shares the same reservation.
      const reserve = item.run_attempt > 1 && ACTIVE.has(item.status) &&
        (!running || started < at || item.id < run.id);
      const work = await requesterWork(github, repo, target, item, requester, reserve);
      if (work === "pending") {
        return `Another PPU retry for @${requester} is pending (run ${item.id}, attempt ${item.run_attempt}). ` +
          "Try again once it starts or finishes.";
      }
      if (work === "started") {
        const remaining = Math.ceil((until - Date.now()) / MINUTE);
        const wait = remaining > 0 ? ` (${remaining} min remaining)` : "";
        return `PPU CI cooldown for @${requester}: ${minutes} minutes across PRs. ` +
          `Retry at or after ${new Date(until).toISOString()}${wait}.`;
      }
    }
    if (item.run_attempt > 1) {
      const {data} = await actions.getWorkflowRunAttempt({
        ...target, attempt_number: item.run_attempt - 1,
      });
      pending.push(data);
    }
  }
}

module.exports = {cooldownMinutes, findCooldown, recentRuns, triggeringLogin};
