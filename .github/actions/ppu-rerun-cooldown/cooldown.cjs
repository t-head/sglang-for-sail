// SPDX-License-Identifier: Apache-2.0
const {canWrite} = require("../../../scripts/ci/ppu/ppu_approval.cjs");
const {retryCommenter} = require("../../scripts/ppu-slash-command.cjs");

const MINUTES = [15, 30, 60];
const MINUTE = 60_000;

// Only steps from the trusted release workflows qualify. A failed approval,
// finish-only retry or cooldown rejection must never start another cooldown.
const WORK_STEPS = new Set([
  "Run Recipe and PPU infrastructure selftests",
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
    github.rest.actions.listJobsForWorkflowRunAttempt, {...target, per_page: 50},
  )) {
    for (const job of data) {
      if (!(Date.parse(job.started_at) >= started)) continue;
      for (const step of job.steps || []) {
        if (!WORK_STEPS.has(step.name)) continue;
        if (["success", "failure", "timed_out"].includes(step.conclusion)) return true;
        if (job.conclusion === "timed_out" && step.conclusion === "cancelled") return true;
      }
    }
  }
  return false;
}

async function findCooldown({github, repo, pr, run, at = Date.now(), running = false}) {
  if (!Number.isFinite(at)) throw new Error("Missing PPU retry time");
  const actions = github.rest.actions;
  const runs = new Map();
  // Reapplying a label creates a new run ID. Scope history to the actual
  // PR head, never the base SHA or the mutable pull_requests[].head.sha.
  for (const workflow_id of ["pr-test-ppu.yml", "nightly-test-ppu.yml"]) {
    const history = await github.paginate(actions.listWorkflowRuns, {
      ...repo, workflow_id, event: "pull_request_target", head_sha: pr.head.sha, per_page: 100,
    });
    for (const item of history) {
      if (item.head_sha !== pr.head.sha || item.head_repository?.id !== pr.head.repo.id) continue;
      // Fork runs can have an empty pull_requests array. Prefer the trusted
      // dispatcher title, with the API association for older workflows.
      const match = /^PPU (?:CI|Performance|Nightly) for PR #(\d+)$/.exec(item.display_title);
      if (match ? Number(match[1]) === pr.number : item.pull_requests?.some(p => p.number === pr.number)) {
        runs.set(item.id, item);
      }
    }
  }
  // The list endpoint may lag behind a manual retry or a cancellation.
  runs.set(run.id, run);
  let failures = 0;
  let lastFailure = 0;
  // Inspect the newest attempt of each run first. Fetch older attempts
  // only until we have the three most recent real failures.
  const pending = [...runs.values()];
  while (pending.length && failures < MINUTES.length) {
    pending.sort((a, b) => Date.parse(a.updated_at) - Date.parse(b.updated_at));
    const item = pending.pop();
    const end = Date.parse(item.updated_at);
    if (!Number.isFinite(end)) throw new Error("Missing PPU attempt update time");
    if (!failures && end + MINUTES.at(-1) * MINUTE <= at) break;
    const target = {...repo, run_id: item.id, attempt_number: item.run_attempt};
    const current = running && item.id === run.id && item.run_attempt === run.run_attempt;
    if (!current && end <= at && ["failure", "timed_out"].includes(item.conclusion) &&
        await ranWork(github, target, item)) {
      lastFailure ||= end;
      failures++;
    }
    if (item.run_attempt > 1 && failures < MINUTES.length) {
      const {data} = await actions.getWorkflowRunAttempt({
        ...target, attempt_number: item.run_attempt - 1,
      });
      pending.push(data);
    }
  }
  if (!failures) return;
  const minutes = MINUTES[failures - 1];
  const until = lastFailure + minutes * MINUTE;
  if (until <= at) return;
  const remaining = Math.ceil((until - Date.now()) / MINUTE);
  const wait = remaining > 0 ? ` (${remaining} min remaining)` : "";
  return `PPU CI cooldown for ${pr.head.sha.slice(0, 12)}: ${minutes} minutes after failure. ` +
    `Retry at or after ${new Date(until).toISOString()}${wait} or push a new commit.`;
}

async function checkAttempt({github, context, attempt}) {
  const pr = context.payload.pull_request;
  const {data: run} = await github.rest.actions.getWorkflowRun({...context.repo, run_id: context.runId});
  if (run.run_attempt !== attempt || run.head_sha !== pr.head.sha) {
    throw new Error("PPU run no longer matches this attempt or PR revision");
  }
  // The original actor and PR author can both differ from the current requester.
  const actor = run.triggering_actor?.login;
  const requester = actor === "github-actions[bot]"
    ? await retryCommenter(github, context.repo, pr.number, run)
    : actor;
  if (await canWrite(github, context.repo, requester)) return;
  // Decide at the time of the click, even when different shards queue for hours.
  return findCooldown({github, repo: context.repo, pr, run, running: true, at: Date.parse(run.run_started_at)});
}

module.exports = {findCooldown, checkAttempt};
