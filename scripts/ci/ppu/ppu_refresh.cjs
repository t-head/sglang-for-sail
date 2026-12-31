// SPDX-License-Identifier: Apache-2.0
const {resolveTargetBranch} = require("./ppu_approval.cjs");
const {latestRuns} = require("./ppu_review_recovery.cjs");

// A rerun keeps its original suite. Refresh only the newer, review-only suite
// whose required check would otherwise keep the previous attempt's verdict.
module.exports = async function refresh({github, context}) {
  const {repo, eventName, payload: {action, workflow_run: event}} = context;
  const match = /^PPU (CI|checks) for PR #([1-9][0-9]*)$/.exec(event?.display_title);
  if (eventName !== "workflow_run" || !["in_progress", "completed"].includes(action) ||
      repo.owner !== "t-head" || repo.repo !== "sglang-for-sail" || !match ||
      event.event !== "pull_request_target" || event.path !== ".github/workflows/pr-test-ppu.yml" ||
      !Number.isSafeInteger(event.run_attempt) || event.run_attempt < 1) return;
  const fromChecks = match[1] === "checks";
  if (fromChecks ? action !== "completed" : event.run_attempt === 1) return;

  const number = Number(match[2]);
  if (!Number.isSafeInteger(number)) return;
  const readPR = async () => (await github.rest.pulls.get({...repo, pull_number: number})).data;
  const pr = await readPR();
  const target = resolveTargetBranch(pr);
  const matchesPR = pull => pull.number === number && pull.state === "open" && pull.draft === false &&
    target && resolveTargetBranch(pull) === target && pull.head.repo?.id &&
    pull.head.repo.id === event.head_repository?.id && pull.head.ref === event.head_branch &&
    pull.head.sha === event.head_sha;
  if (!matchesPR(pr)) return;

  const runs = await latestRuns(github, repo, pr);
  const source = runs.find(run => run.display_title === `PPU CI for PR #${number}`);
  const checks = runs.find(run => run.display_title === `PPU checks for PR #${number}`);
  if (!source || !checks || checks.id <= source.id ||
      (fromChecks ? checks : source).id !== event.id) return;

  // The list can lag either rerun. Re-read both IDs before acting on an
  // event. An active check will reconcile the retry on its own completion.
  const read = async id => (await github.rest.actions.getWorkflowRun({...repo, run_id: id})).data;
  const current = await read(source.id);
  const metadata = await read(checks.id);
  const matches = (run, expected) => run?.id === expected.id && Number.isSafeInteger(run.run_attempt) &&
    run.display_title === expected.display_title && run.workflow_id === event.workflow_id &&
    run.path === event.path && run.event === event.event && run.head_sha === event.head_sha &&
    run.head_branch === event.head_branch && run.head_repository?.id === event.head_repository.id;
  const trigger = fromChecks ? metadata : current;
  if (!matches(current, source) || !matches(metadata, checks) || current.run_attempt <= 1 ||
      trigger.run_attempt !== event.run_attempt || trigger.status !== action ||
      metadata.status !== "completed" || (!fromChecks && metadata.run_attempt !== checks.run_attempt)) return;

  // A check can have started before a retry but already followed it while
  // waiting. Compare the exact attempt, including retries in the same second.
  const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRunAttempt, {
    ...repo, run_id: metadata.id, attempt_number: metadata.run_attempt, per_page: 100,
  });
  const finish = jobs.find(job => job.name === "pr-test-ppu-finish");
  const marker = finish?.steps?.find(step => step.name.startsWith("Verified PPU source / "));
  const verified = /^Verified PPU source \/ ([1-9]\d*) \/ ([1-9]\d*)$/.exec(marker?.name);
  // Early failures can precede recording the source. Only retry those once
  // for a newer dispatch attempt, never in response to their own refresh.
  if (verified ? Number(verified[1]) !== current.id || Number(verified[2]) >= current.run_attempt :
      !(Date.parse(metadata.run_started_at) < Date.parse(current.run_started_at))) return;
  if (!matchesPR(await readPR())) return;
  await github.rest.actions.reRunWorkflow({...repo, run_id: metadata.id});
};
