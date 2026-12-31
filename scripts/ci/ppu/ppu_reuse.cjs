// SPDX-License-Identifier: Apache-2.0
// Read only the trusted dispatcher's jobs. Metadata runs never dispatch PPU
// work and cannot themselves provide evidence for a subsequent edit.
const {setTimeout: delay} = require("node:timers/promises");
const approval = require("./ppu_approval.cjs");
const {isMetadataReview, latestRuns} = require("./ppu_review_recovery.cjs");
const {targets, supportsModelSanity} = require("./ppu_targets.cjs");

async function latestDispatch(github, context, pr) {
  const runs = await latestRuns(github, context.repo, pr);
  // Fork runs can have an empty pull_requests array. The trusted run-name
  // includes the PR number and distinguishes Fast Sanity from performance.
  return runs.find(run => run.display_title === `PPU CI for PR #${pr.number}`);
}

async function verifyFinish({github, context, git, timeoutPushId}, run, pr, target) {
  const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRunAttempt, {
    ...context.repo, run_id: run.id, attempt_number: run.run_attempt, per_page: 50,
  });
  const finishes = jobs.filter(job => job.name === "pr-test-ppu-finish");
  const [finish] = finishes;
  if (finishes.length !== 1 || finish.run_id !== run.id || finish.run_attempt !== run.run_attempt ||
      finish.head_sha !== pr.head.sha || finish.status !== "completed" || finish.conclusion !== "success") {
    throw new Error("Missing a unique successful top-level pr-test-ppu-finish for this attempt.");
  }
  const step = (name, conclusion = "success") =>
    finish.steps?.find(item => item.name === name && item.conclusion === conclusion);
  if (step("SKIP PPU tests for documentation-only changes")) {
    if (timeoutPushId || !await approval.unrequestedDocumentation({github, context}, git)) {
      throw new Error("The documentation-only exemption no longer applies.");
    }
    return null;
  }
  const live = await approval.resolve({
    github, context, label: "run-ci-ppu", ref: pr.head.sha, includeReason: true,
  });
  if (!live.approved) throw new Error(approval.formatDenialMessage(live.reason, {sha: pr.head.sha}));
  // On a passing dispatch the recovery step is skipped, but its expanded
  // name records the exact gate outputs, even for runs predating reuse.
  // The two successful validation steps below provide the actual verdict.
  const review = step("Recheck blocking threads and Model Sanity coverage before reporting success");
  if (!live.pushId || live.targetBranch !== target || live.sha !== pr.head.sha ||
      (timeoutPushId && timeoutPushId !== live.pushId) ||
      !step(`Copilot timeout / ${target} / ${live.pushId} / ${run.run_attempt}`, "skipped") ||
      !step("Require lane results for the approved PR head") || !review) {
    throw new Error("The PPU finish did not verify the current approved push, target and attempt.");
  }
  if (!supportsModelSanity(target)) return null;
  // The source already checked the original plan. A later Copilot review
  // can add cases, so carry forward only models with verified job evidence.
  if (!Number.isFinite(Date.parse(review.started_at))) throw new Error("Missing PPU review timestamp.");
  const prefix = targets.get(target) + " / ppu-model-sanity / ";
  const executed = [];
  for (const job of jobs) {
    if (!job.name.startsWith(prefix) || job.conclusion !== "success") continue;
    const match = /^Model Sanity \(([a-z0-9][a-z0-9.-]*)(?:, \d+x\d+)?\)$/.exec(job.name.slice(prefix.length));
    if (match && job.steps?.some(s => s.name === "Upload checked public evidence" && s.conclusion === "success")) {
      executed.push(match[1]);
    }
  }
  return {verified_at: review.started_at, executed};
}

module.exports = async function reuse({github, context, core, review, timeoutPushId, wait = delay, git}) {
  const pr = context.payload.pull_request;
  const target = approval.resolveTargetBranch(pr);
  if (!isMetadataReview(context) || !target || !pr.head.repo?.id || review !== "success") {
    throw new Error("PPU result reuse requires a supported metadata event and a passing Copilot gate.");
  }
  // Select before inspecting conclusions. A failed or cancelled dispatch
  // must never expose an older success on the same SHA.
  const source = await latestDispatch(github, context, pr);
  if (!source || source.id === context.runId) {
    throw new Error("No PPU CI dispatch found for this PR head. Request run-ci-ppu approval.");
  }
  const read = async () => (await github.rest.actions.getWorkflowRun({...context.repo, run_id: source.id})).data;
  core.info(`Checking PPU CI for ${pr.head.sha} at ${source.html_url}`);
  let run = await read();
  // Edits often arrive just after approval. Follow that dispatch without
  // consuming another PPU allocation. Leave time for final API checks.
  for (let poll = 0; run.status !== "completed" && poll < 300; poll++) {
    await wait(60_000);
    run = await read();
  }
  if (run.id !== source.id || run.status !== "completed" || run.conclusion !== "success" ||
      !Number.isSafeInteger(run.run_attempt) || run.run_attempt < 1) {
    throw new Error(`PPU CI did not pass (${run.conclusion || run.status}): ${source.html_url}`);
  }
  const evidence = await verifyFinish({github, context, git, timeoutPushId}, run, pr, target);
  // The list can lag a rerun. Check both the latest dispatch and the
  // individual attempt after the paginated job and approval reads.
  const latest = await latestDispatch(github, context, pr);
  const current = await read();
  if (latest?.id !== run.id || latest.run_attempt !== run.run_attempt ||
      latest.status !== "completed" || latest.conclusion !== "success" ||
      current.id !== run.id || current.run_attempt !== run.run_attempt ||
      current.status !== "completed" || current.conclusion !== "success") {
    throw new Error("PPU CI changed during verification. Re-run the metadata check.");
  }
  core.notice(`Reused PPU CI for ${pr.head.sha}: ${source.html_url}/attempts/${run.run_attempt}`);
  return evidence;
};
