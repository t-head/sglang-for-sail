// SPDX-License-Identifier: Apache-2.0
// Read only the trusted dispatcher's jobs. Metadata runs never dispatch PPU
// work and cannot themselves provide evidence for a subsequent edit.
const {setTimeout: delay} = require("node:timers/promises");
const approval = require("./ppu_approval.cjs");
const {laneEvidence, listRunJobs} = require("./ppu_pr_result.cjs");
const {requireModelSanity} = require("./pr_model_sanity.cjs");
const {isMetadataReview, latestRuns} = require("./ppu_review_recovery.cjs");
const {targets, supportsModelSanity} = require("./ppu_targets.cjs");

async function latestDispatch(github, context, pr) {
  const runs = await latestRuns(github, context.repo, pr);
  // Fork runs can have an empty pull_requests array. The trusted run-name
  // includes the PR number and distinguishes Fast Sanity from performance.
  return runs.find(run => run.display_title === `PPU CI for PR #${pr.number}`);
}

function verifiedFinish(jobs, run, sha, target) {
  const finishes = jobs.filter(job => job.name === "pr-test-ppu-finish");
  const [finish, duplicate] = finishes.filter(job => job.run_attempt === run.run_attempt);
  if (!finish || duplicate || finish.run_id !== run.id || finish.head_sha !== sha ||
      finish.status !== "completed" || finish.conclusion !== "success" ||
      !finish.started_at || !finish.completed_at) {
    throw new Error("Missing a unique successful top-level pr-test-ppu-finish for this attempt.");
  }

  // GitHub copies jobs into a partial retry with new IDs but unchanged
  // execution times. Only a retry of unrelated jobs may carry this verdict.
  const original = finishes.find(job => job.run_id === run.id && job.head_sha === sha &&
    job.started_at === finish.started_at && job.completed_at === finish.completed_at);
  if (original === finish) return finish;
  const inputs = new Set(["pr-gate", "copilot-review-gate", "Select required Model Sanity cases", target, finish.name]);
  const executions = attempt => jobs.filter(job => job.run_attempt === attempt && job.conclusion !== "skipped" &&
    inputs.has(job.name.split(" / ", 1)[0]))
    .map(job => {
      if (!job.started_at || !job.completed_at) throw new Error("Missing PPU execution interval.");
      return JSON.stringify([job.name, job.status, job.conclusion, job.started_at, job.completed_at]);
    }).sort();
  const expected = JSON.stringify(executions(original.run_attempt));
  for (let attempt = original.run_attempt + 1; attempt <= run.run_attempt; attempt++) {
    if (JSON.stringify(executions(attempt)) !== expected) {
      throw new Error("A carried PPU finish cannot cover changed approval, build or test jobs.");
    }
  }
  return original;
}

// Actions doesn't expose job outputs on the jobs API. Read the frozen needs
// from the trusted top-level lane check only, never a candidate job or artifact.
// PPU_RUN_ATTEMPT distinguishes this input from the earlier docs-only check.
async function verifiedModels(github, context, finish, jobs, live) {
  const {data} = await github.request("GET /repos/{owner}/{repo}/actions/jobs/{job_id}/logs", {
    ...context.repo, job_id: finish.id,
  });
  const log = Buffer.from(data).toString();
  const inputs = [...log.matchAll(/^\S+Z   PPU_NEEDS: (\{\r?\n(?:  [^\r\n]*\r?\n)*\})\r?\n\S+Z   PPU_RUN_ATTEMPT: (\d+)\r?$/gm)];
  let needs, catalog;
  try {
    if (inputs.length !== 1 || Number(inputs[0][2]) !== finish.run_attempt) throw new Error();
    needs = JSON.parse(inputs[0][1]);
    catalog = JSON.parse(needs["plan-model-sanity"].outputs.advice_catalog);
    if (!Array.isArray(catalog) || !catalog.every(key => typeof key === "string" && /^[a-z0-9][a-z0-9.-]*$/.test(key))) {
      throw new Error();
    }
  } catch {
    throw new Error("Missing or invalid approved Model Sanity plan in the source finish.");
  }
  const gate = needs["pr-gate"]?.outputs;
  const target = targets.get(live.targetBranch);
  const evidence = laneEvidence(jobs, target);
  if (gate?.approved !== "true" || gate.push_id !== live.pushId || gate.sha !== live.sha ||
      gate.target_branch !== live.targetBranch || needs[target]?.result !== "success" ||
      !evidence.passed(evidence.build) || !evidence.stepPassed(evidence.build, "Upload PPU wheels")) {
    throw new Error("The Model Sanity plan does not match the approved push and build.");
  }
  requireModelSanity({context, needs, target, ...evidence});
  const rows = JSON.parse(needs["plan-model-sanity"].outputs.matrix);
  return {advice_catalog: catalog, executed: rows.map(row => row.model)};
}

async function verifyFinish({github, context, git, timeoutPushId, checkAdvice}, run, pr, target) {
  const jobs = await listRunJobs(github, {repo: context.repo, runId: run.id}, run.run_attempt);
  const finish = verifiedFinish(jobs, run, pr.head.sha, targets.get(target));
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
      !step(`Copilot timeout / ${target} / ${live.pushId} / ${finish.run_attempt}`, "skipped") ||
      !step("Require lane results for the approved PR head") || !review) {
    throw new Error("The PPU finish did not verify the current approved push, target and attempt.");
  }
  if (!supportsModelSanity(target) || !checkAdvice) return null;
  return verifiedModels(github, context, finish, jobs, live);
}

async function assertCurrent({github, context}, id, attempt) {
  // The list can lag a retry. Verify the most recent dispatch and its
  // individual attempt, including after the final blocking review check.
  const latest = await latestDispatch(github, context, context.payload.pull_request);
  const {data: current} = await github.rest.actions.getWorkflowRun({...context.repo, run_id: id});
  if (![latest, current].every(run => run?.id === id && run.run_attempt === attempt &&
      run.status === "completed" && run.conclusion === "success")) {
    throw new Error("PPU CI changed during verification. Re-run the metadata check.");
  }
}

module.exports = async function reuse({github, context, core, review, timeoutPushId, checkAdvice = true, wait = delay, git}) {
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
  core.setOutput("run_id", source.id);
  core.setOutput("attempt", run.run_attempt);
  if (run.id !== source.id || run.status !== "completed" || run.conclusion !== "success" ||
      !Number.isSafeInteger(run.run_attempt) || run.run_attempt < 1) {
    throw new Error(`PPU CI did not pass (${run.conclusion || run.status}): ${source.html_url}`);
  }
  const evidence = await verifyFinish({github, context, git, timeoutPushId, checkAdvice}, run, pr, target);
  await assertCurrent({github, context}, run.id, run.run_attempt);
  core.notice(`Reused PPU CI for ${pr.head.sha}: ${source.html_url}/attempts/${run.run_attempt}`);
  return evidence;
};

module.exports.assertCurrent = assertCurrent;
