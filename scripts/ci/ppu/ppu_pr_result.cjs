// SPDX-License-Identifier: Apache-2.0
const approval = require("./ppu_approval.cjs");
const {requireModelSanity} = require("./pr_model_sanity.cjs");

const JOBS_PER_PAGE = 50;

const {targets, supportsModelSanity} = require("./ppu_targets.cjs");

const lanes = new Map([
  ["fast_sanity", {label: "run-ci-ppu", workflow: "ppu-fast-sanity", finish: "pr-test-ppu-finish", model: "Fast Sanity"}],
  ["e2e-perf", {label: "run-ci-ppu-e2e-perf", workflow: "ppu-e2e-perf", finish: "pr-test-ppu-e2e-perf-finish", model: "E2E Performance"}],
]);

async function resolveRunAttempt(github, context, runAttempt) {
  const candidate = runAttempt ?? context.runAttempt;
  if (candidate !== undefined && candidate !== null && candidate !== "") {
    const parsed = Number(candidate);
    if (!Number.isInteger(parsed) || parsed < 1) {
      throw new Error(`Invalid workflow run attempt: ${candidate}`);
    }
    return parsed;
  }
  const {data} = await github.rest.actions.getWorkflowRun({
    ...context.repo, run_id: context.runId,
  });
  if (!Number.isInteger(data?.run_attempt) || data.run_attempt < 1) {
    throw new Error("Unable to determine workflow run attempt.");
  }
  return data.run_attempt;
}

async function listRunJobs(github, context, runAttempt) {
  const maxAttempt = await resolveRunAttempt(github, context, runAttempt);
  const jobs = [];
  for (let attempt_number = 1; attempt_number <= maxAttempt; attempt_number++) {
    const attemptJobs = await github.paginate(github.rest.actions.listJobsForWorkflowRunAttempt, {
      ...context.repo, run_id: context.runId, attempt_number, per_page: JOBS_PER_PAGE,
    });
    jobs.push(...attemptJobs);
  }
  return jobs;
}

function latestExecutions(jobs, target) {
  const latest = new Map();
  const firstAttempt = new Map();
  for (const job of [...jobs].sort((a, b) => a.run_attempt - b.run_attempt)) {
    if (job.name !== target && !job.name.startsWith(target + " / ")) continue;
    // GitHub copies a successful job into later attempts with a new ID but the
    // same execution interval. Its wheel and model evidence belong to the first one.
    let executedIn = null;
    if (job.started_at && job.completed_at) {
      const interval = JSON.stringify([job.name, job.started_at, job.completed_at]);
      executedIn = firstAttempt.get(interval) ?? job.run_attempt;
      firstAttempt.set(interval, executedIn);
    } else if (job.run_attempt === 1) {
      executedIn = 1;
    }
    latest.set(job.name, {...job, executedIn});
  }
  return latest;
}

async function verifyCurrentApproval({github, context, pr, gate, config}) {
  const current = await approval.resolve({
    github, context, label: config.label, ref: pr.head.sha, includeReason: true,
  });
  if (!current.approved || current.sha !== pr.head.sha || current.targetBranch !== gate.outputs.target_branch) {
    const detail = !current.approved && current.reason
      ? ` ${approval.formatDenialMessage(current.reason, {label: config.label, sha: pr.head.sha})}`
      : "";
    throw new Error(`PR approval or target branch changed while ${config.model} was running.${detail}`);
  }
  if (!gate.outputs.push_id || current.pushId !== gate.outputs.push_id) {
    throw new Error("PPU results belong to a previous push. Run CI for the latest approved push.");
  }
}

// v0.5.23 predates the reusable workflow's execution outputs.
async function requireLegacyExecution({github, context, pr, gate, config, target, runAttempt}) {
  // Fetch per attempt to avoid GitHub 502s on filter=all with many rerun attempts.
  const jobs = await listRunJobs(github, context, runAttempt);
  const latestByName = latestExecutions(jobs, target);
  const passed = job => job?.status === "completed" && job.conclusion === "success" && Number.isInteger(job.executedIn);
  const stepPassed = (job, name) => job.steps?.some(step => step.name === name && step.conclusion === "success");
  const sanity = target + " / " + config.workflow;
  const build = latestByName.get(target + " / ppu-build");
  const plan = latestByName.get(sanity + " / plan");
  const summary = latestByName.get(target + " / " + config.finish);
  // A skipped reusable workflow is recorded under its bare name, with no child jobs.
  if (!passed(build) || !stepPassed(build, "Upload PPU wheels") || !passed(plan) || !passed(summary) ||
      build.executedIn > plan.executedIn || summary.executedIn < plan.executedIn ||
      [target, sanity].some(name => latestByName.get(name)?.run_attempt >= plan.run_attempt)) {
    await verifyCurrentApproval({github, context, pr, gate, config});
    throw new Error(`The delegated workflow did not complete ${config.model} for this PR head.`);
  }
  // A new plan can change the matrix. Validate every model listed since that
  // plan, including jobs GitHub carried forward from an older execution.
  const models = [...latestByName.values()].filter(job =>
    job.name.startsWith(sanity + " / ") &&
    /^(Fast Sanity|E2E Performance|Model Sanity) \(/.test(job.name.slice(sanity.length + 3)) &&
    job.run_attempt >= plan.executedIn
  );
  const ranModel = job => job.name.startsWith(sanity + " / " + config.model + " (") &&
    passed(job) && job.executedIn >= plan.executedIn && job.executedIn <= summary.executedIn &&
    stepPassed(job, "Fetch exact candidate bundle") && stepPassed(job, "Upload checked public evidence");
  if (!models.length || !models.every(ranModel)) {
    throw new Error(`Expected successful PPU execution for every ${config.model} model on this PR head.`);
  }

  const name = `ppu-wheels-${context.runId}-${build.executedIn}-${pr.head.sha}`;
  const wheels = await github.paginate(github.rest.actions.listWorkflowRunArtifacts, {
    ...context.repo, run_id: context.runId, name, per_page: 100,
  });
  if (!wheels.some(artifact => artifact.name === name && artifact.expired === false && artifact.size_in_bytes > 0)) {
    throw new Error(`The ${config.model} wheel bundle is missing for the approved PR head and build attempt.`);
  }
}

// Only the protected reusable workflow can attest to execution. An earlier
// wheel is valid on a partial retry if it belongs to this run and approved plan.
async function requireReleaseExecution({github, context, pr, gate, config, needs, target, lane, runAttempt, plan}) {
  const outputs = needs[target].outputs;
  if (outputs?.["execution-result"] !== lane || outputs["execution-sha"] !== pr.head.sha) {
    await verifyCurrentApproval({github, context, pr, gate, config});
    throw new Error(`The delegated workflow did not complete ${config.model} for this PR head.`);
  }
  if (lane === "fast_sanity") requireModelSanity(plan, outputs);
  const id = outputs["wheel-artifact-id"];
  const built = outputs["wheel-build-attempt"];
  const attempt = await resolveRunAttempt(github, context, runAttempt);
  if (!/^[1-9][0-9]*$/.test(id) || !Number.isSafeInteger(Number(id)) ||
      !/^[1-9][0-9]*$/.test(built) || Number(built) < Number(plan.attempt) || Number(built) > attempt) {
    throw new Error("Missing PPU wheel evidence for the approved build.");
  }
  const {data: wheel} = await github.rest.actions.getArtifact({...context.repo, artifact_id: Number(id)});
  if (wheel.id !== Number(id) || wheel.workflow_run?.id !== context.runId ||
      wheel.expired !== false || !(wheel.size_in_bytes > 0)) {
    throw new Error("Missing PPU wheel artifact for the approved run.");
  }
}

module.exports = async function requirePpuLane({github, context, needs, runAttempt, lane = "fast_sanity"}) {
  const config = lanes.get(lane);
  if (!config) throw new Error(`Unsupported PPU lane: ${lane}`);
  const pr = context.payload.pull_request;
  const gate = needs["pr-gate"];
  const targetBranch = gate?.outputs?.target_branch;
  if (gate?.result !== "success" || gate.outputs?.approved !== "true" ||
      gate.outputs.sha !== pr.head.sha || !/^[0-9a-f]{40}$/.test(pr.head.sha)) {
    const reason = gate?.result === "cancelled"
      ? "gate_cancelled"
      : (gate?.result === "success" && gate.outputs?.approved !== "true"
        ? (gate.outputs?.reason || "")
        : "");
    throw new Error(approval.formatDenialMessage(reason, {
      label: config.label,
      sha: pr.head.sha,
    }));
  }
  // A partial rerun can carry forward the review gate even if pr-gate ran again.
  const review = needs["copilot-review-gate"]?.outputs;
  if (review?.timeout_sha && (review.timeout_sha !== pr.head.sha || review.timeout_push_id !== gate.outputs.push_id)) {
    throw new Error("The Copilot timeout does not belong to this approved push. Re-run all jobs.");
  }
  const target = targets.get(targetBranch);
  const selection = needs[lane === "e2e-perf" ? "plan-performance" : "plan-model-sanity"];
  const plan = selection?.outputs;
  if (supportsModelSanity(targetBranch) &&
      (selection?.result !== "success" || plan?.source !== pr.head.sha ||
       !plan.push_id || plan.push_id !== gate.outputs.push_id || !/^[1-9][0-9]*$/.test(plan.attempt))) {
    throw new Error("Missing PPU plan for this approved push.");
  }
  if (lane === "e2e-perf") {
    const hasCases = plan?.has_cases;
    if (selection?.result !== "success" || !["true", "false"].includes(hasCases)) {
      throw new Error("E2E Performance could not determine the approved PR's performance cases.");
    }
    if (hasCases === "false" && needs[target]?.result === "skipped") {
      await verifyCurrentApproval({github, context, pr, gate, config});
      return "no-cases";
    }
    if (hasCases === "false") throw new Error("Expected E2E Performance to skip an empty plan.");
    if (needs[target]?.result === "skipped") {
      throw new Error(`The PPU workflow on ${targetBranch} did not run E2E Performance for the selected cases.`);
    }
  }
  if (!target || needs[target]?.result !== "success") {
    throw new Error("The target branch's PPU workflow did not succeed.");
  }

  if (supportsModelSanity(targetBranch)) {
    await requireReleaseExecution({github, context, pr, gate, config, needs, target, lane, runAttempt, plan});
  } else {
    await requireLegacyExecution({github, context, pr, gate, config, target, runAttempt});
  }
  await verifyCurrentApproval({github, context, pr, gate, config});
};
