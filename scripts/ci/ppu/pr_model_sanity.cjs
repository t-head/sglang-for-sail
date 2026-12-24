// SPDX-License-Identifier: Apache-2.0
// Called only from the release workflow's trusted checkout.
const {setTimeout: sleep} = require("node:timers/promises");
const approval = require("./ppu_approval.cjs");

async function approved({github, context}, label) {
  const ref = context.payload.pull_request.head.sha;
  const result = await approval.resolve({github, context, label, ref});
  return result.approved && result.sha === ref;
}

async function waitForMultinode(args, wait = sleep) {
  const label = "run-ci-ppu-multinode";
  args.core.notice(`Selected multi-node Model Sanity requires ${label} on this push. Waiting up to 20 minutes.`);
  for (let minute = 0; minute <= 20; ++minute) {
    if (!await approved(args, "run-ci-ppu")) throw new Error("PR head or PPU approval changed.");
    if (await approved(args, label)) return;
    if (minute < 20) await wait(60000);
  }
  throw new Error(`Missing ${label} approval. Approve this head and retry the PPU run.`);
}

function requiredJobs(sha, selection, execution) {
  const {source, matrix, filter = "", count} = selection.outputs || {};
  if (selection.result !== "success" || !/^[0-9a-f]{40}$/.test(sha) || source !== sha) {
    throw new Error("Model Sanity selection failed, was skipped or belongs to another head.");
  }
  const rows = JSON.parse(matrix);
  if (!Array.isArray(rows) || count !== String(rows.length) ||
      rows.some(r => !/^[a-z0-9][a-z0-9.-]*$/.test(r.model) || typeof r.model !== "string" ||
        !Number.isInteger(r.nnodes) || r.nnodes < 1 || !Number.isInteger(r.ppu_count) || r.ppu_count < 1) ||
      new Set(rows.map(r => r.model)).size !== rows.length ||
      rows.map(r => r.model).join(",") !== filter) {
    throw new Error("Invalid Model Sanity selection.");
  }
  if (!rows.length) {
    if (execution.result !== "skipped") throw new Error("Empty Model Sanity plans must skip dispatch.");
    return [];
  }
  if (execution.result !== "success" || execution.outputs?.["sanity-result"] !== "success") {
    throw new Error("All selected Model Sanity cases must pass.");
  }
  return rows;
}

// Failed-job retries can reuse successful jobs from an earlier attempt of this
// run. Only the latest execution of each job can satisfy the frozen plan.
async function requireModelSanity(args) {
  const {github, context, core, selection, execution} = args;
  const rows = requiredJobs(context.payload.pull_request.head.sha, selection, execution);
  if (!rows.length) {
    core.info("Verified empty Model Sanity plan. No jobs required.");
    return;
  }
  if (rows.some(r => r.nnodes > 1) && !await approved(args, "run-ci-ppu-multinode")) {
    throw new Error("Multi-node approval changed while Model Sanity was running.");
  }
  const attempts = Number(process.env.GITHUB_RUN_ATTEMPT);
  if (!Number.isSafeInteger(attempts) || attempts < 1) throw new Error("Missing run attempt.");
  const latest = new Map();
  let plan;
  for (let attempt = 1; attempt <= attempts; ++attempt) {
    const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRunAttempt, {
      ...context.repo, run_id: context.runId, attempt_number: attempt, per_page: 50,
    });
    for (const job of jobs) {
      const name = job.name.replace(/^release-v100 \/ /, "");
      if (name === "ppu-model-sanity / plan") plan = job;
      if (name.startsWith("ppu-model-sanity / Model Sanity (")) latest.set(name, job);
    }
  }
  // A full rerun may select a different matrix. GitHub carries successful
  // jobs forward on partial reruns with their original execution timestamps.
  const plannedAt = Date.parse(plan?.completed_at);
  if (plan?.conclusion !== "success" || !Number.isFinite(plannedAt)) {
    throw new Error("Missing successful Model Sanity dispatch plan.");
  }
  for (const row of rows) {
    const shape = row.nnodes === 1 ? "" : `, ${row.nnodes}x${row.ppu_count}`;
    const name = `ppu-model-sanity / Model Sanity (${row.model}${shape})`;
    const job = latest.get(name);
    if (job?.status !== "completed" || job.conclusion !== "success" ||
        !(Date.parse(job.started_at) >= plannedAt) ||
        !["Fetch exact candidate bundle", "Upload checked public evidence"].every(
          step => job.steps?.some(s => s.name === step && s.conclusion === "success"))) {
      throw new Error(`Missing successful candidate execution or evidence for ${name}.`);
    }
    core.info(`Verified ${name} in job ${job.id}.`);
  }
}

module.exports = {requireModelSanity, waitForMultinode};
