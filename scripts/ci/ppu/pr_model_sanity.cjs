// SPDX-License-Identifier: Apache-2.0
// Called only from the default branch's trusted checkout.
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

// Use the same attempt-aware job list as the existing Fast Sanity gate.
async function requireModelSanity({github, context, needs, target, latestByName, build, passed, stepPassed}) {
  const selection = needs["plan-model-sanity"];
  const {source, matrix, count} = selection?.outputs || {};
  if (selection?.result !== "success" || source !== context.payload.pull_request.head.sha) {
    throw new Error("Model Sanity selection failed, was skipped or belongs to another head.");
  }
  const rows = JSON.parse(matrix);
  if (!Array.isArray(rows) || count !== String(rows.length) ||
      rows.some(r => typeof r?.model !== "string" || !/^[a-z0-9][a-z0-9.-]*$/.test(r.model) ||
        !Number.isInteger(r.nnodes) || r.nnodes < 1 || !Number.isInteger(r.ppu_count) || r.ppu_count < 1 ||
        !["ZW-M890P", "OAM-810E"].includes(r.board)) ||
      new Set(rows.map(r => r.model)).size !== rows.length) {
    throw new Error("Invalid Model Sanity selection.");
  }
  const prefix = target + " / ppu-model-sanity";
  const result = needs[target].outputs?.["model-sanity-result"];
  const plan = latestByName.get(prefix + " / plan");
  const skipped = latestByName.get(prefix);
  if (!rows.length) {
    if (result || (plan && plan.run_attempt >= build.executedIn && !skipped)) {
      throw new Error("Empty Model Sanity plans must skip dispatch.");
    }
    return;
  }
  if (result !== "success" || !passed(plan) || plan.executedIn < build.executedIn ||
      skipped?.run_attempt >= plan.run_attempt ||
      !stepPassed(plan, "Require the exact approved PR matrix and wheel")) {
    throw new Error("Missing successful Model Sanity execution for this build.");
  }
  if (rows.some(r => r.nnodes > 1) && !await approved({github, context}, "run-ci-ppu-multinode")) {
    throw new Error("Multi-node approval changed while Model Sanity was running.");
  }
  const expected = new Set(rows.map(row => {
    const shape = row.nnodes === 1 ? "" : `, ${row.nnodes}x${row.ppu_count}`;
    return `${prefix} / Model Sanity (${row.model}${shape})`;
  }));
  for (const name of expected) {
    const job = latestByName.get(name);
    if (!passed(job) || job.executedIn < plan.executedIn ||
        !stepPassed(job, "Fetch exact candidate bundle") || !stepPassed(job, "Upload checked public evidence")) {
      throw new Error(`Missing passing Model Sanity evidence for ${name}.`);
    }
  }
}

module.exports = {requireModelSanity, waitForMultinode};
