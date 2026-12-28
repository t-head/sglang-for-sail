// SPDX-License-Identifier: Apache-2.0
// Called only from the default branch's trusted checkout.
const approval = require("./ppu_approval.cjs");

const MARKER = "<!-- ppu-pr-model-sanity-multinode -->";

async function notifyMultinode({github, context, rows, reasons, pushId}) {
  const pr = context.payload.pull_request;
  const sha = pr.head.sha;
  const issue = {...context.repo, issue_number: pr.number};
  const comments = await github.paginate(github.rest.issues.listComments, {...issue, per_page: 100});
  const prior = comments.find(c => c.user?.login === "github-actions[bot]" &&
    c.user.type === "Bot" && c.body?.startsWith(MARKER));
  const multi = rows.filter(row => row.nnodes > 1);
  if (!multi.length && !prior) return;

  const run = `${context.serverUrl}/${issue.owner}/${issue.repo}/actions/runs/${context.runId}`;
  const lines = [MARKER, `### PPU CI · Multi-node Model Sanity · \`${sha.slice(0, 10)}\``, ""];
  if (multi.length) {
    lines.push("The current `run-ci-ppu` approval covers these required cases. No additional label is needed.",
      "", "| Case | Board | Nodes × PPUs per node | Total PPUs | Selection |", "|---|---|---:|---:|---|");
    for (const row of multi) {
      if (!validRow(row)) throw new Error("Invalid multi-node notification row.");
      const {source, rule} = reasons[row.model];
      // Recipe presets and environment names may contain PR-controlled text.
      const detail = [source, rule].filter(Boolean).join(" — ").replace(/[^a-zA-Z0-9 .,:_()+—-]/g, " ");
      lines.push(`| \`${row.model}\` | ${row.board} | ${row.nnodes} × ${row.ppu_count} | ${row.nnodes * row.ppu_count} | ${detail} |`);
    }
  } else {
    lines.push("The latest approved plan no longer includes multi-node cases.");
  }
  lines.push("", `[Selection reasons and CI run](${run})`);
  const body = lines.join("\n");
  if (prior?.body === body) return;
  const current = await approval.resolve({github, context, label: "run-ci-ppu", ref: sha});
  if (!current.approved || current.sha !== sha || current.targetBranch !== "release/v1.0.0" ||
      !pushId || current.pushId !== pushId) return;
  if (prior) {
    await github.rest.issues.updateComment({...context.repo, comment_id: prior.id, body});
  } else {
    await github.rest.issues.createComment({...issue, body});
  }
}

function validRow(row) {
  return typeof row?.model === "string" && /^[a-z0-9][a-z0-9.-]*$/.test(row.model) &&
    Number.isInteger(row.nnodes) && row.nnodes > 0 &&
    Number.isInteger(row.ppu_count) && row.ppu_count > 0 &&
    ["ZW-M890P", "OAM-810E"].includes(row.board);
}

// Use the same attempt-aware job list as the existing Fast Sanity gate.
function requireModelSanity({context, needs, target, latestByName, build, passed, stepPassed}) {
  const selection = needs["plan-model-sanity"];
  const {source, matrix, count, push_id: pushId, attempt} = selection?.outputs || {};
  if (selection?.result !== "success" || source !== context.payload.pull_request.head.sha) {
    throw new Error("Model Sanity selection failed, was skipped or belongs to another head.");
  }
  if (!pushId || pushId !== needs["pr-gate"].outputs.push_id) {
    throw new Error("Model Sanity selection belongs to a different push.");
  }
  // A newly approved plan cannot use a previous attempt's build, even for
  // an empty matrix. Retrying only failed cases on the same plan is valid.
  if (!/^[1-9][0-9]*$/.test(attempt) || build.executedIn < Number(attempt)) {
    throw new Error("Missing a build for the approved Model Sanity plan.");
  }
  const rows = JSON.parse(matrix);
  if (!Array.isArray(rows) || count !== String(rows.length) ||
      !rows.every(validRow) ||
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

module.exports = {requireModelSanity, notifyMultinode};
