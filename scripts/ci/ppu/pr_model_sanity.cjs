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
  if (!current.approved || current.sha !== sha || !approval.supportsModelSanity(current.targetBranch) ||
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
    typeof row.board === "string" && /^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(row.board);
}

function requireModelSanity({matrix, count}, outputs) {
  const rows = JSON.parse(matrix);
  if (!Array.isArray(rows) || count !== String(rows.length) ||
      !rows.every(validRow) ||
      new Set(rows.map(r => r.model)).size !== rows.length) {
    throw new Error("Invalid Model Sanity selection.");
  }
  if (outputs["executed-model-matrix"] !== matrix ||
      (rows.length ? outputs["model-sanity-result"] !== "success" : outputs["model-sanity-result"])) {
    throw new Error("Missing successful Model Sanity execution for the approved matrix.");
  }
}

module.exports = {requireModelSanity, notifyMultinode};
