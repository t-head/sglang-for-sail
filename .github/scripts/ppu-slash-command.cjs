// SPDX-License-Identifier: Apache-2.0
const {setTimeout: delay} = require("node:timers/promises");
const approval = require("../../scripts/ci/ppu/ppu_approval.cjs");

const {firstLine, unedited} = require("../../scripts/ci/ppu/ppu_slash_approval.cjs");

function routeCommand(body) {
  const command = firstLine(body);
  if (command === "/rerun-failed-ci") return "both";
  if (["/rerun-failed-ci ppu", "/approve-ci", "/tag-and-rerun-ci ppu"].includes(command)) return "ppu";
  return "generic";
}

async function handlePpuCommand({github, context, completedRun}) {
  const repo = context.repo;
  const issue = {...repo, issue_number: context.issue.number};
  const reply = body => github.rest.issues.createComment({...issue, body});
  const getPr = async () => (await github.rest.pulls.get({...repo, pull_number: issue.issue_number})).data;
  const label = "run-ci-ppu";
  const {comment} = context.payload;
  if (!comment?.body || !comment.user?.login) return;
  const command = firstLine(comment.body);
  const initial = command === "/tag-and-rerun-ci ppu";
  const retry = command === "/rerun-failed-ci" || command === "/rerun-failed-ci ppu";
  if (context.payload.action !== "created" || (!initial && !retry && command !== "/approve-ci")) return;
  if (!await unedited(github, comment)) return;
  const pr = await getPr();
  const hasLabel = candidate => candidate.labels.some(item => item.name === label);
  if (command === "/rerun-failed-ci" && !hasLabel(pr)) return;

  let permission;
  try {
    ({data: {permission}} = await github.rest.repos.getCollaboratorPermissionLevel({
      ...repo, username: comment.user.login,
    }));
  } catch (error) {
    if (error.status !== 404) throw error;
  }
  if (!["write", "maintain", "admin"].includes(permission)) {
    return reply("PPU CI commands require repository write access.");
  }

  if (approval.resolveTargetBranch(pr) !== "release/v1.0.0" || pr.state !== "open" || pr.draft || !pr.head.repo) {
    return reply("PPU CI requires an open, ready-for-review PR targeting `release/v1.0.0`.");
  }
  if (completedRun && (completedRun.head_sha !== pr.head.sha || !hasLabel(pr))) return;
  if (!initial && !hasLabel(pr)) return reply("Start PPU CI with `/tag-and-rerun-ci ppu` first.");

  const {sha, ref} = pr.head;
  const branchRef = `refs/heads/${ref}`;
  const {data: [push]} = await github.request("GET /repos/{owner}/{repo}/activity", {
    owner: pr.head.repo.owner.login, repo: pr.head.repo.name,
    ref: branchRef, direction: "desc", per_page: 1,
  });
  if (push?.ref !== branchRef || push.after !== sha ||
      !(Date.parse(comment.created_at) > Date.parse(push.timestamp))) {
    return reply("The comment does not follow the latest push. Review the current head and post a new command.");
  }
  if (initial && !hasLabel(pr)) await github.rest.issues.addLabels({...issue, labels: [label]});

  // Allow a newly pushed run to appear in the Actions API.
  const deadline = Date.now() + 120_000;
  while (Date.now() < deadline) {
    const current = await getPr();
    if (current.head.sha !== sha || current.head.repo?.id !== pr.head.repo.id ||
        current.head.ref !== ref || current.base.ref !== pr.base.ref ||
        current.state !== "open" || current.draft || !hasLabel(current)) {
      return reply("The PR head or PPU opt-in changed. No run was restarted.");
    }
    const runs = await github.paginate(github.rest.actions.listWorkflowRuns, {
      ...repo, workflow_id: "pr-test-ppu.yml", event: "pull_request_target",
      head_sha: sha, branch: ref, created: `>=${push.timestamp}`, per_page: 100,
    });
    const run = runs.filter(item =>
      item.display_title === `PPU CI for PR #${pr.number}` &&
      item.head_repository?.id === pr.head.repo.id
    ).sort((a, b) => b.id - a.id)[0];
    if (completedRun && (run?.id !== completedRun.id || run.run_attempt !== completedRun.run_attempt)) return;
    if (!run) {
      await delay(5_000);
      continue;
    }

    const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRun, {
      ...repo, run_id: run.id, per_page: 100,
    });
    const gate = jobs.find(job => job.name === "pr-gate / approval");
    const delegated = jobs.find(job => job.name === "release-v100 / check-changes");
    const releaseGate = jobs.find(job => job.name === "release-v100 / pr-gate / approval");
    const gateBlocked = gate?.conclusion !== "success" ||
      gate.steps?.some(step => step.name === "PPU approval missing" && step.conclusion === "success") ||
      jobs.some(job => job.name === "release-v100" && job.conclusion === "skipped") ||
      (releaseGate && releaseGate.conclusion !== "success") || delegated?.conclusion === "skipped";

    if (completedRun && !gateBlocked) return;
    if (!gateBlocked && run.status !== "completed" && delegated?.conclusion === "success") {
      return reply(`PPU CI is already running. ${run.html_url}`);
    }
    if (!gateBlocked && run.conclusion === "success") {
      return reply(`PPU CI has already succeeded. ${run.html_url}`);
    }

    // Failed-job retries inherit successful gates. Recheck the live PR against
    // the original revision immediately before either restart.
    const live = await approval.resolve({
      github, label, ref: sha,
      context: {repo, eventName: "pull_request_target", payload: {pull_request: pr}},
    });
    if (!live.approved || live.sha !== sha || live.targetBranch !== "release/v1.0.0") {
      return reply("This commit still needs PPU CI approval. Post `/approve-ci`.");
    }
    if (!completedRun && run.status !== "completed") {
      // The completion listener shares the PR concurrency group. It reads this
      // request after the comment handler finishes, even if completion races it.
      return reply(`Waiting for the PPU gate on ${run.html_url}. I will recheck approval when this attempt finishes.\n\n` +
        `<!-- ppu-retry ${run.id} ${run.run_attempt} ${comment.id} -->`);
    }
    if (gateBlocked) {
      await github.rest.actions.reRunWorkflow({...repo, run_id: run.id});
    } else {
      await github.rest.actions.reRunWorkflowFailedJobs({...repo, run_id: run.id});
    }
    return reply(`Restarted PPU CI for \`${sha.slice(0, 12)}\`. ${run.html_url}`);
  }
  return reply("No matching PPU CI run was found. Check that the release workflow supports slash approvals, then post a new command.");
}

// Only a bot receipt for this exact attempt can resume a pending command.
// Reuse the live command and gate checks, including edit and permission checks.
async function resumePending({github, context}) {
  const run = context.payload.workflow_run;
  const match = /^PPU CI for PR #(\d+)$/.exec(run.display_title);
  if (!match || run.event !== "pull_request_target" || run.path !== ".github/workflows/pr-test-ppu.yml") return;
  const number = Number(match[1]);
  const comments = await github.paginate(github.rest.issues.listComments, {
    ...context.repo, issue_number: number, per_page: 100,
  });
  const prefix = `<!-- ppu-retry ${run.id} ${run.run_attempt} `;
  const byId = new Map(comments.map(comment => [String(comment.id), comment]));
  for (const receipt of comments.reverse()) {
    if (receipt.user?.login !== "github-actions[bot]") continue;
    const line = receipt.body?.split("\n").at(-1);
    if (!line?.startsWith(prefix) || !line.endsWith(" -->")) continue;
    const comment = byId.get(line.slice(prefix.length, -4));
    if (!comment || !await unedited(github, receipt)) continue;
    return handlePpuCommand({
      github, completedRun: run,
      context: {repo: context.repo, issue: {number}, payload: {action: "created", comment}},
    });
  }
}

module.exports = handlePpuCommand;
module.exports.resumePending = resumePending;
module.exports.routeCommand = routeCommand;
