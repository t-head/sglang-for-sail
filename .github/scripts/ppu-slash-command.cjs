// SPDX-License-Identifier: Apache-2.0
const {setTimeout: delay} = require("node:timers/promises");
const approval = require("../../scripts/ci/ppu/ppu_approval.cjs");
const {cooldownMinutes, findCooldown} = require("../actions/ppu-rerun-cooldown/history.cjs");

const {targets, supportsModelSanity} = require("../../scripts/ci/ppu/ppu_targets.cjs");
const {firstLine, unedited, routeCommand} = require("../../scripts/ci/ppu/ppu_slash_approval.cjs");

const TRANSIENT = new Set([500, 502, 503, 504]);

async function retryRead(read, wait) {
  // Both attempt history and job pages can return 502. Never retry the rerun request.
  for (let attempt = 0; ; attempt++) {
    try {
      return await read();
    } catch (error) {
      if (attempt >= 3 || !TRANSIENT.has(error.status)) throw error;
      await wait(1000 * 2 ** attempt);
    }
  }
}

// A failed release guard skips check-changes. Only an explicit policy marker
// allows retrying it after the caller has revalidated approval and cooldown.
function gatesAllowRetry(jobs, executor) {
  const gate = jobs.find(job => job.name === "pr-gate / approval");
  if (gate?.conclusion !== "success" ||
      gate.steps?.some(step => step.name === "PPU approval missing" && step.conclusion === "success") ||
      jobs.some(job => job.name === executor && job.conclusion === "skipped")) return false;
  const release = jobs.find(job => job.name === executor + " / pr-gate / approval");
  const skipped = jobs.some(job => job.name === executor + " / check-changes" && job.conclusion === "skipped");
  if (!release || release.conclusion === "success") return !skipped;
  if (executor !== "release-v100" || !skipped || release.conclusion !== "failure") return false;
  // A cleanup error, cancellation or incomplete step is not a cooldown-only failure.
  const failures = (release.steps || []).filter(step => !["success", "skipped"].includes(step.conclusion));
  return failures.length === 1 && failures[0].name === "Check PPU rerun cooldown" &&
    failures[0].conclusion === "failure" &&
    release.steps.some(step => step.name === "PPU cooldown denied" && step.conclusion === "success");
}

// The POST and receipt are already committed. Poll the exact attempt rather
// than its position in the run list. The receipt remains visible to guards
// even if all reads fail. Never retry the mutation or issue a second receipt.
async function waitForRetryVisibility(github, repo, run, wait) {
  const target = {...repo, run_id: run.id, attempt_number: run.run_attempt + 1};
  for (const ms of [0, 1000, 2000, 4000, 8000]) {
    if (ms) await wait(ms);
    try {
      const {data} = await github.rest.actions.getWorkflowRunAttempt(target);
      if (data.id === run.id && data.run_attempt === target.attempt_number) return;
    } catch (error) {
      if (error.status !== 404 && !TRANSIENT.has(error.status)) throw error;
    }
  }
  throw new Error(`PPU retry ${run.id}/${target.attempt_number} was accepted but could not be verified. Its receipt is retained.`);
}

async function handlePpuCommand({github, context, completedRun, wait = delay}) {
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

  // Authorship only permits a failed-job retry. It never grants approval,
  // label access, cancellation or a full restart, even on a fork.
  const canWrite = () => approval.canWrite(github, repo, comment.user.login);
  const writer = await canWrite();
  const branch = approval.resolveTargetBranch(pr);
  // Only the v1.0.0 executor has the companion partial-rerun checks.
  const authorLane = retry && branch === "release/v1.0.0";
  const ownRetry = authorLane && Number.isSafeInteger(comment.user.id) && comment.user.id === pr.user?.id;
  const denyCommand = () => reply(authorLane
    ? "Retrying PPU jobs requires repository write access or being the PR author."
    : "Approving or starting PPU CI requires repository write access.");
  if (!writer && !ownRetry) return denyCommand();

  const executor = targets.get(branch);
  if (!supportsModelSanity(branch) || pr.state !== "open" || pr.draft || !pr.head.repo) {
    return reply("PPU CI requires an open, ready-for-review PR targeting `release/v1.0.0` or `sail/v1.0.1`.");
  }
  if (completedRun && (completedRun.head_sha !== pr.head.sha || !hasLabel(pr))) return;
  if (!initial && !hasLabel(pr)) return reply("Ask a maintainer to start PPU CI with `/tag-and-rerun-ci ppu` first.");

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

  async function latestRun() {
    const runs = await github.paginate(github.rest.actions.listWorkflowRuns, {
      ...repo, workflow_id: "pr-test-ppu.yml", event: "pull_request_target",
      head_sha: sha, branch: ref, created: `>=${push.timestamp}`, per_page: 100,
    });
    return runs.filter(item =>
      item.display_title === `PPU CI for PR #${pr.number}` &&
      item.head_repository?.id === pr.head.repo.id
    ).sort((a, b) => b.id - a.id)[0];
  }

  async function readRetryState(run, read) {
    try {
      return await retryRead(read, wait);
    } catch (error) {
      const status = Number.isInteger(error.status) ? ` (HTTP ${error.status})` : "";
      await reply(`Could not load PPU jobs or retry history${status}. No jobs were restarted. ` +
        `Try \`/rerun-failed-ci ppu\` again later. ${run.html_url}`);
      throw error;
    }
  }

  const checkCooldown = run => !writer && readRetryState(run, () => findCooldown({
    github, repo, run, requester: comment.user.login,
  }));

  async function stillApproved() {
    const live = await approval.resolve({
      github, label, ref: sha,
      context: {repo, eventName: "pull_request_target", payload: {pull_request: pr}},
    });
    return live.approved && live.sha === sha && live.targetBranch === branch && live.pushId === String(push.id);
  }
  const needsApproval = () => reply("This commit still needs PPU CI approval. Ask a maintainer to post `/approve-ci`.");

  // Allow a newly pushed run to appear in the Actions API.
  const deadline = Date.now() + 120_000;
  while (Date.now() < deadline) {
    const current = await getPr();
    if (current.head.sha !== sha || current.head.repo?.id !== pr.head.repo.id ||
        current.head.ref !== ref || current.base.ref !== pr.base.ref ||
        (!writer && current.user?.id !== comment.user.id) ||
        approval.resolveTargetBranch(current) !== branch ||
        current.state !== "open" || current.draft || !hasLabel(current)) {
      return reply("The PR head or PPU opt-in changed. No run was restarted.");
    }
    const candidate = await latestRun();
    if (completedRun && candidate?.id !== completedRun.id) return;
    if (!candidate) {
      await delay(5_000);
      continue;
    }

    // The list can lag behind cancellation or a new attempt.
    const target = {...repo, run_id: candidate.id};
    let checkedAttempt;
    let jobs;
    if (retry) {
      const {data: run} = await github.rest.actions.getWorkflowRun(target);
      if (run.status !== "completed") {
        return reply(`PPU CI is still running. ${run.html_url}`);
      }
      if (run.conclusion === "success") {
        return reply(`PPU CI has already succeeded. A maintainer can use \`/approve-ci\` for a full run. ${run.html_url}`);
      }
      checkedAttempt = run.run_attempt;
      const cooldown = await checkCooldown(run);
      if (cooldown) return reply(`${cooldown} ${run.html_url}`);
      jobs = await readRetryState(run, () => github.paginate(
        github.rest.actions.listJobsForWorkflowRun, {...target, per_page: 30},
      ));
      if (!writer) {
        if (!await stillApproved()) return needsApproval();
        // Other lanes may have completed during job and approval pagination.
        // Finish all retryable history reads before validating the mutation.
        const refreshed = await checkCooldown(run);
        if (refreshed) return reply(`${refreshed} ${run.html_url}`);
        if ((await getPr()).user?.id !== comment.user.id) return denyCommand();
      }
    }

    // The command author and the maintainer who approved the push can differ.
    if (!await stillApproved()) return needsApproval();
    if (!await unedited(github, comment)) return;
    if (retry) {
      // Reapplying the label can start a different run for the same SHA.
      if ((await latestRun())?.id !== candidate.id) {
        return reply("The selected PPU run is no longer current. No jobs were restarted.");
      }
    }

    const {data: run} = await github.rest.actions.getWorkflowRun(target);
    if (completedRun && (run.run_attempt !== completedRun.run_attempt || run.status !== "completed")) return;
    // A pending gate on a new attempt must not prompt a full restart.
    if (retry && (run.run_attempt !== checkedAttempt || run.status !== "completed")) {
      return reply(`The PPU run changed while checking jobs. No jobs were restarted. ${run.html_url}`);
    }
    if (writer && !await canWrite()) return denyCommand();
    const receipt = `<!-- ppu-rerun ${run.id} ${run.run_attempt + 1} ${comment.id} -->`;
    if (retry) {
      if (!gatesAllowRetry(jobs, executor)) {
        return reply("The PPU gates did not pass. Ask a maintainer to post `/approve-ci` for a full run.");
      }
      await github.rest.actions.reRunWorkflowFailedJobs(target);
      const response = await reply(`Retrying failed PPU jobs. ${run.html_url}\n\n${receipt}`);
      if (!writer && cooldownMinutes(comment.user.login) > 0) {
        await waitForRetryVisibility(github, repo, run, wait);
      }
      return response;
    }

    if (run.status !== "completed") {
      // GitHub only accepts a full rerun after cancellation finishes. A 409
      // can mean the attempt finished while we were checking approval.
      try {
        await github.rest.actions.cancelWorkflowRun(target);
      } catch (error) {
        if (error.status !== 409) throw error;
      }
      for (let poll = 0; poll < 12; poll++) {
        const {data: latest} = await github.rest.actions.getWorkflowRun(target);
        if (latest.run_attempt !== run.run_attempt) return;
        if (latest.status === "completed") {
          // Revalidate the original comment, permissions, push and attempt.
          return handlePpuCommand({github, context, completedRun: latest});
        }
        await wait(5_000);
      }
      // The completion listener shares this PR's concurrency group, so even
      // a completion during polling cannot consume the request too early.
      return reply(`Waiting for ${run.html_url} to stop. I will recheck approval and restart all PPU jobs.\n\n` +
        `<!-- ppu-retry ${run.id} ${run.run_attempt} ${comment.id} -->`);
    }
    await github.rest.actions.reRunWorkflow(target);
    return reply(`Restarted all PPU jobs for \`${sha.slice(0, 12)}\`. ${run.html_url}\n\n${receipt}`);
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
