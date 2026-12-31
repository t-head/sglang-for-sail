// SPDX-License-Identifier: Apache-2.0
// Used by the trusted PR dispatcher and the default branch's recovery job.
const {spawnSync} = require("node:child_process");
const approval = require("./ppu_approval.cjs");

const lanes = {
  "run-ci-ppu": {title: "PPU CI", finish: "pr-test-ppu-finish"},
  "run-ci-ppu-e2e-perf": {title: "PPU Performance", finish: "pr-test-ppu-e2e-perf-finish"},
};

function isMetadataReview({eventName, payload}) {
  const {action, changes, label, pull_request: pr} = payload;
  if (eventName !== "pull_request_target" || pr?.state !== "open" || pr.draft) return false;
  if (action === "edited") return changes?.base == null;
  return (action === "labeled" || action === "unlabeled") && !!label?.name &&
    !Object.hasOwn(lanes, label.name);
}

// Capture an existing approval before polling. Checking only after the wait
// could transfer a timeout to a later push that restored the same SHA.
async function snapshotMetadataApproval({github, context}) {
  if (!isMetadataReview(context)) return null;
  const pr = context.payload.pull_request;
  const targetBranch = approval.resolveTargetBranch(pr);
  if (!targetBranch) return null;
  for (const label of Object.keys(lanes)) {
    if (!pr.labels?.some(item => item.name === label)) continue;
    if (label === "run-ci-ppu-e2e-perf" && !approval.supportsModelSanity(targetBranch)) continue;
    const live = await approval.resolve({github, context, label, ref: pr.head.sha});
    if (live.approved && live.targetBranch === targetBranch && live.sha === pr.head.sha && live.pushId) {
      return {label, sha: live.sha, targetBranch, pushId: live.pushId};
    }
  }
  return null;
}

async function acceptNoResponse({github, context, gate, snapshot}) {
  const sha = context.payload.pull_request.head.sha;
  let original;
  if (gate.result === "success" && gate.outputs?.approved === "true") {
    const label = context.payload.label?.name === "run-ci-ppu-e2e-perf" ? "run-ci-ppu-e2e-perf" : "run-ci-ppu";
    original = {label, sha: gate.outputs.sha, pushId: gate.outputs.push_id, targetBranch: gate.outputs.target_branch};
  } else if (gate.result === "skipped" && isMetadataReview(context)) {
    original = snapshot;
  }
  if (!original?.pushId || original.sha !== sha || !Object.hasOwn(lanes, original.label) ||
      (original.label === "run-ci-ppu-e2e-perf" && !approval.supportsModelSanity(original.targetBranch))) {
    throw new Error("Copilot did not respond. Request a review and rerun this check. Only a valid PPU approval permits a timeout.");
  }
  const live = await approval.resolve({github, context, label: original.label, ref: sha});
  if (!live.approved || live.sha !== sha || live.pushId !== original.pushId || live.targetBranch !== original.targetBranch) {
    throw new Error("The PPU approval changed while waiting for Copilot.");
  }
  return sha;
}

function reviewClear(pr) {
  // Reuse the dispatcher's paginated, race-checked review policy. Never wait here.
  const result = spawnSync("python3", ["-B", "scripts/ci/ppu/copilot_review.py", "--probe"], {
    env: {...process.env, PR: String(pr.number), PR_HEAD: pr.head.sha},
    stdio: "inherit",
  });
  if (result.status === 3) return false;
  if (result.status !== 0) throw new Error("Could not verify Copilot review state.");
  return true;
}

async function latestRuns(github, repo, pr) {
  const runs = await github.paginate(github.rest.actions.listWorkflowRuns, {
    ...repo, workflow_id: "pr-test-ppu.yml", event: "pull_request_target",
    head_sha: pr.head.sha, branch: pr.head.ref, per_page: 100,
  });
  return runs.filter(run => run.event === "pull_request_target" &&
    run.path === ".github/workflows/pr-test-ppu.yml" && run.head_sha === pr.head.sha &&
    run.head_branch === pr.head.ref && run.head_repository?.id === pr.head.repo.id
  ).sort((a, b) => b.id - a.id);
}

function latestFailure(runs, pr, label) {
  if (!Object.hasOwn(lanes, label) || !pr.labels.some(item => item.name === label)) return;
  const run = runs.find(item => item.display_title === `${lanes[label].title} for PR #${pr.number}`);
  if (run?.status === "completed" && run.conclusion === "failure" &&
      Date.parse(run.created_at) > Date.now() - 30 * 86400000) return run;
}

// The artifact is an index hint only. Never download or execute its contents.
// Require evidence from this attempt of the trusted dispatcher, including
// the approved push ID. A later test failure cannot reuse an old timeout.
async function timeout(github, repo, run, label) {
  const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRunAttempt, {
    ...repo, run_id: run.id, attempt_number: run.run_attempt, per_page: 100,
  });
  const failed = jobs.filter(job => job.conclusion === "failure");
  const finish = failed.find(job => job.name === lanes[label].finish);
  if (!finish || failed.length !== 2 || !failed.some(job => job.name === "copilot-review-gate")) return;
  for (const step of finish.steps || []) {
    const match = /^Copilot timeout \/ (.+) \/ ([1-9][0-9]*) \/ ([1-9][0-9]*)$/.exec(step.name);
    if (step.conclusion === "success" && match && Number(match[3]) === run.run_attempt) {
      return {targetBranch: match[1], pushId: match[2]};
    }
  }
}

async function pending({github, context, core}, probe = reviewClear) {
  const repo = context.repo;
  const artifacts = await github.paginate(github.rest.actions.listArtifactsForRepo, {
    ...repo, name: "ppu-review-timeout", per_page: 100,
  });
  const markers = artifacts.filter(a => !a.expired && a.workflow_run).map(a => a.workflow_run);
  if (!markers.length) return [];
  const pulls = await github.paginate(github.rest.pulls.list, {...repo, state: "open", per_page: 100});
  const ready = [];
  for (const pr of pulls) {
    if (pr.draft || !pr.head.repo || !pr.labels.some(item => Object.hasOwn(lanes, item.name))) continue;
    const ids = new Set(markers.filter(m => m.head_sha === pr.head.sha && m.head_branch === pr.head.ref &&
      m.head_repository_id === pr.head.repo.id).map(m => m.id));
    if (!ids.size) continue;
    try {
      const runs = await latestRuns(github, repo, pr);
      for (const label of Object.keys(lanes)) {
        const run = latestFailure(runs, pr, label);
        if (!run || !ids.has(run.id)) continue;
        const marker = await timeout(github, repo, run, label);
        if (!marker || !probe(pr)) continue;
        ready.push({number: pr.number, sha: pr.head.sha, label, id: run.id, attempt: run.run_attempt, ...marker});
      }
    } catch (error) {
      core.warning(`Skipping PR #${pr.number} until the next scan: ${error.message}`);
    }
  }
  return ready;
}

async function resume({github, context, candidate}) {
  const repo = context.repo;
  const {number, sha, label, id, attempt, targetBranch, pushId} = candidate;
  const {data: pr} = await github.rest.pulls.get({...repo, pull_number: number});
  if (pr.state !== "open" || pr.draft || !pr.head.repo || pr.head.sha !== sha) return;
  const live = await approval.resolve({
    github, label, ref: sha, context: {repo, eventName: "pull_request_target", payload: {pull_request: pr}},
  });
  if (!live.approved || live.sha !== sha || live.targetBranch !== targetBranch || live.pushId !== pushId) return;

  // Serialized with slash commands. Never cancel an ongoing run or retry an
  // ambiguous write. The full rerun checks approval and reviews again.
  const latest = latestFailure(await latestRuns(github, repo, pr), pr, label);
  if (!latest || latest.id !== id || latest.run_attempt !== attempt) return;
  // The workflow list may lag a manual rerun of this same run ID.
  const {data: current} = await github.rest.actions.getWorkflowRun({...repo, run_id: id});
  if (current.run_attempt !== attempt || current.status !== "completed" || current.conclusion !== "failure") return;
  await github.rest.actions.reRunWorkflow({...repo, run_id: id});
}

module.exports = {isMetadataReview, latestRuns, snapshotMetadataApproval, acceptNoResponse, pending, resume};
