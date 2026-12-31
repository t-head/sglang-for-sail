// SPDX-License-Identifier: Apache-2.0
const {resolveTargetBranch} = require("./ppu_approval.cjs");
const {latestRuns} = require("./ppu_review_recovery.cjs");

// A rerun keeps its original suite. Refresh only the newer, review-only suite
// whose required check would otherwise keep the previous attempt's verdict.
module.exports = async function refresh({github, context}) {
  const {repo, eventName, payload: {action, workflow_run: source}} = context;
  const match = /^PPU CI for PR #([1-9][0-9]*)$/.exec(source?.display_title);
  if (eventName !== "workflow_run" || !["in_progress", "completed"].includes(action) ||
      repo.owner !== "t-head" || repo.repo !== "sglang-for-sail" || !match ||
      source.event !== "pull_request_target" || source.path !== ".github/workflows/pr-test-ppu.yml" ||
      !Number.isSafeInteger(source.run_attempt) || source.run_attempt <= 1) return;

  const number = Number(match[1]);
  if (!Number.isSafeInteger(number)) return;
  const readPR = async () => (await github.rest.pulls.get({...repo, pull_number: number})).data;
  const pr = await readPR();
  const target = resolveTargetBranch(pr);
  const matchesPR = pull => pull.number === number && pull.state === "open" && pull.draft === false &&
    target && resolveTargetBranch(pull) === target && pull.head.repo?.id &&
    pull.head.repo.id === source.head_repository?.id && pull.head.ref === source.head_branch &&
    pull.head.sha === source.head_sha;
  if (!matchesPR(pr)) return;

  const runs = await latestRuns(github, repo, pr);
  const title = `PPU checks for PR #${number}`;
  const checks = runs.find(run => run.display_title === title);
  if (runs.find(run => run.display_title === source.display_title)?.id !== source.id ||
      !checks || checks.id <= source.id || checks.status !== "completed") return;

  // The list can lag either rerun. Re-read both IDs under the same per-PR
  // lock as slash commands and recovery. Never restart an active check.
  const read = async id => (await github.rest.actions.getWorkflowRun({...repo, run_id: id})).data;
  const current = await read(source.id);
  const metadata = await read(checks.id);
  const unchanged = (run, expected) => run.id === expected.id && run.run_attempt === expected.run_attempt &&
    run.display_title === expected.display_title && run.workflow_id === source.workflow_id &&
    run.path === source.path && run.event === source.event && run.head_sha === source.head_sha &&
    run.head_branch === source.head_branch && run.head_repository?.id === source.head_repository.id;
  if (!unchanged(current, source) || current.status !== action ||
      !unchanged(metadata, checks) || metadata.status !== "completed") return;

  // in_progress makes the check follow the new attempt. completed covers a
  // missed start event, without restarting a check already following it.
  if (!(Date.parse(metadata.run_started_at) < Date.parse(current.run_started_at)) ||
      !matchesPR(await readPR())) return;
  await github.rest.actions.reRunWorkflow({...repo, run_id: metadata.id});
};
