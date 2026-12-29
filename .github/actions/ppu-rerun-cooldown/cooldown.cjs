// SPDX-License-Identifier: Apache-2.0
const approval = require("../../../scripts/ci/ppu/ppu_approval.cjs");
const {retryCommenter} = require("../../../scripts/ci/ppu/ppu_slash_approval.cjs");
const {findCooldown} = require("./history.cjs");

async function checkAttempt({github, context, attempt}) {
  const pr = context.payload.pull_request;
  const {data: run} = await github.rest.actions.getWorkflowRun({...context.repo, run_id: context.runId});
  if (run.run_attempt !== attempt || run.head_sha !== pr.head.sha) {
    throw new Error("PPU run no longer matches this attempt or PR revision");
  }
  // Prefer a verified command. For other Actions bot runs, use the PR
  // author just like the upstream PR gate.
  const actor = run.triggering_actor?.login || context.actor;
  const requester = actor === "github-actions[bot]"
    ? await retryCommenter(github, context.repo, pr.number, run) || pr.user?.login
    : actor;
  if (await approval.canWrite(github, context.repo, requester)) return;
  // Decide at the time of the click, even when different shards queue for hours.
  return findCooldown({
    github, repo: context.repo, run, requester, running: true, at: Date.parse(run.run_started_at),
  });
}

// A partial rerun can reuse an earlier green gate. Check the original lane's
// live approval after history pagination, including for exempt requesters.
async function guardAttempt({github, context, attempt, label, requireMultinode = false}) {
  const cooldown = await checkAttempt({github, context, attempt});
  if (cooldown) return cooldown;
  const ref = context.payload.pull_request.head.sha;
  const labels = requireMultinode ? [label, "run-ci-ppu-multinode"] : [label];
  for (const workload of labels) {
    const live = await approval.resolve({github, context, label: workload, ref});
    if (!live.approved || live.sha !== ref) {
      return "PPU approval is missing or the PR revision changed. Ask a maintainer to review the latest push.";
    }
  }
}

module.exports = {checkAttempt, guardAttempt};
