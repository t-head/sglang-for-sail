// SPDX-License-Identifier: Apache-2.0
const {canWrite} = require("../../../scripts/ci/ppu/ppu_approval.cjs");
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
  if (await canWrite(github, context.repo, requester)) return;
  // Decide at the time of the click, even when different shards queue for hours.
  return findCooldown({
    github, repo: context.repo, run, requester, running: true, at: Date.parse(run.run_started_at),
  });
}

module.exports = {checkAttempt};
