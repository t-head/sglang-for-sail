// SPDX-License-Identifier: Apache-2.0
const {setTimeout: delay} = require("node:timers/promises");

module.exports = async function handlePpuCommand({github, context}) {
  const repo = context.repo;
  const issue = {...repo, issue_number: context.issue.number};
  const reply = body => github.rest.issues.createComment({...issue, body});
  const getPr = async () => (await github.rest.pulls.get({...repo, pull_number: issue.issue_number})).data;
  const label = "run-ci-ppu";
  const {comment} = context.payload;
  if (!comment?.body || !comment.user?.login) return;
  const command = comment.body.split("\n", 1)[0].trim();
  const initial = command === "/tag-and-rerun-ci ppu";
  const retry = command === "/rerun-failed-ci";
  if (context.payload.action !== "created" || (!initial && !retry && command !== "/approve-ci")) return;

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

  const pr = await getPr();
  if (pr.base.ref !== "release/v1.0.0" || pr.state !== "open" || pr.draft || !pr.head.repo) {
    return reply("PPU CI requires an open, ready-for-review PR targeting `release/v1.0.0`.");
  }
  const hasLabel = candidate => candidate.labels.some(item => item.name === label);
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

  // A run created by synchronize can still be waiting for its gate. Wait for
  // that attempt to finish if the gate skipped, then rerun the same run.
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
    if (!run) {
      await delay(5_000);
      continue;
    }

    const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRun, {
      ...repo, run_id: run.id, per_page: 100,
    });
    const gate = jobs.find(job => job.name === "pr-gate / approval");
    if (!gate || gate.status !== "completed") {
      await delay(5_000);
      continue;
    }
    if (gate.conclusion !== "success") return reply(`The PPU approval gate failed on ${run.html_url}.`);
    const waiting = gate.steps?.some(step => step.name === "PPU approval missing" && step.conclusion === "success");
    if (waiting && retry) return reply("This commit still needs PPU CI approval. Post `/approve-ci`.");
    if (run.status !== "completed" && waiting) {
      await delay(5_000);
      continue;
    }
    if (!waiting && (!retry || run.status !== "completed" || run.conclusion === "success")) {
      return reply(`PPU CI has already passed its approval gate for \`${sha.slice(0, 12)}\`. ${run.html_url}`);
    }

    if (waiting) {
      await github.rest.actions.reRunWorkflow({...repo, run_id: run.id});
    } else {
      await github.rest.actions.reRunWorkflowFailedJobs({...repo, run_id: run.id});
    }
    return reply(`Restarted PPU CI for \`${sha.slice(0, 12)}\`. ${run.html_url}`);
  }
  return reply("No completed PPU CI run was ready to restart. Check that the release workflow supports slash approvals, then post a new command.");
};
