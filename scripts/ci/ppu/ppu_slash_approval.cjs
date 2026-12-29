// SPDX-License-Identifier: Apache-2.0

const {supportsModelSanity} = require("./ppu_targets.cjs");

function firstLine(body) {
  return (body || "").replace(/\p{Cf}/gu, "").trim().split("\n", 1)[0].trim();
}

async function unedited(github, comment) {
  if (!comment.node_id) return false;
  // REST updated_at also changes for non-edit activity and has second precision.
  const {node} = await github.graphql(
    "query($id: ID!) { node(id: $id) { ... on IssueComment { lastEditedAt body } } }",
    {id: comment.node_id},
  );
  // The REST comment supplies the author and immutable node ID. Bot login
  // spellings differ across APIs (GitHub GraphQL omits the REST [bot] suffix).
  return node?.lastEditedAt === null && node.body === comment.body;
}

function routeCommand(body) {
  const command = firstLine(body);
  if (command === "/rerun-failed-ci") return "both";
  if (["/rerun-failed-ci ppu", "/approve-ci", "/tag-and-rerun-ci ppu"].includes(command)) return "ppu";
  return "generic";
}

// GITHUB_TOKEN retries identify only the bot. Bind the accepted retry to
// the unedited command on this PR before checking the commenter's access.
async function retryCommenter(github, repo, number, run) {
  if (run.run_attempt === 1) return;
  const comments = await github.paginate(github.rest.issues.listComments, {
    ...repo, issue_number: number, per_page: 100,
  });
  for (const receipt of comments.reverse()) {
    if (receipt.user?.login !== "github-actions[bot]") continue;
    const match = /^<!-- ppu-rerun (\d+) (\d+) (\d+) -->$/.exec(receipt.body?.split("\n").at(-1));
    if (!match || Number(match[1]) !== run.id || Number(match[2]) !== run.run_attempt) continue;
    const command = comments.find(item => String(item.id) === match[3]);
    if (!command || routeCommand(command.body) === "generic") continue;
    if (await unedited(github, receipt) && await unedited(github, command)) return command.user?.login;
  }
}

async function hasSlashApproval(github, repo, pr, label, timeline, lastLabel, pushedAt, canWrite) {
  if (label !== "run-ci-ppu" || !supportsModelSanity(pr.stack != null ? pr.stack.base?.ref : pr.base.ref)) return false;
  const removed = timeline.findLast(item => item.event === "unlabeled" && item.label?.name === label);
  const earliest = Math.max(pushedAt, removed ? Date.parse(removed.created_at) : 0);
  if (!Number.isFinite(earliest)) return false;
  const comments = await github.paginate(github.rest.issues.listComments, {
    ...repo, issue_number: pr.number, since: new Date(earliest).toISOString(), per_page: 100,
  });
  const permissions = new Map();
  for (const comment of comments.reverse()) {
    const command = firstLine(comment.body);
    const createdAt = Date.parse(comment.created_at);
    const username = comment.user?.login;
    if (!username || !(createdAt > earliest)) continue;
    const initial = command === "/tag-and-rerun-ci ppu";
    const approval = command === "/approve-ci" && createdAt >= Date.parse(lastLabel.created_at);
    if (!initial && !approval) continue;
    if (!permissions.has(username)) permissions.set(username, await canWrite(github, repo, username));
    if (permissions.get(username) && await unedited(github, comment)) return true;
  }
  return false;
}

// Comment pagination and permission lookups can span another push or relabel.
// Compare event identities too, since a force-push can restore the same SHA.
async function stillCurrent(github, repo, pr, approvals, change) {
  const [timeline, activity, current] = await Promise.all([
    github.paginate(github.rest.issues.listEventsForTimeline, {
      ...repo, issue_number: pr.number, per_page: 100,
    }),
    github.request("GET /repos/{owner}/{repo}/activity", {
      owner: pr.head.repo.owner.login, repo: pr.head.repo.name,
      ref: "refs/heads/" + pr.head.ref, direction: "desc", per_page: 1,
    }),
    github.rest.pulls.get({...repo, pull_number: pr.number}),
  ]);
  const push = activity.data[0];
  const live = current.data;
  return live.state === "open" && !live.draft && live.head.sha === pr.head.sha &&
    live.head.ref === pr.head.ref && live.head.repo?.id === pr.head.repo.id &&
    live.base.ref === pr.base.ref && live.stack?.base?.ref === pr.stack?.base?.ref &&
    approvals.every(lastLabel => {
      const label = lastLabel.label.name;
      const latest = timeline.findLast(item =>
        (item.event === "labeled" || item.event === "unlabeled") && item.label?.name === label);
      return live.labels.some(item => item.name === label) &&
        latest?.event === "labeled" && latest.id === lastLabel.id &&
        latest.created_at === lastLabel.created_at && latest.actor?.login === lastLabel.actor?.login;
    }) &&
    push?.after === change.after && push.ref === change.ref &&
    push.id === change.id && push.timestamp === change.timestamp;
}

module.exports = {firstLine, unedited, routeCommand, retryCommenter, hasSlashApproval, stillCurrent};
