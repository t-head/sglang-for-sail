// SPDX-License-Identifier: Apache-2.0

module.exports = async function hasSlashApproval(github, repo, pr, label, timeline, lastLabel, pushedAt, canWrite) {
  if (label !== "run-ci-ppu" || pr.base.ref !== "release/v1.0.0") return false;
  const removed = timeline.findLast(item => item.event === "unlabeled" && item.label?.name === label);
  const earliest = Math.max(pushedAt, removed ? Date.parse(removed.created_at) : 0);
  if (!Number.isFinite(earliest)) return false;
  const comments = await github.paginate(github.rest.issues.listComments, {
    ...repo, issue_number: pr.number, since: new Date(earliest).toISOString(), per_page: 100,
  });
  for (const comment of comments.reverse()) {
    const firstLine = comment.body?.split("\n", 1)[0].trim();
    const createdAt = Date.parse(comment.created_at);
    if (comment.created_at !== comment.updated_at || !(createdAt > earliest)) continue;
    const initial = firstLine === "/tag-and-rerun-ci ppu";
    const approval = firstLine === "/approve-ci" && createdAt >= Date.parse(lastLabel.created_at);
    if ((initial || approval) && await canWrite(github, repo, comment.user?.login)) return true;
  }
  return false;
};
