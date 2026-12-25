// SPDX-License-Identifier: Apache-2.0
// This module runs on a GitHub-hosted runner from the trusted workflow revision.
const {execFileSync} = require("node:child_process");
const {hasSlashApproval, stillCurrent} = require("./ppu_slash_approval.cjs");

const DENIED = Object.freeze({approved: false, sha: ""});
const BOT_LOGIN_RE = /^[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?\[bot\]$/;
const TARGET_BRANCHES = new Set(["release/v0.5.23", "release/v1.0.0"]);
const ALLOWED_LABELS = new Set(["run-ci-ppu", "run-ci-ppu-e2e-perf", "run-ci-ppu-nightly", "run-ci-ppu-multinode"]);
const DOCS_SKIP_REASONS = ["missing_label", "missing_label_has_run_ci", "draft_pr"];
const AWAITING_APPROVAL_REASONS = new Set([
  "missing_label", "missing_label_has_run_ci", "draft_pr", "stale_label", "label_actor_not_authorized",
]);
const NON_REQUIRED_FINISH_JOBS = new Set([
  "pr-test-ppu-awaiting-approval", "ignored-ppu-dispatch-finish", "pr-test-ppu-e2e-perf-finish",
]);

function deny(reason) {
  return Object.freeze({approved: false, sha: "", reason});
}

function formatDenialMessage(reason, {label = "run-ci-ppu", sha = ""} = {}) {
  const safeLabel = ALLOWED_LABELS.has(label) ? label : "run-ci-ppu";
  const model = safeLabel === "run-ci-ppu-e2e-perf" ? "E2E Performance" : "Fast Sanity";
  const shortSha = isSha(sha) ? ` (${sha.slice(0, 8)})` : "";
  switch (reason) {
    case "missing_label":
      return `PPU ${model} approval gate (expected, not a CI outage): this PR does not have the \`${safeLabel}\` label. Ask a maintainer with write access to review the PR and apply \`${safeLabel}\` to approve head${shortSha}.`;
    case "missing_label_has_run_ci":
      return `PPU ${model} approval gate (expected, not a CI outage): this PR has \`run-ci\` but is missing \`${safeLabel}\` (\`run-ci\` targets upstream NVIDIA workflows and does not trigger PPU CI). Ask a maintainer with write access to apply \`${safeLabel}\` to approve head${shortSha}.`;
    case "draft_pr":
      return `PPU ${model} approval gate (expected, not a CI outage): this PR is a draft. Mark it Ready for review and ask a maintainer with write access to apply (or re-apply) \`${safeLabel}\` for head${shortSha}.`;
    case "stale_label":
      return `PPU ${model} approval gate (expected, not a CI outage): the \`${safeLabel}\` label predates the latest push to this PR head${shortSha}. Ask a maintainer with write access to remove and re-apply \`${safeLabel}\` to approve the current head commit.`;
    case "label_actor_not_authorized":
      return `PPU ${model} approval gate: the \`${safeLabel}\` label was applied by a user without repository write permission. Ask a maintainer with write access to remove and re-apply \`${safeLabel}\` for head${shortSha}.`;
    case "head_moved":
      return `PPU ${model} approval gate: newer commits were pushed to this PR after this workflow run started (superseded). Check the latest run on the new head commit and ask a maintainer to re-apply \`${safeLabel}\` after pushing.`;
    case "pr_not_open":
      return `PPU ${model} approval gate: this PR is not open.`;
    case "unsupported_target_branch":
      return `PPU ${model} approval gate: this PR does not target a supported PPU release branch (release/v0.5.23 or release/v1.0.0).`;
    case "missing_label_event":
      return `PPU ${model} approval gate: no active \`${safeLabel}\` label event was found in the PR timeline. Ask a maintainer with write access to remove and re-apply \`${safeLabel}\` for head${shortSha}.`;
    case "head_activity_unavailable":
    case "head_activity_mismatch":
    case "activity_timestamp_invalid":
      return `PPU ${model} approval gate: could not verify push activity for PR head${shortSha}. Ask a maintainer with write access to remove and re-apply \`${safeLabel}\` once the head push is visible.`;
    case "pr_metadata_mismatch":
    case "invalid_pr_event":
      return `PPU ${model} approval gate: PR event metadata did not match live PR state for head${shortSha}. Re-run or ask a maintainer to re-apply \`${safeLabel}\`.`;
    case "gate_cancelled":
      return `PPU ${model} approval gate was cancelled (typically superseded by a newer push or label update on this PR). Check the latest workflow run.`;
    default:
      return `${model} requires fresh ${safeLabel} approval for the current PR head.`;
  }
}

function isSha(value) {
  return typeof value === "string" && /^[0-9a-f]{40}$/.test(value);
}

function resolveTargetBranch(pr) {
  const effectiveBase = pr?.stack != null ? pr.stack.base?.ref : pr?.base?.ref;
  return TARGET_BRANCHES.has(effectiveBase) ? effectiveBase : "";
}

function parseAllowedDispatchBots(raw) {
  const bots = new Set();
  if (typeof raw !== "string" || !raw.trim()) return bots;
  for (const entry of raw.split(",")) {
    const normalized = entry.trim().toLowerCase();
    if (BOT_LOGIN_RE.test(normalized)) {
      bots.add(normalized);
    }
  }
  return bots;
}

async function canDispatch(github, repo, username, allowedBots) {
  if (!username) return {allowed: false, isBot: false};
  if (allowedBots.has(String(username).toLowerCase())) {
    return {allowed: true, isBot: true};
  }
  if (await canWrite(github, repo, username)) {
    return {allowed: true, isBot: false};
  }
  return {allowed: false, isBot: false};
}

async function canWrite(github, repo, username) {
  if (!username) return false;
  try {
    const {data} = await github.rest.repos.getCollaboratorPermissionLevel({
      ...repo, username,
    });
    return ["write", "maintain", "admin"].includes(data.permission);
  } catch (error) {
    if (error.status === 404) return false;
    throw error;
  }
}

async function trustedBranchHead(github, repo, branch, sha, perPage = 1) {
  if (!isSha(sha)) return false;
  const branchRef = "refs/heads/" + branch;
  const {data: changes} = await github.request("GET /repos/{owner}/{repo}/activity", {
    ...repo, ref: branchRef, direction: "desc", per_page: perPage,
  });
  if (!Array.isArray(changes)) return false;
  const match = perPage === 1
    ? (changes[0]?.ref === branchRef && changes[0].after === sha ? changes[0] : null)
    : changes.find(item => item?.ref === branchRef && item.after === sha);
  if (!match) return false;
  return canWrite(github, repo, match.actor?.login);
}

async function currentPullRequest(github, context, ref = "") {
  const eventPR = context.payload.pull_request;
  if (!eventPR || (ref && ref !== eventPR.head.sha)) return deny("invalid_pr_event");
  const {data: pr} = await github.rest.pulls.get({
    ...context.repo, pull_number: eventPR.number,
  });
  if (pr.state !== "open") return deny("pr_not_open");
  if (!isSha(pr.head.sha)) return deny("pr_metadata_mismatch");
  if (pr.head.sha !== eventPR.head.sha) return deny("head_moved");
  const hasEventStack = Object.prototype.hasOwnProperty.call(eventPR, "stack");
  if (pr.base.ref !== eventPR.base.ref ||
      (hasEventStack && (pr.stack?.base?.ref ?? null) !== (eventPR.stack?.base?.ref ?? null)) ||
      !pr.head.repo || pr.head.repo.id !== eventPR.head.repo?.id) return deny("pr_metadata_mismatch");
  const targetBranch = resolveTargetBranch(pr);
  if (!targetBranch) return deny("unsupported_target_branch");
  return {pr, targetBranch};
}

function hasLabel(labels, name) {
  return Array.isArray(labels) && labels.some(item => item.name === name);
}

function runGit(...args) {
  return execFileSync("git", args, {encoding: "utf8", maxBuffer: 64 * 1024 * 1024});
}

// The release jobs already skip unapproved PRs. Only waive the missing
// approval when the entire diff is documentation and nobody requested PPU.
async function canSkipPpu({github, context, needs}, git = runGit) {
  const gate = needs["pr-gate"];
  if (gate.result !== "success" || gate.outputs.approved !== "false" ||
      (gate.outputs.finish_mode && gate.outputs.finish_mode !== "docs_skip") ||
      !DOCS_SKIP_REASONS.includes(gate.outputs.reason) ||
      needs["release-v0523"].result !== "skipped" || needs["release-v100"].result !== "skipped") {
    return false;
  }
  const headSha = context.payload?.pull_request?.head?.sha;
  if (context.payload?.action === "unlabeled" || !isSha(headSha)) return false;
  if (await classifyDocsSkip({github, context}, git) !== "docs_skip") return false;

  // Recheck same-head history after the fetch and live PR recheck, including on reruns.
  return !(await hasPriorFinishJob({github, context, headSha}));
}

async function hasUniqueOpenPrHead(github, repo, pr) {
  // The required check is SHA-scoped. List across all forks, refs and bases,
  // including PRs with no visible run or commit-to-PR association.
  const seen = new Set();
  for await (const {data} of github.paginate.iterator(github.rest.pulls.list, {
    ...repo, state: "open", per_page: 100,
  })) {
    if (!Array.isArray(data) || !data.length) return false;
    for (const item of data) {
      const number = item?.number;
      const sha = item?.head?.sha;
      if (!Number.isSafeInteger(number) || number < 1 || seen.has(number) ||
          item.state !== "open" || !isSha(sha)) return false;
      if (number === pr.number) {
        // Compare the direct base ref; stacked PRs can target a different release root.
        if (sha !== pr.head.sha || item.base?.ref !== pr.base.ref) return false;
      } else if (sha === pr.head.sha) {
        return false;
      }
      seen.add(number);
    }
  }
  return seen.has(pr.number);
}

async function classifyDocsSkip({github, context}, git) {
  try {
    // Re-read the PR even on a rerun of just the finish job.
    const {pr, targetBranch} = await currentPullRequest(github, context);
    if (!pr || !Array.isArray(pr.labels) || !Number.isSafeInteger(pr.number) || pr.number < 1 ||
        pr.number !== context.payload.pull_request.number ||
        typeof pr.base.ref !== "string" || !pr.base.ref.trim()) return "enforce_failure";
    if (hasLabel(pr.labels, "run-ci-ppu")) return "awaiting_approval";

    // Include changes inherited from parent PRs in a stack.
    let base = pr.base.sha;
    if (pr.stack != null) {
      const {data} = await github.rest.repos.getBranch({...context.repo, branch: targetBranch});
      base = data.commit?.sha;
    }
    if (!isSha(base)) return "enforce_failure";
    git("fetch", "--unshallow", "--no-tags", "--filter=blob:none", "origin", base, pr.head.sha);
    if (!isDocumentationOnly(git, base, pr.head.sha)) return "awaiting_approval";
    if (!(await hasUniqueOpenPrHead(github, context.repo, pr))) return "enforce_failure";

    // Do not waive a request made while fetching history or listing PRs.
    const live = await currentPullRequest(github, context);
    if (live.targetBranch !== targetBranch || live.pr?.number !== pr.number ||
        !Array.isArray(live.pr.labels)) return "enforce_failure";
    return hasLabel(live.pr.labels, "run-ci-ppu") ? "awaiting_approval" : "docs_skip";
  } catch {
    return "enforce_failure";
  }
}

async function hasPriorFinishJob({github, context, headSha, finishJobName = "pr-test-ppu-finish"}) {
  if (!isSha(headSha)) return true;
  try {
    const runs = await github.paginate(github.rest.actions.listWorkflowRunsForRepo, {
      ...context.repo, head_sha: headSha, per_page: 100,
    });
    const attempt = Number(process.env.GITHUB_RUN_ATTEMPT || context.runAttempt || 1);
    if (!Number.isSafeInteger(attempt) || attempt < 1) return true;
    const hasFinish = jobs => jobs.some(job => job.name === finishJobName);

    // Only earlier attempts count for this run. Check them even if the
    // current run isn't visible in the SHA-filtered listing yet.
    for (let attempt_number = 1; attempt_number < attempt; attempt_number++) {
      const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRunAttempt, {
        ...context.repo, run_id: context.runId, attempt_number, per_page: 100,
      });
      if (hasFinish(jobs)) return true;
    }

    for (const run of runs) {
      if (run.id === context.runId ||
          (run.path && run.path.split("@", 1)[0] !== ".github/workflows/pr-test-ppu.yml")) continue;
      const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRun, {
        ...context.repo, run_id: run.id, filter: "all", per_page: 100,
      });
      if (hasFinish(jobs)) return true;
      // A terminal job from an earlier attempt does not resolve this one.
      // An unsuccessful awaiting-approval job can still trigger revocation.
      if (run.status && run.status !== "completed" && !jobs.some(job =>
        NON_REQUIRED_FINISH_JOBS.has(job.name) && job.run_attempt === run.run_attempt &&
        job.status === "completed" &&
        (job.name !== "pr-test-ppu-awaiting-approval" || job.conclusion === "success")
      )) return true;
    }
    return false;
  } catch {
    // Treat unknown history as a prior finish, not as evidence of its absence.
    return true;
  }
}

function isAwaitingApprovalReason(reason) {
  return AWAITING_APPROVAL_REASONS.has(reason);
}

async function classifyUnapprovedFastSanity({github, context, reason}, git = runGit) {
  if (!isAwaitingApprovalReason(reason)) return "enforce_failure";
  if (context.payload?.action === "unlabeled") return "enforce_failure";
  const headSha = context.payload?.pull_request?.head?.sha || "";
  if (await hasPriorFinishJob({github, context, headSha})) return "enforce_failure";
  return DOCS_SKIP_REASONS.includes(reason)
    ? classifyDocsSkip({github, context}, git)
    : "awaiting_approval";
}

function isDocumentationOnly(git, base, head) {
  // Treat renames as deletion + addition so both paths must qualify.
  const mergeBase = git("merge-base", base, head).trim();
  const diff = (...flags) => git("diff", "--no-renames", "--ignore-submodules=none",
    "--no-ext-diff", "--no-textconv", ...flags, mergeBase, head, "--");
  const fields = diff("--raw", "-z").split("\0");
  if (fields.pop() !== "" || !fields.length || fields.length % 2) return false;

  // Each record is a header followed by a path. Mode 000000 means absent.
  const allowedMode = mode => mode === "000000" || mode === "100644";
  for (let i = 0; i < fields.length; i += 2) {
    const [before, after] = fields[i].slice(1).split(" ");
    if (!allowedMode(before) || !allowedMode(after)) return false;
    if (!/\.(md|mdx|rst)$/i.test(fields[i + 1])) return false;
  }

  // Only download blobs for candidate docs. Git marks binary files with a dash.
  const stats = diff("--numstat");
  return stats.length > 0 && !/^-\t/m.test(stats);
}

async function approvedPullRequest(github, context, label, ref) {
  const current = await currentPullRequest(github, context, ref);
  if (!current.pr) return current;
  const {pr, targetBranch} = current;
  if (pr.draft) return deny("draft_pr");
  if (!hasLabel(pr.labels, label)) {
    return label === "run-ci-ppu" && hasLabel(pr.labels, "run-ci")
      ? deny("missing_label_has_run_ci")
      : deny("missing_label");
  }

  // Approved fork PRs rely on maintainer code review and SHA-pinned labeling
  // until an isolated fork executor lands.
  const timeline = await github.paginate(github.rest.issues.listEventsForTimeline, {
    ...context.repo, issue_number: pr.number, per_page: 100,
  });
  const lastLabel = timeline.findLast(item =>
    (item.event === "labeled" || item.event === "unlabeled") &&
    item.label?.name === label
  );
  if (lastLabel?.event !== "labeled") return deny("missing_label_event");

  // Repository activity timestamps are server receipt times. Commit dates can
  // predate a push or stay unchanged when a branch is force-pushed back.
  const branchRef = "refs/heads/" + pr.head.ref;
  let changes;
  try {
    ({data: changes} = await github.request("GET /repos/{owner}/{repo}/activity", {
      owner: pr.head.repo.owner.login, repo: pr.head.repo.name,
      ref: branchRef, direction: "desc", per_page: 1,
    }));
  } catch (error) {
    if (error.status === 404) return deny("head_activity_unavailable");
    throw error;
  }
  const change = Array.isArray(changes) ? changes[0] : null;
  if (!change) return deny("head_activity_unavailable");
  if (change.ref !== branchRef || change.after !== pr.head.sha) return deny("head_activity_mismatch");
  const labelTime = Date.parse(lastLabel.created_at);
  const pushTime = Date.parse(change.timestamp);
  if (!Number.isFinite(labelTime) || !Number.isFinite(pushTime)) {
    return deny("activity_timestamp_invalid");
  }
  if ((labelTime > pushTime && await canWrite(github, context.repo, lastLabel.actor?.login)) ||
      await hasSlashApproval(github, context.repo, pr, label, timeline, lastLabel, pushTime, canWrite)) {
    if ((label === "run-ci-ppu" || label === "run-ci-ppu-e2e-perf") &&
        !await stillCurrent(github, context.repo, pr, label, lastLabel, change)) {
      return deny("pr_metadata_mismatch");
    }
    return {approved: true, sha: pr.head.sha, targetBranch};
  }
  return deny(labelTime > pushTime ? "label_actor_not_authorized" : "stale_label");
}

async function approvedTargetBranch(github, repo, branch) {
  let target;
  try {
    ({data: target} = await github.rest.repos.getBranch({...repo, branch}));
  } catch (error) {
    if (error.status === 404) return DENIED;
    throw error;
  }
  const sha = target.commit?.sha || "";
  if (target.name !== branch || !isSha(sha)) return DENIED;
  return target.protected === true ? {approved: true, sha} : DENIED;
}

function isTrustedReleaseBranchName(branch) {
  return branch.startsWith("release/");
}

async function approvedCrossBranchTarget(github, repo, ref) {
  // The default-branch dispatcher calls the release workflow with a release branch
  // or forwards a previously pinned 40-char SHA into a nested reusable workflow.
  if (isTrustedReleaseBranchName(ref)) {
    return approvedTargetBranch(github, repo, ref);
  }
  if (!isSha(ref)) return DENIED;
  const protectedBranches = await github.paginate(github.rest.repos.listBranches, {
    ...repo, protected: true, per_page: 100,
  });
  return protectedBranches.some(item => item.name.startsWith("release/") && item.commit?.sha === ref)
    ? {approved: true, sha: ref}
    : DENIED;
}

async function resolveInternal({github, context, label, ref = "", workflowSha = "", allowedDispatchBots = ""}) {
  const {owner, repo} = context.repo;
  if (owner.toLowerCase() !== "t-head" || repo.toLowerCase() !== "sglang-for-sail" ||
      !ALLOWED_LABELS.has(label)) return DENIED;
  if (label === "run-ci-ppu-e2e-perf" && context.eventName !== "pull_request_target") return DENIED;

  if (context.eventName === "pull_request_target") {
    return approvedPullRequest(github, context, label, ref);
  }
  if (!context.ref.startsWith("refs/heads/") || !isSha(context.sha)) return DENIED;
  const branch = context.ref.slice("refs/heads/".length);
  const ownRef = !ref || ref === context.sha || ref === context.ref || ref === branch;
  if (context.eventName === "workflow_dispatch") {
    const allowedBots = parseAllowedDispatchBots(
      allowedDispatchBots || process.env.PPU_CI_ALLOWED_DISPATCH_BOTS || "",
    );
    const actorAuth = await canDispatch(github, context.repo, context.actor, allowedBots);
    if (!actorAuth.allowed) return DENIED;
    const rerunner = process.env.GITHUB_TRIGGERING_ACTOR;
    if (!rerunner) return DENIED;
    let rerunnerIsBot = actorAuth.isBot;
    if (rerunner !== context.actor) {
      const rerunnerAuth = await canDispatch(github, context.repo, rerunner, allowedBots);
      if (!rerunnerAuth.allowed) return DENIED;
      rerunnerIsBot = rerunnerAuth.isBot;
    }
    if (ownRef) {
      if (!actorAuth.isBot && !rerunnerIsBot) {
        return {approved: true, sha: context.sha};
      }
      if (!isTrustedReleaseBranchName(branch)) return DENIED;
      const target = await approvedTargetBranch(github, context.repo, branch);
      return target.approved && target.sha === context.sha
        ? {approved: true, sha: context.sha}
        : DENIED;
    }
    if (!["main", "sail_ci_cd"].includes(branch)) return DENIED;
    const {data: repository} = await github.rest.repos.get(context.repo);
    if (repository.default_branch !== branch) return DENIED;
    return approvedCrossBranchTarget(github, context.repo, ref, workflowSha);
  }
  const isProtectedCaller = process.env.GITHUB_REF_PROTECTED === "true";
  if (context.eventName === "push") {
    if (!ownRef) return DENIED;
    if (isProtectedCaller || (branch === "sail_ci_cd" && await trustedBranchHead(github, context.repo, branch, context.sha))) {
      return {approved: true, sha: context.sha};
    }
    return DENIED;
  }
  if (context.eventName !== "schedule" || !["main", "sail_ci_cd"].includes(branch)) return DENIED;
  const {data: repository} = await github.rest.repos.get(context.repo);
  if (repository.default_branch !== branch) return DENIED;
  if (!isProtectedCaller &&
      !(branch === "sail_ci_cd" && await trustedBranchHead(github, context.repo, branch, context.sha))) {
    return DENIED;
  }
  if (ownRef) return {approved: true, sha: context.sha};
  return approvedCrossBranchTarget(github, context.repo, ref, workflowSha);
}

async function resolve({includeReason = false, ...args}) {
  const res = await resolveInternal(args);
  if (res.approved) return res;
  return includeReason ? {approved: false, sha: "", reason: res.reason || "denied"} : DENIED;
}

async function ppuApproved(args) {
  return (await resolve(args)).approved;
}

ppuApproved.resolveTargetBranch = resolveTargetBranch;
ppuApproved.resolve = resolve;
ppuApproved.canWrite = canWrite;
ppuApproved.canSkipPpu = canSkipPpu;
ppuApproved.hasPriorFinishJob = hasPriorFinishJob;
ppuApproved.classifyUnapprovedFastSanity = classifyUnapprovedFastSanity;
ppuApproved.isAwaitingApprovalReason = isAwaitingApprovalReason;
ppuApproved.formatDenialMessage = formatDenialMessage;
module.exports = ppuApproved;
