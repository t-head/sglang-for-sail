// SPDX-License-Identifier: Apache-2.0
// This module runs on a GitHub-hosted runner from the trusted workflow revision.
const {hasSlashApproval, stillCurrent} = require("./ppu_slash_approval.cjs");

const DENIED = Object.freeze({approved: false, sha: ""});
const BOT_LOGIN_RE = /^[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?\[bot\]$/;
const NIGHTLY_PAIR = new Set(["run-ci-ppu-nightly", "run-ci-ppu-multinode"]);

function isSha(value) {
  return typeof value === "string" && /^[0-9a-f]{40}$/.test(value);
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

async function approvedPullRequest(github, context, label, ref) {
  const eventPR = context.payload.pull_request;
  if (!eventPR || (ref && ref !== eventPR.head.sha)) return DENIED;
  const {data: pr} = await github.rest.pulls.get({
    ...context.repo, pull_number: eventPR.number,
  });
  const labels = new Set(pr.labels.map(item => item.name));
  if (pr.state !== "open" || pr.draft || !isSha(pr.head.sha) ||
      pr.base.ref !== eventPR.base.ref || pr.head.sha !== eventPR.head.sha ||
      (Object.hasOwn(eventPR, "stack") && pr.stack?.base?.ref !== eventPR.stack?.base?.ref) ||
      !pr.head.repo || pr.head.repo.id !== eventPR.head.repo?.id ||
      !labels.has(label) ||
      (label === "run-ci-cpu-unit" && !labels.has("run-ci"))) return DENIED;

  const timeline = await github.paginate(github.rest.issues.listEventsForTimeline, {
    ...context.repo, issue_number: pr.number, per_page: 100,
  });
  const labelIdx = timeline.findLastIndex(item =>
    (item.event === "labeled" || item.event === "unlabeled") &&
    item.label?.name === label
  );
  const lastLabel = labelIdx >= 0 ? timeline[labelIdx] : undefined;
  if (lastLabel?.event !== "labeled") return DENIED;

  const triggerLabel = context.payload.action === "labeled" ? context.payload.label?.name : "";
  if (NIGHTLY_PAIR.has(label) && NIGHTLY_PAIR.has(triggerLabel) && triggerLabel !== label) {
    // When Nightly and multi-node labels arrive closely together, defer to the later
    // label event so only one run claims the combined/incremental multi-node request.
    if (Array.isArray(eventPR.labels) && !eventPR.labels.some(item => item?.name === label)) {
      return DENIED;
    }
    const triggerIdx = timeline.findLastIndex(item =>
      (item.event === "labeled" || item.event === "unlabeled") &&
      item.label?.name === triggerLabel
    );
    if (triggerIdx >= 0 && triggerIdx < labelIdx) return DENIED;
  }

  // Repository activity timestamps are server receipt times. Commit dates can
  // predate a push or stay unchanged when a branch is force-pushed back.
  const branchRef = "refs/heads/" + pr.head.ref;
  const {data: [change]} = await github.request("GET /repos/{owner}/{repo}/activity", {
    owner: pr.head.repo.owner.login, repo: pr.head.repo.name,
    ref: branchRef, direction: "desc", per_page: 1,
  });
  if (change?.ref !== branchRef || change.after !== pr.head.sha) return DENIED;
  const pushedAt = Date.parse(change.timestamp);
  if (!Number.isFinite(pushedAt)) return DENIED;
  const manual = Date.parse(lastLabel.created_at) > pushedAt &&
    await canWrite(github, context.repo, lastLabel.actor?.login);
  if (!manual && !await hasSlashApproval(github, context.repo, pr, label, timeline, lastLabel, pushedAt, canWrite)) {
    return DENIED;
  }
  if ((label === "run-ci-ppu" || label === "run-ci-ppu-multinode") &&
      !await stillCurrent(github, context.repo, pr, label, lastLabel, change)) {
    return DENIED;
  }
  const targetBranch = pr.stack != null ? (pr.stack.base?.ref || "") : pr.base.ref;
  return {approved: true, sha: pr.head.sha, targetBranch};
}

// Keep permission to run a job separate from permission to publish its kernels.
async function approvedCaller(github, context, branch) {
  const readOnly = {approved: true, sha: context.sha};
  if (process.env.GITHUB_REF_PROTECTED !== "true") return readOnly;
  // GitHub reruns keep the original event SHA even if the branch has moved.
  try {
    const target = await approvedTargetBranch(github, context.repo, branch, {forCache: true});
    return target.protectedTarget && target.sha === context.sha ? target : readOnly;
  } catch {
    // Execution was authorized before this optional cache publication check.
    console.warn("Could not verify the protected branch head. Skipping cache publication.");
    return readOnly;
  }
}

// Only callers selecting a branch head for cache publication need its
// protection status. A release history lookup only authorizes execution.
async function approvedTargetBranch(github, repo, branch, {forCache = false} = {}) {
  let target;
  try {
    ({data: target} = await github.rest.repos.getBranch({...repo, branch}));
  } catch (error) {
    if (error.status === 404) return DENIED;
    throw error;
  }
  const sha = target.commit?.sha || "";
  if (target.name !== branch || !isSha(sha)) return DENIED;
  if (target.protected === true) {
    return forCache
      ? {approved: true, sha, protectedTarget: true, protectedBranch: target.name}
      : {approved: true, sha};
  }
  return branch === "yuhe/v1.0.0" && await trustedBranchHead(github, repo, branch, sha)
    ? {approved: true, sha}
    : DENIED;
}

function isTrustedReleaseBranchName(branch) {
  return branch === "yuhe/v1.0.0" || branch === "sail/v1.0.1" || branch.startsWith("release/");
}

async function approvedCrossBranchTarget(github, repo, ref, workflowSha, sourceBranch) {
  // Recheck the original branch and its pinned head. Another branch with the
  // same SHA must neither grant nor suppress permission to publish snapshots.
  if (sourceBranch) {
    if (!isSha(ref) || !isTrustedReleaseBranchName(sourceBranch)) return DENIED;
    const target = await approvedTargetBranch(github, repo, sourceBranch, {forCache: true});
    return target.sha === ref ? target : DENIED;
  }
  if (isTrustedReleaseBranchName(ref)) {
    const target = await approvedTargetBranch(github, repo, ref, {forCache: true});
    return target.approved ? {...target, sourceBranch: ref} : DENIED;
  }
  if (!isSha(ref)) return DENIED;
  const yuhe = await approvedTargetBranch(github, repo, "yuhe/v1.0.0", {forCache: true});
  const matchesYuhe = yuhe.approved && yuhe.sha === ref;
  if (matchesYuhe && !yuhe.protectedTarget) return yuhe;
  const readOnly = {approved: true, sha: ref};
  if (!matchesYuhe && workflowSha === ref && await trustedBranchHead(github, repo, "yuhe/v1.0.0", ref, 30)) {
    return readOnly;
  }
  // A bare SHA can authorize execution without identifying a unique publisher.
  let protectedBranches;
  try {
    protectedBranches = await github.paginate(github.rest.repos.listBranches, {
      ...repo, protected: true, per_page: 100,
    });
  } catch (error) {
    if (matchesYuhe) return readOnly;
    throw error;
  }
  const matching = protectedBranches.filter(item =>
    isTrustedReleaseBranchName(item.name) && item.commit?.sha === ref &&
    (item.name !== "yuhe/v1.0.0" || matchesYuhe));
  if (!matching.length && !matchesYuhe) return DENIED;
  if (matching.length !== 1 || (matchesYuhe && matching[0].name !== yuhe.protectedBranch)) return readOnly;
  const branch = matching[0].name;
  return {approved: true, sha: ref, protectedTarget: true, protectedBranch: branch, sourceBranch: branch};
}

async function approvedReleaseHistoryTarget(github, repo, branch, sha) {
  if (!isSha(sha)) return DENIED;
  const target = await approvedTargetBranch(github, repo, branch);
  if (!target.approved) return DENIED;
  if (target.sha === sha) return target;
  try {
    const {data} = await github.rest.repos.compareCommitsWithBasehead({
      ...repo, basehead: `${target.sha}...${sha}`, per_page: 1,
    });
    return data.status === "behind" && data.merge_base_commit?.sha === sha
      ? {approved: true, sha}
      : DENIED;
  } catch (error) {
    if (error.status === 404) return DENIED;
    throw error;
  }
}

async function resolve({
  github, context, label, ref = "", workflowSha = "", allowedDispatchBots = "",
  allowReleaseTarget = false, sourceBranch = "",
  dispatchTarget = "", callerWorkflow = "",
}) {
  const {owner, repo} = context.repo;
  if (owner.toLowerCase() !== "t-head" || repo.toLowerCase() !== "sglang-for-sail" ||
      !["run-ci-ppu", "run-ci-ppu-nightly", "run-ci-ppu-multinode", "run-ci-ppu-e2e-perf", "run-ci-cpu-unit"].includes(label)) return DENIED;

  if (context.eventName === "pull_request_target") {
    return approvedPullRequest(github, context, label, ref);
  }
  if (label === "run-ci-cpu-unit") return DENIED;
  if (!context.ref.startsWith("refs/heads/") || !isSha(context.sha)) return DENIED;
  const branch = context.ref.slice("refs/heads/".length);
  // The default Nightly dispatcher forwards only the verified sail head SHA.
  // The release worker still checks that this protected branch has not moved.
  if (branch === "sail_ci_cd" && isSha(ref) && dispatchTarget === ref &&
      ["schedule", "workflow_dispatch"].includes(context.eventName) && [
        "t-head/sglang-for-sail/.github/workflows/nightly-dispatch-ppu.yml@refs/heads/sail_ci_cd",
        "t-head/sglang-for-sail/.github/workflows/nightly-test-ppu.yml@refs/heads/sail_ci_cd",
      ].includes(callerWorkflow)) {
    const requested = context.payload.inputs?.target_ref;
    if ((requested && requested !== ref && requested !== "sail/v1.0.1") ||
        (sourceBranch && sourceBranch !== "sail/v1.0.1")) return DENIED;
    sourceBranch = "sail/v1.0.1";
  }
  const ownRef = !sourceBranch && (!ref || ref === context.sha || ref === context.ref || ref === branch);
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
    if (branch === "release/v1.0.0" && label === "run-ci-ppu-e2e-perf" &&
        context.payload.inputs?.collection === "e2e_perf" && context.payload.inputs.target_ref) {
      if (ref !== context.payload.inputs.target_ref || actorAuth.isBot || rerunnerIsBot ||
          BOT_LOGIN_RE.test(context.actor.toLowerCase()) || BOT_LOGIN_RE.test(rerunner.toLowerCase())) return DENIED;
      const target = await approvedReleaseHistoryTarget(github, context.repo, branch, ref);
      if (!target.approved) {
        throw new Error("Manual E2E performance target_ref must be a full commit SHA from protected release/v1.0.0 history.");
      }
      return target;
    }
    if (ownRef) {
      if (!actorAuth.isBot && !rerunnerIsBot) {
        return approvedCaller(github, context, branch);
      }
      if (!isTrustedReleaseBranchName(branch)) return DENIED;
      const target = await approvedTargetBranch(github, context.repo, branch, {forCache: true});
      return target.approved && target.sha === context.sha ? target : DENIED;
    }
    if (allowReleaseTarget && ["run-ci-ppu", "run-ci-ppu-multinode"].includes(label) &&
        !actorAuth.isBot && !rerunnerIsBot) {
      // A manual UT or Light Perf run can select an approved release head from
      // a different workflow branch. Do not accept historical workflow SHAs here.
      return approvedCrossBranchTarget(github, context.repo, ref, undefined, sourceBranch);
    }
    if (!["main", "sail_ci_cd"].includes(branch)) return DENIED;
    const {data: repository} = await github.rest.repos.get(context.repo);
    if (repository.default_branch !== branch) return DENIED;
    return approvedCrossBranchTarget(github, context.repo, ref, workflowSha, sourceBranch);
  }
  const isProtectedCaller = process.env.GITHUB_REF_PROTECTED === "true";
  if (context.eventName === "push") {
    if (!ownRef) return DENIED;
    if (isProtectedCaller || (branch === "sail_ci_cd" && await trustedBranchHead(github, context.repo, branch, context.sha))) {
      return approvedCaller(github, context, branch);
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
  if (ownRef) return approvedCaller(github, context, branch);
  return approvedCrossBranchTarget(github, context.repo, ref, workflowSha, sourceBranch);
}

async function ppuApproved(args) {
  return (await resolve(args)).approved;
}

// The matrix may outlive the approval. Check only the original branch, never
// another branch that happens to point to the same commit.
async function canPublishCache({github, repo, branch, sha, protectedSha}) {
  if (!branch || !isSha(sha) || sha !== protectedSha) return false;
  try {
    const {data} = await github.rest.repos.getBranch({...repo, branch});
    return data.name === branch && data.protected === true && data.commit?.sha === sha;
  } catch {
    return false;
  }
}

ppuApproved.canPublishCache = canPublishCache;
ppuApproved.resolve = resolve;
module.exports = ppuApproved;
