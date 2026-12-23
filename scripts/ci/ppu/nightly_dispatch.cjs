// SPDX-License-Identifier: Apache-2.0

const v0523 = "release/v0.5.23";
const v100 = "release/v1.0.0";
const supported = [v0523, v100];
const schedulePoolByCron = Object.freeze({
  "0 16 * * *": "zhenwu_m890",
  "5 16 * * *": "zhenwu_810e",
});
const concreteHardwarePools = new Set(["zhenwu_m890", "zhenwu_810e"]);

function validRepository(repo) {
  if (repo.length > 255) return false;
  const [registry, ...path] = repo.split("/");
  const match = /^([^:]+)(?::([0-9]{1,5}))?$/.exec(registry);
  if (!match || !path.length) return false;
  const [, host, port] = match;
  if (port && (Number(port) < 1 || Number(port) > 65535)) return false;
  // An unqualified namespace such as "team/runtime" resolves via Docker Hub.
  if (!port && host !== "localhost" && !host.includes(".")) return false;
  return host.split(".").every(label => /^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$/.test(label)) &&
    path.every(part => /^[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*$/.test(part));
}

function validTag(tag) {
  return /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$/.test(tag) && !tag.includes("..");
}

function parseImageRef(imageRef) {
  const invalid = new Error("image_ref must be registry/repository:tag or registry/repository@sha256:<64 lowercase hex digits>");
  if (typeof imageRef !== "string" || /\s/.test(imageRef)) throw invalid;
  const pinned = imageRef.includes("@");
  // A registry port precedes the final slash and cannot stand in for a tag.
  const separator = pinned ? imageRef.indexOf("@") : imageRef.lastIndexOf(":");
  const repo = imageRef.slice(0, separator);
  const version = imageRef.slice(separator + 1);
  if (separator <= imageRef.lastIndexOf("/") || !validRepository(repo)) throw invalid;
  if (pinned) {
    if (!/^sha256:[0-9a-f]{64}$/.test(version)) throw invalid;
    return {repo, tag: "", digest: version};
  }
  if (!validTag(version)) throw invalid;
  return {repo, tag: version, digest: ""};
}

function checkRepository(repo, allowedRepos, defaultImage) {
  // The runner can override Actions settings, even with empty values. Check
  // the independent Actions policy before supplying a per-run repository.
  const policy = allowedRepos.trim();
  if (policy) {
    const entries = policy.split(",").map(entry => entry.trim()).filter(Boolean);
    if (entries.some(entry => entry.endsWith("/") ? repo.startsWith(entry) : repo === entry)) return;
  } else {
    const runtime = defaultImage.trim();
    if (!runtime) {
      throw new Error("image_ref requires a configured default runtime or repository allowlist");
    }
    // Match the complete name before an optional tag and/or digest. A colon
    // in the registry port is part of the repository.
    const name = runtime.replace(/@sha256:[0-9a-f]{64}$/, "");
    if (name === repo || (name.startsWith(repo + ":") && validTag(name.slice(repo.length + 1)))) return;
  }
  throw new Error("image_ref repository is not in the Actions allowlist");
}

function resolveImage({
  imageRef = "", imageTag = "", imageDigest = "",
  configuredRepo = "", allowedRepos = "", defaultImage = "",
}) {
  // {0} selects the original repository setting for legacy and scheduled runs.
  if (imageRef === "") return {repoFormat: "{0}", tag: imageTag, digest: imageDigest};
  if (imageTag || imageDigest) {
    throw new Error("image_ref cannot be combined with image_tag or image_digest");
  }
  const {repo, tag, digest} = parseImageRef(imageRef);
  checkRepository(repo, allowedRepos, defaultImage);

  // Actions drops job outputs containing a complete secret. Only substitute
  // whole secret values, in the order passed to format() by both release jobs.
  // A CSV list cannot occur in a valid repository. In that case the public
  // input stays literal. validRepository excludes user-supplied format braces.
  let repoFormat = repo;
  for (const [index, secret] of [configuredRepo, allowedRepos, defaultImage].entries()) {
    if (secret.includes("/") && repo.includes(secret)) {
      repoFormat = repoFormat.replaceAll(secret, `{${index}}`);
    }
  }
  return {repoFormat, tag, digest};
}

function validateHardwareFilter(hardwareFilter) {
  if (hardwareFilter === undefined || hardwareFilter === "") return "zhenwu_m890";
  if (typeof hardwareFilter !== "string" || !concreteHardwarePools.has(hardwareFilter)) {
    throw new Error("hardware_filter must be zhenwu_m890 or zhenwu_810e (blank defaults to zhenwu_m890)");
  }
  return hardwareFilter;
}

function resolveHardwarePool({event, scheduleCron = "", hardwareFilter}) {
  if (event === "schedule") {
    if (!scheduleCron) return "zhenwu_m890";
    if (Object.hasOwn(schedulePoolByCron, scheduleCron)) {
      return schedulePoolByCron[scheduleCron];
    }
    throw new Error("Unsupported Nightly schedule cron");
  }
  if (event === "workflow_dispatch") {
    return validateHardwareFilter(hardwareFilter);
  }
  throw new Error("Unsupported Nightly dispatch event");
}

async function headOrNull(getHead, branch) {
  try {
    return await getHead(branch);
  } catch (error) {
    if (error?.status === 404) return null;
    throw error;
  }
}

async function selectRefs({event, activeRefs, target, getHead}) {
  if (event === "schedule") {
    const refs = (activeRefs || `${v0523},${v100}`).split(",").map(ref => ref.trim());
    if (refs.some(ref => !supported.includes(ref)) || new Set(refs).size !== refs.length) {
      throw new Error("PPU_NIGHTLY_ACTIVE_REFS must select at most one branch per supported version");
    }
    return {v0523: refs.includes(v0523) ? v0523 : "", v100: refs.find(ref => ref !== v0523) || ""};
  }

  if (event !== "workflow_dispatch") throw new Error("Unsupported Nightly dispatch event");
  const requested = target || v100;
  if (supported.includes(requested)) {
    return requested === v0523 ? {v0523: requested, v100: ""} : {v0523: "", v100: requested};
  }

  if (/^[0-9a-f]{40}$/.test(requested)) {
    if (await headOrNull(getHead, v0523) === requested) return {v0523: requested, v100: ""};
    if (await headOrNull(getHead, v100) === requested) {
      return {v0523: "", v100: requested};
    }
  }
  throw new Error("target_ref must identify a supported Nightly branch or its current head SHA");
}

module.exports = {resolveHardwarePool, resolveImage, schedulePoolByCron, selectRefs, validateHardwareFilter};
