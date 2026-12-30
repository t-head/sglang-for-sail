// SPDX-License-Identifier: Apache-2.0

const v0523 = "release/v0.5.23";
const v100 = "release/v1.0.0";
const v101 = "sail/v1.0.1";
const supported = {v0523, v100, v101};
const schedules = new Map([
  ["0 16 * * *", ["v0523", "zhenwu_m890"]],
  ["1 16 * * *", ["v100", "zhenwu_m890"]],
  ["2 16 * * *", ["v101", "zhenwu_m890"]],
  ["5 16 * * *", ["v0523", "zhenwu_810e"]],
  ["6 16 * * *", ["v100", "zhenwu_810e"]],
  ["7 16 * * *", ["v101", "zhenwu_810e"]],
]);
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
  allowedRepos = "", defaultImage = "",
}) {
  // Legacy and scheduled runs keep the release job's configured repository.
  if (imageRef === "") return {repoParts: [], tag: imageTag, digest: imageDigest};
  if (imageTag || imageDigest) {
    throw new Error("image_ref cannot be combined with image_tag or image_digest");
  }
  const {repo, tag, digest} = parseImageRef(imageRef);
  checkRepository(repo, allowedRepos, defaultImage);

  // Actions masks each trimmed line of a secret. Send only the validated
  // public input's path components so a matching allowlist line cannot
  // suppress the job output. Never derive these parts from a secret.
  return {repoParts: repo.split("/"), tag, digest};
}

function validateHardwareFilter(hardwareFilter) {
  if (hardwareFilter === undefined || hardwareFilter === "") return "zhenwu_m890";
  if (typeof hardwareFilter !== "string" || !concreteHardwarePools.has(hardwareFilter)) {
    throw new Error("hardware_filter must be zhenwu_m890 or zhenwu_810e (blank defaults to zhenwu_m890)");
  }
  return hardwareFilter;
}

function schedule(cron) {
  const slot = schedules.get(cron);
  if (!slot) throw new Error("Unsupported Nightly schedule cron");
  return slot;
}

function resolveHardwarePool({event, scheduleCron, hardwareFilter}) {
  if (event === "schedule") return schedule(scheduleCron)[1];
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

async function selectRefs({event, activeRefs, target, getHead, scheduleCron}) {
  const selected = {v0523: "", v100: "", v101: ""};
  if (event === "schedule") {
    const refs = (activeRefs || Object.values(supported).join(",")).split(",").map(ref => ref.trim());
    if (refs.some(ref => !Object.values(supported).includes(ref)) || new Set(refs).size !== refs.length) {
      throw new Error("PPU_NIGHTLY_ACTIVE_REFS must select at most one branch per supported version");
    }
    const [key] = schedule(scheduleCron);
    if (refs.includes(supported[key])) selected[key] = supported[key];
    return selected;
  }

  if (event !== "workflow_dispatch") throw new Error("Unsupported Nightly dispatch event");
  const requested = target || v100;
  const sha = /^[0-9a-f]{40}$/.test(requested);
  for (const [key, branch] of Object.entries(supported)) {
    if (branch === requested || (sha && await headOrNull(getHead, branch) === requested)) {
      selected[key] = requested;
      return selected;
    }
  }
  throw new Error("target_ref must identify a supported Nightly branch or its current head SHA");
}

module.exports = {resolveHardwarePool, resolveImage, selectRefs, validateHardwareFilter};
