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

function resolveImage({imageRef = "", imageTag = "", imageDigest = "", hasImagePolicy}) {
  // The release workflows retain their existing tag/digest validation and precedence.
  if (imageRef === "") return {repo: "", tag: imageTag, digest: imageDigest};
  if (imageTag || imageDigest) {
    throw new Error("image_ref cannot be combined with image_tag or image_digest");
  }
  // Without a trusted default or allowlist the release resolver would treat
  // the caller-supplied repository as its own default and implicitly allow it.
  if (!hasImagePolicy) {
    throw new Error("image_ref requires a configured default runtime or repository allowlist");
  }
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
  if (!/^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$/.test(version) || version.includes("..")) throw invalid;
  return {repo, tag: version, digest: ""};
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
