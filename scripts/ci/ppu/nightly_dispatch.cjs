// SPDX-License-Identifier: Apache-2.0

const v0523 = "release/v0.5.23";
const transition = "yuhe/v1.0.0";
const v100 = "release/v1.0.0";
const supported = [v0523, transition, v100];
const concreteHardwarePools = ["zhenwu_m890", "zhenwu_810e"];
const supportedHardwareFilters = new Set(["", "all", ...concreteHardwarePools]);

function validateHardwareFilter(hardwareFilter) {
  if (hardwareFilter === undefined) return "";
  if (typeof hardwareFilter !== "string" || !supportedHardwareFilters.has(hardwareFilter)) {
    throw new Error("hardware_filter must be empty, all, zhenwu_m890, or zhenwu_810e");
  }
  return hardwareFilter === "all" ? "" : hardwareFilter;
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
    const refs = (activeRefs || `${v0523},${transition}`).split(",").map(ref => ref.trim());
    if (refs.some(ref => !supported.includes(ref)) || new Set(refs).size !== refs.length ||
        (refs.includes(transition) && refs.includes(v100))) {
      throw new Error("PPU_NIGHTLY_ACTIVE_REFS must select at most one branch per supported version");
    }
    return {v0523: refs.includes(v0523) ? v0523 : "", v100: refs.find(ref => ref !== v0523) || ""};
  }

  if (event !== "workflow_dispatch") throw new Error("Unsupported Nightly dispatch event");
  const requested = target || transition;
  if (supported.includes(requested)) {
    return requested === v0523 ? {v0523: requested, v100: ""} : {v0523: "", v100: requested};
  }

  if (/^[0-9a-f]{40}$/.test(requested)) {
    if (await headOrNull(getHead, v0523) === requested) return {v0523: requested, v100: ""};
    if (await headOrNull(getHead, transition) === requested ||
        await headOrNull(getHead, v100) === requested) {
      return {v0523: "", v100: requested};
    }
  }
  throw new Error("target_ref must identify a supported Nightly branch or its current head SHA");
}

async function planDispatchRuns({
  event,
  activeRefs,
  target,
  hardwareFilter,
  modelFilter = "",
  imageTag = "",
  scheduleImageTagV0523 = "",
  scheduleImageTagV100 = "",
  imageDigest = "",
  skipWheelBuild = false,
  getHead,
}) {
  const normalizedHardware = validateHardwareFilter(hardwareFilter);
  const normalizedModel = typeof modelFilter === "string" ? modelFilter.replace(/[\s,]+/g, "") : "";
  const isFanout = event === "schedule" || normalizedHardware === "";
  if (isFanout && normalizedModel !== "") {
    throw new Error("model_filter requires explicit hardware_filter (zhenwu_m890 or zhenwu_810e)");
  }
  const refs = await selectRefs({event, activeRefs, target, getHead});
  if (!isFanout) {
    return {mode: "direct", hardware: normalizedHardware, refs, runs: []};
  }
  const runs = [];
  for (const [version, branch] of [["v0523", refs.v0523], ["v100", refs.v100]]) {
    if (!branch) continue;
    for (const hardware of concreteHardwarePools) {
      const inputs = {target_ref: branch, hardware_filter: hardware};
      const effectiveImageTag = imageTag || (
        event === "schedule"
          ? (version === "v0523" ? scheduleImageTagV0523 : scheduleImageTagV100)
          : ""
      );
      if (effectiveImageTag) inputs.image_tag = effectiveImageTag;
      if (imageDigest) inputs.image_digest = imageDigest;
      if (skipWheelBuild === true || skipWheelBuild === "true") inputs.skip_wheel_build = "true";
      runs.push({version, target_ref: branch, hardware_filter: hardware, inputs});
    }
  }
  return {mode: "fanout", hardware: "", refs, runs};
}

module.exports = {planDispatchRuns, selectRefs, validateHardwareFilter};
