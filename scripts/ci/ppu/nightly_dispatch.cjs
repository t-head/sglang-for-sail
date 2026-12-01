// SPDX-License-Identifier: Apache-2.0

const v0523 = "release/v0.5.23";
const transition = "yuhe/v1.0.0";
const v100 = "release/v1.0.0";
const supported = [v0523, transition, v100];
const schedulePoolByCron = Object.freeze({
  "0 16 * * *": "zhenwu_m890",
  "5 16 * * *": "zhenwu_810e",
});
const concreteHardwarePools = new Set(["zhenwu_m890", "zhenwu_810e"]);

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

module.exports = {resolveHardwarePool, schedulePoolByCron, selectRefs, validateHardwareFilter};
