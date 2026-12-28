// SPDX-License-Identifier: Apache-2.0

const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {resolve} = require("node:path");
const test = require("node:test");
const {resolveHardwarePool, resolveImage, schedulePoolByCron, selectRefs, validateHardwareFilter} = require("./nightly_dispatch.cjs");
const ppuApproved = require("./ppu_approval.cjs");

function extractPlannerScript(stepId = "refs") {
  const workflow = readFileSync(
    resolve(__dirname, "../../../.github/workflows/nightly-dispatch-ppu.yml"),
    "utf8",
  );
  const lines = workflow.split("\n");
  const stepRe = new RegExp(`^\\s*id:\\s*${stepId}\\s*$`);
  const step = lines.findIndex(line => stepRe.test(line));
  assert.notEqual(step, -1, `Missing ${stepId} step in nightly-dispatch-ppu.yml`);
  for (let i = step + 1; i < lines.length; i++) {
    const header = /^( *)script: \|\s*$/.exec(lines[i]);
    if (!header) continue;
    const body = [];
    let indent;
    for (const line of lines.slice(i + 1)) {
      if (!line.trim()) {
        body.push("");
        continue;
      }
      const spaces = line.match(/^ */)[0].length;
      if (spaces <= header[1].length) break;
      indent ??= spaces;
      body.push(line.slice(indent));
    }
    return body.join("\n").trimEnd();
  }
  assert.fail("Missing planner script block in nightly-dispatch-ppu.yml");
}

test("the trusted caller verifies the protected v1.0.1 head even for an explicit SHA", async () => {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const verify = new AsyncFunction("github", "context", "process", extractPlannerScript("verify"));
  const repo = {owner: "t-head", repo: "sglang-for-sail"};
  const branch = "sail/v1.0.1";
  const sha = "a".repeat(40);
  async function run(target, overrides = {}, error = null) {
    const getBranch = async args => {
      assert.deepEqual(args, {...repo, branch});
      if (error) throw error;
      return {data: {name: branch, protected: true, commit: {sha}, ...overrides}};
    };
    return verify({rest: {repos: {getBranch}}}, {repo}, {env: {TARGET: target}});
  }
  for (const target of [branch, sha]) {
    assert.equal(await run(target), sha);
    for (const overrides of [
      {protected: false}, {protected: undefined}, {protected: "true"},
      {name: "sail/other"}, {commit: null}, {commit: {sha: "invalid"}},
    ]) {
      await assert.rejects(run(target, overrides), /current protected/);
    }
    for (const status of [403, 404, 500]) {
      const error = Object.assign(new Error("Branch lookup failed"), {status});
      await assert.rejects(run(target, {}, error), error);
    }
  }
  await assert.rejects(run(sha, {commit: {sha: "b".repeat(40)}}), /current protected/);
  await assert.rejects(run("sail/other"), /current protected/);
});

test("scheduled dispatch defaults to all three versions", async () => {
  assert.deepEqual(await selectRefs({event: "schedule"}), {
    v0523: "release/v0.5.23", v100: "release/v1.0.0", v101: "sail/v1.0.1",
  });
  assert.deepEqual(await selectRefs({
    event: "schedule", activeRefs: "release/v0.5.23, release/v1.0.0",
  }), {v0523: "release/v0.5.23", v100: "release/v1.0.0", v101: ""});
  assert.deepEqual(await selectRefs({
    event: "schedule", activeRefs: "release/v1.0.0",
  }), {v0523: "", v100: "release/v1.0.0", v101: ""});
});

test("scheduled dispatch rejects duplicates, retired transition branch and unknown refs", async () => {
  for (const activeRefs of [
    "sail/other", "sail/v1.0.1,sail/v1.0.1",
    "release/v0.5.23,release/v0.5.23", "yuhe/v1.0.0", "release/v0.5.23,yuhe/v1.0.0", "main",
  ]) {
    await assert.rejects(() => selectRefs({event: "schedule", activeRefs}), /ACTIVE_REFS/);
  }
});

test("DevOps dispatch resolves one version independently of the cron configuration", async () => {
  const event = "workflow_dispatch";
  const sha = "a".repeat(40);
  const getHead = async ref => ref === "release/v0.5.23" ? sha : "b".repeat(40);
  assert.deepEqual(await selectRefs({event, target: ""}), {
    v0523: "", v100: "release/v1.0.0", v101: "",
  });
  assert.deepEqual(await selectRefs({event, target: "release/v0.5.23"}), {
    v0523: "release/v0.5.23", v100: "", v101: "",
  });
  assert.deepEqual(await selectRefs({event, target: "release/v1.0.0", activeRefs: "main"}), {
    v0523: "", v100: "release/v1.0.0", v101: "",
  });
  assert.deepEqual(await selectRefs({event, target: sha, getHead}), {v0523: sha, v100: "", v101: ""});
  await assert.rejects(() => selectRefs({event, target: "yuhe/v1.0.0", getHead}), /target_ref/);
  await assert.rejects(() => selectRefs({event, target: "main", getHead}), /target_ref/);
});

test("missing earlier branch (404/null) does not block later head SHA lookup, while API errors propagate", async () => {
  const event = "workflow_dispatch";
  const v1Sha = "c".repeat(40);
  const staleSha = "d".repeat(40);
  const notFound = () => Object.assign(new Error("Branch not found"), {status: 404});
  const getHead404 = async ref => {
    if (ref === "release/v1.0.0") return v1Sha;
    throw notFound();
  };
  assert.deepEqual(
    await selectRefs({event, target: v1Sha, getHead: getHead404}),
    {v0523: "", v100: v1Sha, v101: ""},
  );
  await assert.rejects(
    () => selectRefs({event, target: staleSha, getHead: getHead404}),
    /target_ref/,
  );

  const serverError = Object.assign(new Error("Internal Server Error"), {status: 500});
  await assert.rejects(
    () => selectRefs({event, target: v1Sha, getHead: async () => { throw serverError; }}),
    /Internal Server Error/,
  );
});

test("image_ref requires an explicit registry, valid version and independent runner policy", () => {
  const repo = "registry.example:5000/team/runtime";
  const digest = "sha256:" + "a".repeat(64);
  const parse = imageRef => resolveImage({imageRef, defaultImage: `${repo}:stable`});
  const repoParts = ["registry.example:5000", "team", "runtime"];
  assert.deepEqual(parse(`${repo}:v1`), {repoParts, tag: "v1", digest: ""});
  assert.deepEqual(parse(`${repo}@${digest}`), {repoParts, tag: "", digest});
  assert.throws(() => resolveImage({imageRef: `${repo}:v1`}), /configured default/);
  for (const overrides of [{imageTag: "v1"}, {imageDigest: digest}]) {
    assert.throws(
      () => resolveImage({imageRef: `${repo}:v1`, allowedRepos: repo, ...overrides}),
      /cannot be combined/,
    );
  }
  for (const ref of [
    "nightly", "team/runtime:tag", "registry.example:5000", "registry.example:bad/team:tag",
    "registry.example:0/team:tag", "registry.example:65536/team:tag", "registry.example/../team:tag",
    "registry.example/team:tag/other:tag", "registry.example//runtime:tag", "ghcr.io/team/Runtime:tag",
    `https://${repo}:tag`, repo, `${repo}:`, `${repo}:tag@${digest}`, `${repo}@sha256:bad`,
    `${repo}@sha256:${"A".repeat(64)}`, `${repo}:${"a".repeat(129)}`, `${repo}:bad..tag`,
    `${repo}:tag\nkey=value`, `${repo}:tag extra`, `${repo}:tag\n`, "ghcr.io/team/{0}:v1",
  ]) {
    assert.throws(() => parse(ref), /image_ref must be/, ref);
  }
});

test("only a trusted default or matching Actions allowlist can authorize image_ref", () => {
  const repo = "registry.example:5000/team/runtime";
  const other = "registry.example:5000/team/other";
  const imageRef = `${repo}:v1`;
  const digest = "sha256:" + "a".repeat(64);
  const resolve = policy => resolveImage({imageRef, ...policy});
  for (const defaultImage of [repo, `${repo}:stable`, `${repo}@${digest}`, `${repo}:stable@${digest}`]) {
    assert.equal(resolve({defaultImage, allowedRepos: "  "}).tag, "v1");
  }
  for (const allowedRepos of [repo, ` , ${other} , ${repo} , `, "registry.example:5000/team/"]) {
    assert.equal(resolve({allowedRepos, defaultImage: `${other}:v1`}).tag, "v1");
  }
  for (const policy of [
    {allowedRepos: " \t ", defaultImage: "  "},
    {defaultImage: `${other}:v1`},
    {defaultImage: `${repo}@sha256:bad`},
    {allowedRepos: other, defaultImage: `${repo}:v1`},
    {allowedRepos: " , , ", defaultImage: `${repo}:stable`},
    {allowedRepos: "registry.example:5000/tea/"},
    {allowedRepos: "registry.example:5000/team"},
    {allowedRepos: `${other},\nregistry.example:5000/another/\r\n`},
  ]) {
    assert.throws(() => resolve(policy), /allowlist/);
  }
  for (const candidate of [`${repo}-extra`, `${repo}/child`]) {
    assert.throws(() => resolveImage({imageRef: `${candidate}:v1`, allowedRepos: repo}), /allowlist/);
  }
});

test("repository parts come only from the validated public reference across policy formats", () => {
  const repo = "ghcr.io/team/nested/runtime";
  const imageRef = `${repo}:v1`;
  for (const policy of [
    {allowedRepos: repo},
    {allowedRepos: " ghcr.io/team/\n"},
    {allowedRepos: `registry.example/team/base,\r\n  ${repo}\n`},
    {allowedRepos: `registry.example/team/base,${repo}`},
    {defaultImage: `\t${repo} \r\n`},
  ]) {
    const image = resolveImage({imageRef, ...policy});
    assert.deepEqual(image.repoParts, ["ghcr.io", "team", "nested", "runtime"]);
    assert.equal(image.repoParts.join("/"), repo);
    assert.ok(!JSON.stringify(image).includes("/"));
  }
});

test("planner splits full images for all three branches and their current head SHAs", async () => {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const plan = new AsyncFunction("github", "context", "core", "require", "process", extractPlannerScript());
  const heads = {"release/v0.5.23": "a".repeat(40), "release/v1.0.0": "b".repeat(40), "sail/v1.0.1": "c".repeat(40)};
  const github = {rest: {repos: {
    getBranch: async ({branch}) => ({data: {commit: {sha: heads[branch]}}}),
  }}};
  const context = {eventName: "workflow_dispatch"};
  const run = async env => {
    const outputs = {};
    const core = {setOutput: (key, value) => { outputs[key] = value; }};
    await plan(github, context, core, id => require(resolve(__dirname, "../../..", id)), {env});
    return {...outputs, image: JSON.parse(outputs.image)};
  };
  const repo = "ghcr.io/t-head/sglang-sail-nightly";
  const repoParts = ["ghcr.io", "t-head", "sglang-sail-nightly"];
  const tag = "feat-ppu-cudafree-docker-workflow-20261218-hggcrt3-sdk2.2.1-a02120d";
  const digest = "sha256:" + "c".repeat(64);
  for (const [branch, key] of [["release/v0.5.23", "v0523"], ["release/v1.0.0", "v100"], ["sail/v1.0.1", "v101"]]) {
    for (const target of [branch, heads[branch]]) {
      const env = {TARGET: target, ALLOWED_REPOS: repo};
      const tagged = await run({...env, IMAGE_REF: `${repo}:${tag}`});
      assert.equal(tagged[key], target);
      assert.deepEqual(tagged.image, {repoParts, tag, digest: ""});
      const pinned = await run({...env, IMAGE_REF: `${repo}@${digest}`});
      assert.equal(pinned[key], target);
      assert.deepEqual(pinned.image, {repoParts, tag: "", digest});
    }
  }
  const full = {IMAGE_REF: `${repo}:${tag}`, ALLOWED_REPOS: repo};
  await assert.rejects(run({...full, IMAGE_TAG: tag}), /cannot be combined/);
  await assert.rejects(run({...full, IMAGE_DIGEST: digest}), /cannot be combined/);
  await assert.rejects(run({...full, ALLOWED_REPOS: " "}), /configured default/);
  await assert.rejects(run({...full, ALLOWED_REPOS: "ghcr.io/another/"}), /allowlist/);
  assert.equal((await run({...full, ALLOWED_REPOS: "", DEFAULT_IMAGE: `${repo}:base`})).image.tag, tag);
  const legacy = await run({IMAGE_TAG: tag, IMAGE_DIGEST: digest});
  assert.deepEqual(legacy.image, {repoParts: [], tag, digest});
});

test("workflow planner script treats 404 branch lookup as absent and rethrows other API errors", async t => {
  const script = extractPlannerScript();
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const runPlanner = new AsyncFunction("github", "context", "core", "require", script);
  const repoRoot = resolve(__dirname, "../../..");
  const localRequire = id => require(resolve(repoRoot, id));

  const prevTarget = process.env.TARGET;
  const prevActive = process.env.ACTIVE_REFS;
  const prevHw = process.env.HARDWARE_FILTER;
  const prevModel = process.env.MODEL_FILTER;
  t.after(() => {
    if (prevTarget === undefined) delete process.env.TARGET;
    else process.env.TARGET = prevTarget;
    if (prevActive === undefined) delete process.env.ACTIVE_REFS;
    else process.env.ACTIVE_REFS = prevActive;
    if (prevHw === undefined) delete process.env.HARDWARE_FILTER;
    else process.env.HARDWARE_FILTER = prevHw;
    if (prevModel === undefined) delete process.env.MODEL_FILTER;
    else process.env.MODEL_FILTER = prevModel;
  });

  const v1Sha = "e".repeat(40);
  process.env.TARGET = v1Sha;
  process.env.HARDWARE_FILTER = "zhenwu_m890";
  delete process.env.MODEL_FILTER;
  delete process.env.ACTIVE_REFS;

  const outputs = {};
  const core = {setOutput: (k, v) => { outputs[k] = v; }};
  const context = {
    eventName: "workflow_dispatch",
    repo: {owner: "t-head", repo: "sglang-for-sail"},
  };
  const github404 = {
    rest: {
      repos: {
        getBranch: async ({branch}) => {
          if (branch === "release/v1.0.0") return {data: {commit: {sha: v1Sha}}};
          throw Object.assign(new Error("Not Found"), {status: 404});
        },
      },
    },
  };
  await runPlanner(github404, context, core, localRequire);
  assert.deepEqual(JSON.parse(outputs.image), {repoParts: [], tag: "", digest: ""});
  assert.equal(outputs.v0523, "");
  assert.equal(outputs.v100, v1Sha);
  assert.equal(outputs.hardware, "zhenwu_m890");

  const github503 = {
    rest: {
      repos: {
        getBranch: async () => {
          throw Object.assign(new Error("Service Unavailable"), {status: 503});
        },
      },
    },
  };
  await assert.rejects(
    () => runPlanner(github503, context, core, localRequire),
    /Service Unavailable/,
  );
});

function extractJobSecrets(workflowText, jobName) {
  const lines = workflowText.split(/\r?\n/);
  const meaningful = line => {
    const trimmed = line.trim();
    return trimmed !== "" && !trimmed.startsWith("#");
  };
  const indentOf = line => line.match(/^ */)[0].length;

  let jobsLine = -1;
  for (let i = 0; i < lines.length; i++) {
    if (!meaningful(lines[i])) continue;
    if (indentOf(lines[i]) === 0 && /^jobs:\s*(?:#.*)?$/.test(lines[i])) {
      assert.equal(jobsLine, -1, "Duplicate top-level jobs section");
      jobsLine = i;
    }
  }
  assert.notEqual(jobsLine, -1, "Missing top-level jobs section");

  let jobIndent = null;
  let targetStart = -1;
  let targetEnd = lines.length;
  for (let i = jobsLine + 1; i < lines.length; i++) {
    const line = lines[i];
    if (!meaningful(line)) continue;
    const spaces = indentOf(line);
    if (spaces === 0) break;
    jobIndent ??= spaces;
    if (spaces === jobIndent) {
      if (targetStart !== -1) {
        targetEnd = i;
        break;
      }
      if (new RegExp(`^\\s*${jobName}:\\s*(?:#.*)?$`).test(line)) {
        targetStart = i;
      }
    }
  }
  assert.notEqual(targetStart, -1, `Missing job ${jobName}`);
  for (let i = targetEnd + 1; i < lines.length; i++) {
    const line = lines[i];
    if (!meaningful(line)) continue;
    const spaces = indentOf(line);
    if (spaces === 0) break;
    if (spaces === jobIndent && new RegExp(`^\\s*${jobName}:\\s*(?:#.*)?$`).test(line)) {
      assert.fail(`Duplicate job ${jobName}`);
    }
  }

  let propIndent = null;
  let secretsStart = -1;
  let secretsEnd = targetEnd;
  for (let i = targetStart + 1; i < targetEnd; i++) {
    const line = lines[i];
    if (!meaningful(line)) continue;
    const spaces = indentOf(line);
    if (spaces <= jobIndent) break;
    propIndent ??= spaces;
    if (spaces === propIndent) {
      if (secretsStart !== -1 && secretsEnd === targetEnd) {
        secretsEnd = i;
      }
      if (/^\s*secrets:\s*(?:#.*)?$/.test(line)) {
        assert.equal(secretsStart, -1, `Duplicate secrets section in job ${jobName}`);
        secretsStart = i;
        secretsEnd = targetEnd;
      }
    }
  }
  if (secretsStart === -1) return Object.create(null);

  const secrets = Object.create(null);
  let entryIndent = null;
  for (let i = secretsStart + 1; i < secretsEnd; i++) {
    const line = lines[i];
    if (!meaningful(line)) continue;
    const spaces = indentOf(line);
    if (spaces <= propIndent) break;
    entryIndent ??= spaces;
    assert.equal(spaces, entryIndent, `Unexpected indentation in ${jobName}.secrets: ${line}`);
    const match = /^\s*([A-Za-z0-9_]+):\s*(.+?)\s*(?:#.*)?$/.exec(line);
    assert.ok(match, `Malformed secret entry in ${jobName}.secrets: ${line}`);
    const [, key, value] = match;
    assert.equal(Object.hasOwn(secrets, key), false, `Duplicate secret ${key} in ${jobName}`);
    secrets[key] = value;
  }
  return secrets;
}

test("nightly-dispatch-ppu forwards PPU_CI_NOTIFY_TARGETS_JSON on each named release job", () => {
  const workflow = readFileSync(
    resolve(__dirname, "../../../.github/workflows/nightly-dispatch-ppu.yml"),
    "utf8",
  );
  for (const jobName of ["release-v0523", "release-v100", "sail-v101"]) {
    const secrets = extractJobSecrets(workflow, jobName);
    assert.equal(
      secrets.PPU_CI_NOTIFY_TARGETS_JSON,
      "${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}",
      `${jobName} must forward PPU_CI_NOTIFY_TARGETS_JSON`,
    );
    assert.equal(
      secrets.PPU_CI_NOTIFY_WEBHOOK_URL,
      "${{ secrets.PPU_CI_NOTIFY_WEBHOOK_URL }}",
      `${jobName} must forward PPU_CI_NOTIFY_WEBHOOK_URL`,
    );
    assert.equal(
      secrets.PPU_CI_NOTIFY_SIGNING_SECRET,
      "${{ secrets.PPU_CI_NOTIFY_SIGNING_SECRET }}",
      `${jobName} must forward PPU_CI_NOTIFY_SIGNING_SECRET`,
    );
    assert.equal(
      secrets.PPU_CI_NOTIFY_ROSTER_JSON,
      "${{ secrets.PPU_CI_NOTIFY_ROSTER_JSON }}",
      `${jobName} must forward PPU_CI_NOTIFY_ROSTER_JSON`,
    );
  }
});

test("extractJobSecrets detects missing binding moved to another job or plan.env", () => {
  const workflow = readFileSync(
    resolve(__dirname, "../../../.github/workflows/nightly-dispatch-ppu.yml"),
    "utf8",
  );
  const v1Section = workflow.slice(workflow.indexOf("  release-v100:"));
  const removedFromV1 =
    workflow.slice(0, workflow.indexOf("  release-v100:")) +
    v1Section.replace(
      /^\s+PPU_CI_NOTIFY_TARGETS_JSON:\s+\$\{\{\s*secrets\.PPU_CI_NOTIFY_TARGETS_JSON\s*\}\}\r?\n/m,
      "",
    );

  const movedToDisabledJob =
    removedFromV1.trimEnd() +
    "\n\n  release-disabled:\n    if: false\n    uses: t-head/sglang-for-sail/.github/workflows/nightly-test-ppu.yml@main\n    secrets:\n      PPU_CI_NOTIFY_TARGETS_JSON: ${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}\n";
  assert.equal(
    extractJobSecrets(movedToDisabledJob, "release-v0523").PPU_CI_NOTIFY_TARGETS_JSON,
    "${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}",
  );
  assert.equal(
    extractJobSecrets(movedToDisabledJob, "release-v100").PPU_CI_NOTIFY_TARGETS_JSON,
    undefined,
  );

  const movedToPlanEnv = removedFromV1.replace(
    "        env:\n",
    "        env:\n          PPU_CI_NOTIFY_TARGETS_JSON: ${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}\n",
  );
  assert.equal(
    extractJobSecrets(movedToPlanEnv, "release-v100").PPU_CI_NOTIFY_TARGETS_JSON,
    undefined,
  );

  const duplicatedInJob = workflow.replace(
    "      PPU_CI_NOTIFY_TARGETS_JSON: ${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}\n",
    "      PPU_CI_NOTIFY_TARGETS_JSON: ${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}\n      PPU_CI_NOTIFY_TARGETS_JSON: ${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}\n",
  );
  assert.throws(() => extractJobSecrets(duplicatedInJob, "release-v0523"), /Duplicate secret/);
});

test("validateHardwareFilter, resolveHardwarePool, and nightly-dispatch-ppu enforce native dual-pool isolation", async t => {
  assert.equal(validateHardwareFilter(undefined), "zhenwu_m890");
  assert.equal(validateHardwareFilter(""), "zhenwu_m890");
  assert.equal(validateHardwareFilter("zhenwu_m890"), "zhenwu_m890");
  assert.equal(validateHardwareFilter("zhenwu_810e"), "zhenwu_810e");
  for (const bad of ["all", "810e", "m890", "ZHENWU_810E", " zhenwu_810e ", 123]) {
    assert.throws(() => validateHardwareFilter(bad), /hardware_filter/);
  }

  assert.deepEqual(schedulePoolByCron, {
    "0 16 * * *": "zhenwu_m890",
    "5 16 * * *": "zhenwu_810e",
  });
  assert.equal(resolveHardwarePool({event: "schedule", scheduleCron: "0 16 * * *"}), "zhenwu_m890");
  assert.equal(resolveHardwarePool({event: "schedule", scheduleCron: "5 16 * * *"}), "zhenwu_810e");
  assert.equal(resolveHardwarePool({event: "schedule"}), "zhenwu_m890");
  assert.throws(() => resolveHardwarePool({event: "schedule", scheduleCron: "10 16 * * *"}), /schedule cron/);
  assert.equal(resolveHardwarePool({event: "workflow_dispatch", hardwareFilter: ""}), "zhenwu_m890");
  assert.equal(resolveHardwarePool({event: "workflow_dispatch", hardwareFilter: "zhenwu_810e"}), "zhenwu_810e");
  assert.throws(() => resolveHardwarePool({event: "workflow_dispatch", hardwareFilter: "all"}), /hardware_filter/);

  const workflow = readFileSync(
    resolve(__dirname, "../../../.github/workflows/nightly-dispatch-ppu.yml"),
    "utf8",
  );
  assert.match(workflow, /^\s+hardware_filter:\s*$/m);
  assert.match(workflow, /^\s+- cron:\s*'0 16 \* \* \*'\s*$/m);
  assert.match(workflow, /^\s+- cron:\s*'5 16 \* \* \*'\s*$/m);
  assert.match(workflow, /sglang-ppu-nightly-dispatch-m890/);
  assert.match(workflow, /sglang-ppu-nightly-dispatch-810e/);
  assert.match(workflow, /sglang-ppu-nightly-dispatch-invalid-/);
  assert.doesNotMatch(workflow, /'sglang-ppu-nightly-dispatch'/);
  assert.doesNotMatch(workflow, /actions:\s*write/);
  assert.doesNotMatch(workflow, /createWorkflowDispatch/);
  const hwForwards = workflow.match(/^\s+hardware_filter:\s+\$\{\{\s*needs\.plan\.outputs\.hardware\s*\}\}\s*$/gm) || [];
  assert.equal(hwForwards.length, 3, "all three versions must forward needs.plan.outputs.hardware");

  const runPlanner = new (Object.getPrototypeOf(async function () {}).constructor)(
    "github", "context", "core", "require", extractPlannerScript("refs"),
  );
  const repoRoot = resolve(__dirname, "../../..");
  const localRequire = id => require(resolve(repoRoot, id));

  const envKeys = ["TARGET", "ACTIVE_REFS", "HARDWARE_FILTER", "SCHEDULE_CRON", "GITHUB_REF_PROTECTED", "GITHUB_TRIGGERING_ACTOR"];
  const savedEnv = Object.fromEntries(envKeys.map(k => [k, process.env[k]]));
  t.after(() => {
    for (const k of envKeys) {
      if (savedEnv[k] === undefined) delete process.env[k];
      else process.env[k] = savedEnv[k];
    }
  });
  const resetEnv = (overrides = {}) => {
    for (const k of envKeys) delete process.env[k];
    Object.assign(process.env, overrides);
  };

  const outputs = {};
  const core = {setOutput: (k, v) => { outputs[k] = v; }};
  const shaV0523 = "a".repeat(40);
  const shaV100 = "b".repeat(40);
  const shaDispatch = "c".repeat(40);
  const githubStub = {
    request: async () => ({
      data: [{ref: "refs/heads/sail_ci_cd", after: shaDispatch, actor: {login: "maintainer"}}],
    }),
    rest: {
      repos: {
        get: async () => ({data: {default_branch: "sail_ci_cd"}}),
        getBranch: async ({branch}) => ({
          data: {
            name: branch,
            protected: true,
            commit: {sha: branch === "release/v0.5.23" ? shaV0523 : shaV100},
          },
        }),
        getCollaboratorPermissionLevel: async ({username}) => ({
          data: {permission: username === "maintainer" ? "write" : "read"},
        }),
      },
    },
  };

  const dispatchCtx = {
    eventName: "workflow_dispatch",
    repo: {owner: "t-head", repo: "sglang-for-sail"},
  };
  for (const badHw of ["bad_hw", "all"]) {
    resetEnv({TARGET: "release/v0.5.23", HARDWARE_FILTER: badHw});
    await assert.rejects(() => runPlanner(githubStub, dispatchCtx, core, localRequire), /hardware_filter/);
  }

  for (const [hw, expectedPool] of [["", "zhenwu_m890"], ["zhenwu_m890", "zhenwu_m890"], ["zhenwu_810e", "zhenwu_810e"]]) {
    resetEnv({TARGET: "release/v0.5.23", HARDWARE_FILTER: hw});
    await runPlanner(githubStub, dispatchCtx, core, localRequire);
    assert.deepEqual(
      {v0523: outputs.v0523, v100: outputs.v100, v101: outputs.v101, hardware: outputs.hardware},
      {v0523: "release/v0.5.23", v100: "", v101: "", hardware: expectedPool},
    );
  }

  for (const [cron, expectedPool] of [["0 16 * * *", "zhenwu_m890"], ["5 16 * * *", "zhenwu_810e"]]) {
    resetEnv({SCHEDULE_CRON: cron});
    await runPlanner(githubStub, {...dispatchCtx, eventName: "schedule"}, core, localRequire);
    assert.deepEqual(
      {v0523: outputs.v0523, v100: outputs.v100, v101: outputs.v101, hardware: outputs.hardware},
      {v0523: "release/v0.5.23", v100: "release/v1.0.0", v101: "sail/v1.0.1", hardware: expectedPool},
    );
  }

  // Native actors (schedule, allowlisted t-head-pr-security-bot[bot], and write maintainer) pass ppu_approval.resolve().
  for (const branch of ["release/v0.5.23", "release/v1.0.0", "sail/v1.0.1"]) {
    resetEnv({GITHUB_REF_PROTECTED: "true"});
    const cronRes = await ppuApproved.resolve({
      github: githubStub,
      context: {eventName: "schedule", ref: "refs/heads/sail_ci_cd", sha: shaDispatch, repo: dispatchCtx.repo},
      label: "run-ci-ppu-nightly",
      ref: branch,
    });
    assert.equal(cronRes.approved, true);

    resetEnv({GITHUB_TRIGGERING_ACTOR: "t-head-pr-security-bot[bot]"});
    const botRes = await ppuApproved.resolve({
      github: githubStub,
      context: {eventName: "workflow_dispatch", actor: "t-head-pr-security-bot[bot]", ref: "refs/heads/sail_ci_cd", sha: shaDispatch, repo: dispatchCtx.repo},
      label: "run-ci-ppu-nightly",
      ref: branch,
      allowedDispatchBots: "t-head-pr-security-bot[bot]",
    });
    assert.equal(botRes.approved, true);

    resetEnv({GITHUB_TRIGGERING_ACTOR: "maintainer"});
    const humanRes = await ppuApproved.resolve({
      github: githubStub,
      context: {eventName: "workflow_dispatch", actor: "maintainer", ref: "refs/heads/sail_ci_cd", sha: shaDispatch, repo: dispatchCtx.repo},
      label: "run-ci-ppu-nightly",
      ref: branch,
      allowedDispatchBots: "t-head-pr-security-bot[bot]",
    });
    assert.equal(humanRes.approved, true);
  }
});
