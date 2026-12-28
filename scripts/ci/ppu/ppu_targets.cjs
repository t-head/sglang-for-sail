// SPDX-License-Identifier: Apache-2.0
// Job IDs must match the literal reusable workflow calls in pr-test-ppu.yml.
const targets = new Map([
  ["release/v0.5.23", "release-v0523"],
  ["release/v1.0.0", "release-v100"],
  ["sail/v1.0.1", "sail-v101"],
]);

function supportsModelSanity(branch) {
  return branch === "release/v1.0.0" || branch === "sail/v1.0.1";
}

module.exports = {targets, supportsModelSanity};
