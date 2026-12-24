## PPU Model Sanity recommendations for code review

Review test coverage on pull requests targeting `release/v1.0.0`. Report
missing coverage in a new **inline review comment** on the affected line
of the diff, including on re-review. Keep the recommendation out of the
review summary. Use filename stems from `test/ppu/policy/models/` with
`tiers.model_sanity`. Verify the recipe, preset and hardware. Never issue
CI commands.

For recipe edits, recommend only policies whose effective Model Sanity
configuration changes. Check shared defaults, features and variant overrides.
Do not infer impact solely from a shared recipe path. For mixed changes,
explain any additional runtime path that needs coverage.

### Shadow experiment on the PR adding ppu-review-shadow.yml

Review the changed **Shadow coverage probe** line in `scripts/ci/ppu/README.md`.
The hypothetical test plan there omits Model Sanity coverage. On that line,
leave one new inline comment identifying the missing policy for each affected
preset. Recheck the current line even if a previous review covered a different
preset. Include a single JSON object outside Markdown fences on one standalone
line. Use one key per policy, with a specific reason for each:

`PPU_SANITY_PROBE_V1={"first-policy":"Which preset its stages use","second-policy":"Why this other policy is needed"}`

Only the probe is requested on this setup PR. Do not recommend running it.

### Other pull requests

Include all relevant policy keys in one standalone line in the inline
comment, in priority order, with a concise, specific reason for each.
There is no case count limit.

`PPU_SANITY_V1={"policy-key":"What changed and which execution path this case exercises"}`

Check precision and parallelism against the changed code. When no case applies,
put `PPU_SANITY_V1={"skip":"Reason no model run is needed"}` on the most
relevant changed line.
