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

Include all relevant policy keys in one standalone line in the inline
comment, in priority order, with a concise, specific reason for each.
There is no case count limit.

`PPU_SANITY_V1={"policy-key":"What changed and which execution path this case exercises"}`

Check precision and parallelism against the changed code. When no case applies,
put `PPU_SANITY_V1={"skip":"Reason no model run is needed"}` on the most
relevant changed line.
