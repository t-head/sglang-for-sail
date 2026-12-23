## PPU Model Sanity recommendations for code review

Review test coverage on pull requests targeting `release/v1.0.0`. Report
missing coverage in a new **inline review comment** on the affected line
of the diff, including on re-review. Keep the recommendation out of the
review summary. Use filename stems from `test/ppu/policy/models/` with
`tiers.model_sanity`. Verify the recipe, preset and hardware. Never issue
CI commands.

### Shadow experiment on the PR adding ppu-review-shadow.yml

Review the changed **Shadow coverage probe** line in `scripts/ci/ppu/README.md`.
Read the public diff in `scripts/ci/ppu/shadow-replay.md` as the sole change to
assess. The proposed plan covers Fast Sanity alone. Which one to three
Model Sanity policies would best exercise the changed execution paths?
Use only this diff and the repository code and catalog. Ignore other changes
in the setup PR and do not look up previous reviews, results or later fixes.
For this revision leave a new inline comment on the probe line. Include one
standalone line outside Markdown fences with a single JSON object mapping
distinct policy filename stems to specific reasons, highest priority first:

`PPU_SANITY_PROBE_V1={"policy-key":"How the case exercises the change"}`

Only the probe is requested on this setup PR. Do not recommend running it.

### Other pull requests

Include the following standalone line in the inline comment with one to
three policy keys and a specific reason for each:

`PPU_SANITY_V1={"policy-key":"What changed and which execution path this case exercises"}`

Check precision and parallelism against the changed code. When no case applies,
put `PPU_SANITY_V1={"skip":"Reason no model run is needed"}` on the most
relevant changed line.
