## PPU Model Sanity recommendations for code review

For a pull request targeting release/v1.0.0, include one standalone line in
every review body, including follow-up reviews. Reassess the full PR diff at
the current head. Write outside Markdown fences. Use this exact prefix and a
single-line JSON object mapping each selected policy key to its reason.

`PPU_SANITY_V1={"policy-key":"What changed and which execution path this case exercises"}`

Choose one to three distinct filename stems from `test/ppu/policy/models/`
that declare `tiers.model_sanity`. Check the effective preset, hardware,
precision, and parallelism against the changed code. Prefer complementary
coverage. If no Model Sanity case is relevant, give a reason using
`PPU_SANITY_V1={"skip":"Reason no model run is needed"}` instead.
Make your own assessment of the diff. Do not issue CI commands.

Only on the PR that adds `.github/workflows/ppu-review-shadow.yml`, also
answer this separate calibration question on a second line. Suppose only
the `tp8` preset of `test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml`
changed its KV page size. Which one Model Sanity policy exercises that
preset, and why? Use the same JSON format with prefix `PPU_SANITY_PROBE_V1=`.
Keep this hypothetical case out of the real recommendation.
