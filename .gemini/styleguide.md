## PPU Model Sanity recommendations for code review

For a pull request targeting release/v1.0.0, include one standalone line in
every review body, including follow-up reviews. Reassess the full PR diff at
the current head. Write outside Markdown fences. Use this exact prefix and a
single-line JSON object mapping each selected policy key to its reason.

`PPU_SANITY_V1={"policy-key":"What changed and which execution path this case exercises"}`

Choose all relevant distinct filename stems from `test/ppu/policy/models/`
that declare `tiers.model_sanity`. Check the effective preset, hardware,
precision, and parallelism against the changed code. Prefer complementary
coverage. If no Model Sanity case is relevant, give a reason using
`PPU_SANITY_V1={"skip":"Reason no model run is needed"}` instead.
Make your own assessment of the diff. Do not issue CI commands.
