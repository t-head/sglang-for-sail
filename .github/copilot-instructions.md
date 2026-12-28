## PPU Model Sanity review output

For reviews and re-reviews targeting `release/v1.0.0`, put your Model Sanity
coverage recommendation in one new top-level inline comment on a changed
line. Use one standalone JSON line outside Markdown fences with policy
filename stems from `test/ppu/policy/models/` and a reason for each.

`PPU_SANITY_V1={"policy-key":"Reason this case covers the change"}`

If no policy applies, write `PPU_SANITY_V1={"skip":"Reason"}` instead.
Do not issue CI commands. The dispatcher validates all recommendations.
