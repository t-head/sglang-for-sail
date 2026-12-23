# SGLang PPU recipe CI

## Find the matrix for a revision

Open the [PR Test (PPU) run](https://github.com/t-head/sglang-for-sail/actions/workflows/pr-test-ppu.yml)
for your branch or the [Lint run](https://github.com/t-head/sglang-for-sail/actions/workflows/lint.yml)
for your pull request. CI renders the matrix automatically during recipe validation.

- **Summary** shows Fast Sanity and Model Sanity coverage by hardware. The source link identifies the exact commit that CI checked out. Lint uses the PR merge commit, while PR Test (PPU) uses the selected revision.
- **Artifacts** contains `ppu-recipe-matrix`. Download it and open `PPU-Recipe-CI-Matrix.md` for sanity policy slugs, GSM8K golden references, and the full catalog of serving presets. The links point to that same commit.

## Edit a recipe

Read the [authoring guide](AUTHORING.md) for validation and CI admission rules.
Edit [serving recipes](recipes/) for server commands and [model policies](policy/models/)
for CI workloads. See the [runner guide](../../scripts/ci/ppu/README.md) for workflow labels and provisioning.

To preview the matrix locally with PyYAML installed, run this command from the repository root.

```bash
python3 -B scripts/ci/ppu/ppu_recipe.py render-matrix
```

CI stores the rendered Markdown with the run. No README update is needed when recipes change.
