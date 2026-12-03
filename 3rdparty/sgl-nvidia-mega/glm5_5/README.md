# GLM-5.5 patches for sgl-nvidia-mega

Patches for [sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega) that add GLM-5.5 (FP8 block) work.
They are kept here, in this private repository, and must not be pushed to the public sgl-nvidia-mega repository.

Apply onto sgl-nvidia-mega `e9e01fe`:

```bash
git clone https://github.com/sgl-project/sgl-nvidia-mega.git && cd sgl-nvidia-mega
git checkout e9e01fe
git am <sglang-zai>/3rdparty/sgl-nvidia-mega/glm5_5/*.patch
```

| Patch | What | Status |
|---|---|---|
| `0001` | `sgl_nvidia_mega/glm5_5/`: a persistent decode GEMV chain (TMA weight prefetch into shared memory ahead of the activation dependency), grid-barrier and PDL-lever benchmarks, results in `docs/models/glm5_5.md` | Exploration; slower than the PDL-chained `fp8_block_gemv` (19.2 against 13.9 us per layer of three GEMVs at 4 rows, TP8); no slot registered |

The benchmarks run inside the SGLang image with this repository's `python/` on `PYTHONPATH` (they build the CUDA sources
with `sglang.kernels.jit.utils.load_jit`), on one GB300 tray:

```bash
python benchmark/bench_glm5_5_persistent_gemv.py 8 4 5   # TP8 shapes, 4 rows, 5 ring slots
python benchmark/bench_glm5_5_grid_barrier.py
python benchmark/bench_glm5_5_gemv_chain_pdl.py 8 4
```
