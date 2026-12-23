# CuTeDSL to Triton: Fused Diffusion Norm Kernels

## Summary

On SAIL PPU, set `SGLANG_DIFFUSION_NORM_BACKEND=triton` before starting SGLang to use
the Triton scale/shift operators and the fused Z-Image gates. The default
(`cutedsl`) keeps the release's CuTeDSL scale/shift and native Z-Image paths.
Other CUDA devices ignore this setting and keep the original kernels.
The Triton implementation supports FP16, BF16 and FP32 and uses the rounded
first output as input to the second normalization.

## Kernels ported

| Kernel | Function |
|--------|----------|
| `fused_norm_scale_shift` | `y = norm(x) * (1 + scale) + shift` |
| `fused_scale_residual_norm_scale_shift` | `res_out = residual + gate * x; y = norm(res_out) * (1 + scale) + shift` |
| `fused_norm_tanh_mul_add` | `y = norm(x) * tanh(scale) + shift` |
| `fused_norm_tanh_mul_add_norm_scale` | `y = norm(x) * tanh(scale) + shift; y2 = norm(y) * (1 + scale2)` |

The public entry points live in `sglang.kernels.ops.diffusion`. The
`norm/_norm_backend.py` module selects the scale/shift implementation on
first import. Z-Image passes the unmodified MLP scale into the double-norm
kernel, which adds one internally.

## Test steps

For single-card PPU serving and media validation, see the
[Wan 2.2, MiniMax-H3 and Qwen-Image guide](https://github.com/t-head/sglang-for-sail/blob/b3c957501c62a89356df5989f1c8b347b58ea322/AI/sglang-diffusion-ppu/README.md).

### 1. Unit tests

```bash
# Triton kernel UT (against fp32 PyTorch reference, covers layer/rms norm × multiple D/BS/shapes)
pytest test/registered/kernels/ops/diffusion/test_fused_norm_triton.py -v --tb=short
```

### 2. End-to-end model tests

```bash
# Qwen-Image — triton path
SGLANG_DIFFUSION_NORM_BACKEND=triton sglang generate \
  --model-path /mnt/datasets/qwen/v1.0/Qwen-Image \
  --prompt "a banana" \
  --guidance-scale 4.0 --height 512 --width 512 \
  --num-inference-steps 30 --seed 42 --num-gpus 1 \
  --save-output --output-path outputs --output-file-name "qwen_triton.png"

# Z-Image-Turbo — triton path
SGLANG_DIFFUSION_NORM_BACKEND=triton sglang generate \
  --model-path /mnt/datasets/Turbo/v1.0/Z-Image-Turbo \
  --prompt "An apple" \
  --save-output --output-path outputs --output-file-name "zturbo_triton.png"
```

### 3. Verify triton kernel is invoked

```bash
SGLANG_DIFFUSION_NORM_DEBUG=1 SGLANG_DIFFUSION_NORM_BACKEND=triton \
  sglang generate ... 2>&1 | grep "norm-debug"
```

Expected: log lines containing `SINGLE-PASS` or `TILED`, confirming the triton path is active.
