"""PPU single-kernel grouped wo_a, row quantization and wo_b."""


def project(x, sx, a, sa, b, sb, work):
    """M1..32, G8/K4096/R1024/H5120 FP8 projection; workspace is runtime-owned."""
    from sglang.kernels.kda_kernels.ppu_dsv41_output_projection import project as impl

    return impl(x, sx, a, sa, b, sb, work)
