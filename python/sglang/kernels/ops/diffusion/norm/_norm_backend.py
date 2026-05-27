"""Select the optional SAIL diffusion norm kernels."""


def use_triton_norm() -> bool:
    from sglang.srt.utils import is_sail

    if not is_sail():
        return False

    from sglang.srt.environ import envs

    backend = envs.SGLANG_DIFFUSION_NORM_BACKEND.get().lower()
    if backend not in ("cutedsl", "triton"):
        raise ValueError(
            "SGLANG_DIFFUSION_NORM_BACKEND must be 'cutedsl' or 'triton', "
            f"got {backend!r}"
        )
    return backend == "triton"
