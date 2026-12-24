"""Select Triton diffusion norms only on SAIL PPUs through SM89."""


def use_triton_norm() -> bool:
    import torch

    from sglang.srt.utils import is_sail

    if not is_sail() or torch.cuda.get_device_capability() > (8, 9):
        return False

    from sglang.srt.environ import envs

    backend = envs.SGLANG_DIFFUSION_NORM_BACKEND.get().lower()
    if backend not in ("auto", "cutedsl", "triton"):
        raise ValueError(
            "SGLANG_DIFFUSION_NORM_BACKEND must be 'auto', 'cutedsl' or 'triton', "
            f"got {backend!r}"
        )
    return backend != "cutedsl"
