"""SinianOps JIT compilation & PPU hardware header discovery."""

from .loader import (
    csrc_path,
    find_ppu_header_includes,
    is_ppu_headers_available,
    load_cuda_extension,
)

__all__ = [
    "csrc_path",
    "find_ppu_header_includes",
    "is_ppu_headers_available",
    "load_cuda_extension",
]
