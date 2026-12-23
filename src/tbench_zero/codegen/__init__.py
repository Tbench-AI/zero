"""Native code generation backends (CUDA C++17, AMD ROCm HIP C++17, portable CPU C11)."""

from .c11 import emit_c11_header, emit_c11_source
from .gpu import emit_abi_manifest, emit_gpu_source

__all__ = [
    "emit_abi_manifest",
    "emit_c11_header",
    "emit_c11_source",
    "emit_gpu_source",
]
