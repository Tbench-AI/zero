# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Native code generation backends (CUDA C++17, AMD ROCm HIP, Apple Metal, Vulkan SPIR-V, CPU C11)."""

from .c11 import emit_c11_header, emit_c11_source
from .gpu import emit_abi_manifest, emit_gpu_source
from .metal import emit_metal_source
from .vulkan import emit_vulkan_source

__all__ = [
    "emit_abi_manifest",
    "emit_c11_header",
    "emit_c11_source",
    "emit_gpu_source",
    "emit_metal_source",
    "emit_vulkan_source",
]
