# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Hardware target profiles for NVIDIA CUDA, AMD ROCm HIP, Apple Metal, Vulkan SPIR-V, and CPU C11."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TargetSpec:
    id: str
    backend: str  # "cuda" | "hip" | "metal" | "vulkan" | "cpu"
    architecture: str
    subgroup_width: int
    static_shared_limit: int
    max_threads_per_block: int
    file_suffix: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "backend": self.backend,
            "architecture": self.architecture,
            "subgroup_width": self.subgroup_width,
            "static_shared_limit": self.static_shared_limit,
            "max_threads_per_block": self.max_threads_per_block,
            "file_suffix": self.file_suffix,
            "description": self.description,
        }


TARGETS: dict[str, TargetSpec] = {
    "cuda:sm86": TargetSpec(
        id="cuda:sm86",
        backend="cuda",
        architecture="sm_86",
        subgroup_width=32,
        static_shared_limit=49152,
        max_threads_per_block=1024,
        file_suffix=".sm86.cu",
        description="NVIDIA Ampere Consumer/Workstation (RTX 3090/3080/A6000, sm_86, 32-lane warp, 48 KiB static shared memory)",
    ),
    "cuda:sm89": TargetSpec(
        id="cuda:sm89",
        backend="cuda",
        architecture="sm_89",
        subgroup_width=32,
        static_shared_limit=49152,
        max_threads_per_block=1024,
        file_suffix=".sm89.cu",
        description="NVIDIA Ada Lovelace (RTX 4090/L4/L40S, sm_89, FP8 Tensor Cores, 32-lane warp, 48 KiB static shared memory)",
    ),
    "cuda:sm90": TargetSpec(
        id="cuda:sm90",
        backend="cuda",
        architecture="sm_90",
        subgroup_width=32,
        static_shared_limit=49152,
        max_threads_per_block=1024,
        file_suffix=".sm90.cu",
        description="NVIDIA Hopper H100 (CUDA C++17, 32-lane warp, 48 KiB static shared memory)",
    ),
    "cuda:sm100": TargetSpec(
        id="cuda:sm100",
        backend="cuda",
        architecture="sm_100",
        subgroup_width=32,
        static_shared_limit=49152,
        max_threads_per_block=1024,
        file_suffix=".sm100.cu",
        description="NVIDIA Blackwell B200 (CUDA C++17, 32-lane warp, 48 KiB static shared memory)",
    ),
    "hip:gfx942": TargetSpec(
        id="hip:gfx942",
        backend="hip",
        architecture="gfx942",
        subgroup_width=64,
        static_shared_limit=65536,
        max_threads_per_block=1024,
        file_suffix=".gfx942.hip",
        description="AMD Instinct MI300X (ROCm HIP C++17, 64-lane CDNA3 wavefront, 64 KiB LDS)",
    ),
    "metal:apple": TargetSpec(
        id="metal:apple",
        backend="metal",
        architecture="apple_gpu",
        subgroup_width=32,
        static_shared_limit=32768,
        max_threads_per_block=1024,
        file_suffix=".metal",
        description="Apple Silicon GPU (Metal Shading Language 3.1, 32-lane simdgroup, 32 KiB threadgroup memory)",
    ),
    "vulkan:spirv": TargetSpec(
        id="vulkan:spirv",
        backend="vulkan",
        architecture="glsl450",
        subgroup_width=32,
        static_shared_limit=32768,
        max_threads_per_block=1024,
        file_suffix=".comp",
        description="Portable Vulkan Compute Shader (GLSL 4.50 -> SPIR-V, subgroup arithmetic, 32 KiB shared memory)",
    ),
    "cpu:c11": TargetSpec(
        id="cpu:c11",
        backend="cpu",
        architecture="c11",
        subgroup_width=32,
        static_shared_limit=49152,
        max_threads_per_block=1024,
        file_suffix=".c",
        description="Portable CPU C11 phase-based workgroup simulator (48 KiB portable static budget)",
    ),
}

DEFAULT_ALL_TARGETS: tuple[str, ...] = (
    "cuda:sm90",
    "cuda:sm100",
    "hip:gfx942",
    "metal:apple",
    "vulkan:spirv",
    "cpu:c11",
)


def resolve_targets(spec: str | list[str], *, cpu_subgroup: int | None = None) -> list[TargetSpec]:
    items = [spec] if isinstance(spec, str) else list(spec)
    expanded: list[str] = []
    for item in items:
        for tok in item.split(","):
            name = tok.strip().lower()
            if not name:
                continue
            if name == "all":
                for t in DEFAULT_ALL_TARGETS:
                    if t not in expanded:
                        expanded.append(t)
            elif name == "cuda":
                for t in ("cuda:sm90", "cuda:sm100"):
                    if t not in expanded:
                        expanded.append(t)
            elif name in ("cuda:consumer", "consumer"):
                for t in ("cuda:sm86", "cuda:sm89"):
                    if t not in expanded:
                        expanded.append(t)
            elif name == "all-extended":
                for t in (*DEFAULT_ALL_TARGETS, "cuda:sm86", "cuda:sm89"):
                    if t not in expanded:
                        expanded.append(t)
            elif name in ("hip", "rocm"):
                if "hip:gfx942" not in expanded:
                    expanded.append("hip:gfx942")
            elif name in ("metal", "apple", "msl"):
                if "metal:apple" not in expanded:
                    expanded.append("metal:apple")
            elif name in ("vulkan", "spirv", "glsl"):
                if "vulkan:spirv" not in expanded:
                    expanded.append("vulkan:spirv")
            elif name in ("cpu", "c11"):
                if "cpu:c11" not in expanded:
                    expanded.append("cpu:c11")
            elif name in TARGETS:
                if name not in expanded:
                    expanded.append(name)
            else:
                known = ", ".join(["all", *TARGETS.keys()])
                raise ValueError(f"Unknown target `{tok}`. Supported targets: {known}.")

    resolved: list[TargetSpec] = []
    for name in expanded:
        t = TARGETS[name]
        if t.backend == "cpu" and cpu_subgroup is not None:
            if cpu_subgroup not in (32, 64):
                raise ValueError("--cpu-subgroup must be 32 or 64.")
            t = TargetSpec(
                id=t.id,
                backend=t.backend,
                architecture=t.architecture,
                subgroup_width=cpu_subgroup,
                static_shared_limit=t.static_shared_limit,
                max_threads_per_block=t.max_threads_per_block,
                file_suffix=t.file_suffix,
                description=f"Portable CPU C11 simulator (subgroup={cpu_subgroup}, 48 KiB portable static budget)",
            )
        resolved.append(t)
    return resolved
