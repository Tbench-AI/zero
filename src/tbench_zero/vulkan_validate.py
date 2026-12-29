# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""SPIR-V header validation and Vulkan/Intel Xe/WebGPU GLSL compute shader layout verifier."""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

SPIRV_MAGIC = 0x07230203

_BINDING_RE = re.compile(
    r"layout\s*\(\s*std430\s*,\s*set\s*=\s*(\d+)\s*,\s*binding\s*=\s*(\d+)\s*\)\s*(readonly\s+|writeonly\s+)?buffer\s+(\w+)"
)
_LOCAL_SIZE_RE = re.compile(
    r"layout\s*\(\s*local_size_x\s*=\s*(\d+)\s*,\s*local_size_y\s*=\s*(\d+)\s*,\s*local_size_z\s*=\s*(\d+)\s*\)\s*in\s*;"
)


def validate_spirv_binary(data: bytes) -> dict[str, Any]:
    """Validate SPIR-V binary magic number, alignment, version, and ID bound (zero external deps)."""
    if len(data) < 20 or (len(data) % 4) != 0:
        return {"valid": False, "error": f"Invalid SPIR-V byte length: {len(data)} (must be >=20 and 4-byte aligned)."}
    magic, version, generator, bound, reserved = struct.unpack("<5I", data[:20])
    if magic != SPIRV_MAGIC:
        return {"valid": False, "error": f"Invalid SPIR-V magic: 0x{magic:08x} (expected 0x{SPIRV_MAGIC:08x})."}
    if reserved != 0:
        return {"valid": False, "error": f"Non-zero SPIR-V header reserved word: {reserved}."}
    if bound == 0:
        return {"valid": False, "error": "SPIR-V ID bound must be > 0."}
    major = (version >> 16) & 0xFF
    minor = (version >> 8) & 0xFF
    return {
        "valid": True,
        "version": f"{major}.{minor}",
        "generator": generator,
        "id_bound": bound,
        "word_count": len(data) // 4,
    }


def inspect_vulkan_glsl_shader(source_text: str) -> dict[str, Any]:
    """Validate Vulkan 1.2 / WebGPU-compatible compute shader layout, bindings, and workgroup limits."""
    errors: list[str] = []
    if "#version 450" not in source_text:
        errors.append("Missing `#version 450` header required for Vulkan 1.2 SPIR-V.")

    ls = _LOCAL_SIZE_RE.search(source_text)
    if ls is None:
        errors.append("Missing `layout(local_size_x=..., local_size_y=..., local_size_z=...) in;` declaration.")
        workgroup = (0, 0, 0)
    else:
        workgroup = (int(ls.group(1)), int(ls.group(2)), int(ls.group(3)))
        total_invocations = workgroup[0] * workgroup[1] * workgroup[2]
        # WebGPU & Intel Xe minimum guaranteed maxComputeInvocationsPerWorkgroup is 256
        if total_invocations <= 0 or total_invocations > 1024:
            errors.append(f"Workgroup invocation count {total_invocations} exceeds Vulkan/WebGPU portable limits.")

    bindings: list[dict[str, Any]] = []
    seen_slots: set[tuple[int, int]] = set()
    for m in _BINDING_RE.finditer(source_text):
        s_idx, b_idx = int(m.group(1)), int(m.group(2))
        qual = (m.group(3) or "").strip()
        name = m.group(4)
        if (s_idx, b_idx) in seen_slots:
            errors.append(f"Duplicate descriptor slot set={s_idx}, binding={b_idx} on `{name}`.")
        seen_slots.add((s_idx, b_idx))
        bindings.append({"set": s_idx, "binding": b_idx, "qualifier": qual, "name": name})

    if not bindings:
        errors.append("Shader declares zero std430 storage buffer bindings.")

    webgpu_compatible = (workgroup[0] * workgroup[1] * workgroup[2]) <= 256 and len(bindings) <= 8 and not errors
    return {
        "valid": len(errors) == 0,
        "workgroup": list(workgroup),
        "bindings": bindings,
        "webgpu_min_limits_compatible": webgpu_compatible,
        "errors": errors,
    }


def run_spirv_val(spv_path: Path) -> dict[str, Any]:
    """Run Khronos `spirv-val` if installed on PATH, else report unavailable cleanly."""
    tool = shutil.which("spirv-val")
    if tool is None:
        return {"available": False, "passed": None, "output": "spirv-val not found on PATH"}
    proc = subprocess.run([tool, str(spv_path)], capture_output=True, text=True, timeout=30.0, check=False)
    return {"available": True, "passed": proc.returncode == 0, "output": (proc.stdout + proc.stderr).strip()}
