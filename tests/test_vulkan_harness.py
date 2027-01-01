# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Tests for Vulkan 1.2 / Intel Xe / WebGPU SPIR-V shader validation and benchmark harness."""

from __future__ import annotations

import struct
from pathlib import Path

from tbench_zero.codegen import emit_vulkan_source
from tbench_zero.frontend import parse_zero_file
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module
from tbench_zero.vulkan_validate import SPIRV_MAGIC, inspect_vulkan_glsl_shader, validate_spirv_binary

ROOT = Path(__file__).resolve().parents[1]


def test_emitted_vulkan_shaders_pass_layout_and_webgpu_portability_checks() -> None:
    target = resolve_targets("vulkan:spirv")[0]
    for fname in ("swiglu.zero", "softmax_vec4.zero", "add_rms.zero"):
        mod = parse_zero_file(ROOT / "kernels" / fname)
        res = verify_module(mod, [target])
        assert res["passed"] is True
        glsl = emit_vulkan_source(mod.kernels[0], target, verify_report=res["reports"][0])
        chk = inspect_vulkan_glsl_shader(glsl)
        assert chk["valid"] is True, f"{fname}: {chk}"
        assert chk["webgpu_min_limits_compatible"] is True
        assert len(chk["bindings"]) >= 2


def test_spirv_binary_header_validator_and_c_harness_present() -> None:
    valid_spv = struct.pack("<5I", SPIRV_MAGIC, 0x00010500, 0, 128, 0)
    ok = validate_spirv_binary(valid_spv)
    assert ok["valid"] is True
    assert ok["version"] == "1.5"

    bad = validate_spirv_binary(b"NOT_A_SPIRV_BINARY!!")
    assert bad["valid"] is False

    harness = ROOT / "benchmarks" / "vulkan_bench.c"
    assert harness.is_file()
    txt = harness.read_text(encoding="utf-8")
    assert "VK_API_VERSION_1_2" in txt
    assert "vkCreateShaderModule" in txt
