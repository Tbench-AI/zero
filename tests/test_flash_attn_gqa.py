# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Verification and differential parity tests for Grouped-Query Attention (kernels/flash_attn_gqa.zero)."""

from __future__ import annotations

from pathlib import Path

from tbench_zero.cli import _run_differential_for_kernel
from tbench_zero.frontend import parse_zero_file
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

ROOT = Path(__file__).resolve().parents[1]


def test_flash_attn_gqa_verifies_across_all_six_targets() -> None:
    mod = parse_zero_file(ROOT / "kernels" / "flash_attn_gqa.zero")
    res = verify_module(mod, resolve_targets("all"))
    assert res["passed"] is True, res
    assert len(res["reports"]) == 6


def test_flash_attn_gqa_differential_parity_warp32_and_wave64() -> None:
    mod = parse_zero_file(ROOT / "kernels" / "flash_attn_gqa.zero")
    k = mod.kernels[0]
    for sg in (32, 64):
        ok, notes = _run_differential_for_kernel(k, backend="sim", subgroup_width=sg, seed=10)
        assert ok is True, f"sg={sg}: {notes}"
        assert any("PASS flash_attn_gqa" in n for n in notes)
