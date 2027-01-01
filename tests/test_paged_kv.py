# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Verification, negative counterexample, and differential parity tests for Paged KV-Cache kernels."""

from __future__ import annotations

from pathlib import Path

from tbench_zero.cli import _run_differential_for_kernel
from tbench_zero.frontend import parse_zero_file
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

ROOT = Path(__file__).resolve().parents[1]


def test_paged_kv_append_f32_and_bf16_verify_all_six_targets() -> None:
    targets = resolve_targets("all")
    for fname in ("paged_kv_append.zero", "paged_kv_append_bf16.zero"):
        mod = parse_zero_file(ROOT / "kernels" / fname)
        res = verify_module(mod, targets)
        assert res["passed"] is True, f"{fname} failed: {res}"
        assert len(res["reports"]) == 6


def test_unsafe_kv_page_rejected_by_z3_with_counterexample() -> None:
    mod = parse_zero_file(ROOT / "examples" / "unsafe_kv_page.zero")
    res = verify_module(mod, resolve_targets("cpu:c11"))
    assert res["passed"] is False
    codes = {d["code"] for rep in res["reports"] for d in rep.get("diagnostics", [])}
    assert codes & {"Z1001", "Z1202"}


def test_paged_kv_append_differential_parity_warp32_and_wave64() -> None:
    for fname in ("paged_kv_append.zero", "paged_kv_append_bf16.zero"):
        mod = parse_zero_file(ROOT / "kernels" / fname)
        k = mod.kernels[0]
        for sg in (32, 64):
            ok, notes = _run_differential_for_kernel(k, backend="sim", subgroup_width=sg, seed=13)
            assert ok is True, f"{fname} sg={sg} failed: {notes}"
            assert any("PASS paged_kv_append" in n for n in notes)
