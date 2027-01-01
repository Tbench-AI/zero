# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Tests for `zero report` SHA-256 bound Z3 proof certificate & SMEM summary CLI."""

from __future__ import annotations

import json
from pathlib import Path

from tbench_zero.cli import main as zero_main
from tbench_zero.proof_report import build_proof_certificate_report, render_proof_report_markdown

ROOT = Path(__file__).resolve().parents[1]


def test_proof_certificate_report_markdown_and_json_across_all_targets(tmp_path: Path) -> None:
    k_path = ROOT / "kernels" / "softmax.zero"
    rep = build_proof_certificate_report(k_path, target_spec="all")
    assert rep["passed"] is True
    assert rep["targets_verified"] == 6
    assert len(rep["source_sha256"]) == 64

    md = render_proof_report_markdown(rep)
    assert "VERIFIED" in md
    assert "cuda:sm90" in md
    assert "hip:gfx942" in md

    out_json = tmp_path / "cert.json"
    assert zero_main(["report", str(k_path), "--target", "cpu:c11", "--format", "json", "--out", str(out_json)]) == 0
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["source_sha256"] == rep["source_sha256"]
