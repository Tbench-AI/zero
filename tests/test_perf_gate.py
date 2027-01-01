# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Tests for CI performance gate (`zero perf-gate`) parsing ptxas -v and AMDGPU resource stats."""

from __future__ import annotations

from pathlib import Path

from tbench_zero.cli import main as zero_main
from tbench_zero.perf_gate import evaluate_perf_gate, parse_amdgpu_stats, parse_ptxas_verbose


def test_ptxas_verbose_clean_passes_and_spills_fail(tmp_path: Path) -> None:
    clean_log = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'zero_softmax' for 'sm_90a'
ptxas info    : Function properties for zero_softmax
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, 32 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'zero_gemm_wgmma_64x128' for 'sm_90a'
ptxas info    : Function properties for zero_gemm_wgmma_64x128
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, 0 bytes smem, 408 bytes cmem[0]
"""
    stats = parse_ptxas_verbose(clean_log)
    assert len(stats) == 2
    assert stats[0].kernel == "zero_softmax"
    assert stats[0].registers == 38
    assert stats[0].smem_bytes == 32
    assert stats[0].total_spill_bytes == 0

    rep = evaluate_perf_gate(stats, max_spill_bytes=0)
    assert rep["passed"] is True
    assert "| `zero_softmax` |" in rep["markdown_summary"]

    # CLI end-to-end with --summary-out ($GITHUB_STEP_SUMMARY)
    log_p = tmp_path / "ptxas_clean.log"
    sum_p = tmp_path / "step_summary.md"
    log_p.write_text(clean_log, encoding="utf-8")
    assert zero_main(["perf-gate", str(log_p), "--summary-out", str(sum_p)]) == 0
    assert "zero_gemm_wgmma_64x128" in sum_p.read_text(encoding="utf-8")

    spilled_log = """
ptxas info    : Compiling entry function 'zero_flash_attn_v2' for 'sm_90'
ptxas info    : Function properties for zero_flash_attn_v2
    64 bytes stack frame, 48 bytes spill stores, 48 bytes spill loads
ptxas info    : Used 168 registers, 4096 bytes smem, 400 bytes cmem[0]
"""
    bad_p = tmp_path / "ptxas_spill.log"
    bad_p.write_text(spilled_log, encoding="utf-8")
    assert zero_main(["perf-gate", str(bad_p)]) == 1


def test_amdgpu_vgpr_sgpr_lds_and_scratch_spill_gate() -> None:
    clean_amd_yaml = """
amdhsa.kernels:
  - .name:           zero_add_rms
    .vgpr_count:     42
    .sgpr_count:     36
    .group_segment_fixed_size: 16
    .private_segment_fixed_size: 0
"""
    stats = parse_amdgpu_stats(clean_amd_yaml)
    assert len(stats) == 1
    assert stats[0].registers == 42
    assert stats[0].sgprs == 36
    assert stats[0].smem_bytes == 16
    assert evaluate_perf_gate(stats)["passed"] is True

    spilled_amd_yaml = """
amdhsa.kernels:
  - .name:           zero_heavy_gemm
    .vgpr_count:     256
    .sgpr_count:     88
    .group_segment_fixed_size: 24576
    .private_segment_fixed_size: 128
    .vgpr_spill_count: 16
"""
    bad_stats = parse_amdgpu_stats(spilled_amd_yaml)
    bad_rep = evaluate_perf_gate(bad_stats)
    assert bad_rep["passed"] is False
    assert bad_rep["violations"][0]["code"] == "REGISTER_SPILL"
