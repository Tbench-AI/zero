# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Unit tests for benchmarks/gpu_roofline_bench.py roofline math and summary formatting."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_bench_mod():
    spec = importlib.util.spec_from_file_location("_gpu_roofline_bench", ROOT / "benchmarks" / "gpu_roofline_bench.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_roofline_bandwidth_flops_and_summary_metrics() -> None:
    mod = _load_bench_mod()
    # 4096x4096 f32 add_rms -> (3*4096*4096 + 4096) * 4 B = 201,342,976 B
    b = mod.compute_add_rms_bytes(4096, 4096, elem_bytes=4)
    assert b == (3 * 4096 * 4096 + 4096) * 4
    row_rms = mod.summarize_benchmark_row(
        kernel="add_rms",
        shape="4096x4096",
        zero_ms=0.08,
        baseline_ms=0.12,
        max_abs_err=2.5e-6,
        total_bytes=b,
    )
    assert row_rms["parity_ok"] is True
    assert row_rms["speedup_vs_baseline"] == 1.5
    assert row_rms["zero_gbps"] > 2000.0

    flops = mod.compute_gemm_flops(2048, 2048, 2048)
    assert flops == 2 * 2048**3
    row_gemm = mod.summarize_benchmark_row(
        kernel="gemm",
        shape="2048x2048x2048",
        zero_ms=0.06,
        baseline_ms=0.04,
        max_abs_err=1.9e-5,
        total_flops=flops,
    )
    assert row_gemm["parity_ok"] is True
    assert row_gemm["zero_tflops"] > 250.0
