# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Reproducible H100 / B200 / MI300X runtime benchmark harness for Zero-emitted .cu / .hip kernels.

Compares Zero-emitted `add_rms` and `gemm` / `gemm_wgmma_64x128` against PyTorch baselines on
physical NVIDIA CUDA or AMD ROCm GPUs with full-matrix numerical parity verification BEFORE
reporting timings, plus analytical roofline metrics (TFLOPS & HBM GB/s).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def compute_add_rms_bytes(n_rows: int, dim: int, elem_bytes: int = 4) -> int:
    """Total DRAM traffic for fused Add+RMSNorm: read x, skip, w + write y."""
    return (3 * n_rows * dim + dim) * elem_bytes


def compute_gemm_flops(m: int, n: int, k: int) -> int:
    """Exact multiply-add FLOP count for M x K by K x N GEMM."""
    return 2 * m * n * k


def compute_bandwidth_gbps(total_bytes: int, elapsed_ms: float) -> float:
    if elapsed_ms <= 0.0:
        raise ValueError("elapsed_ms must be > 0")
    return round((total_bytes / (elapsed_ms * 1e-3)) / 1e9, 3)


def compute_tflops(total_flops: int, elapsed_ms: float) -> float:
    if elapsed_ms <= 0.0:
        raise ValueError("elapsed_ms must be > 0")
    return round((total_flops / (elapsed_ms * 1e-3)) / 1e12, 3)


def summarize_benchmark_row(
    *,
    kernel: str,
    shape: str,
    zero_ms: float,
    baseline_ms: float,
    max_abs_err: float,
    total_bytes: int | None = None,
    total_flops: int | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kernel": kernel,
        "shape": shape,
        "zero_ms": round(zero_ms, 5),
        "baseline_ms": round(baseline_ms, 5),
        "speedup_vs_baseline": round(baseline_ms / zero_ms, 3) if zero_ms > 0.0 else 0.0,
        "max_abs_err": float(f"{max_abs_err:.3e}"),
        "parity_ok": math.isfinite(max_abs_err) and max_abs_err < 1e-2,
    }
    if total_bytes is not None:
        row["zero_gbps"] = compute_bandwidth_gbps(total_bytes, zero_ms)
        row["baseline_gbps"] = compute_bandwidth_gbps(total_bytes, baseline_ms)
    if total_flops is not None:
        row["zero_tflops"] = compute_tflops(total_flops, zero_ms)
        row["baseline_tflops"] = compute_tflops(total_flops, baseline_ms)
    return row


def run_live_gpu_benchmarks(*, warmup: int = 10, iters: int = 50) -> dict[str, Any]:
    """Execute live CUDA/ROCm benchmarks comparing Zero `load_torch_op` vs PyTorch eager."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch with CUDA/ROCm is required for live GPU benchmarking.") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("No live CUDA or ROCm GPU detected (torch.cuda.is_available() == False).")

    from tbench_zero.torch_ops import load_torch_op

    root = Path(__file__).resolve().parents[1]
    device_name = torch.cuda.get_device_name(0)
    is_rocm = getattr(torch.version, "hip", None) is not None
    backend = "rocm-hip" if is_rocm else "nvidia-cuda"

    def _time_cuda(fn: Any) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end)) / float(iters)

    rows: list[dict[str, Any]] = []

    # 1. Fused Add + RMSNorm (4096 x 4096, f32)
    n_rows, dim, eps = 4096, 4096, 1e-5
    x = torch.randn((n_rows, dim), device="cuda", dtype=torch.float32)
    skip = torch.randn((n_rows, dim), device="cuda", dtype=torch.float32)
    w = torch.randn((dim,), device="cuda", dtype=torch.float32)
    op_add_rms = load_torch_op(root / "kernels" / "add_rms.zero", device="cuda")

    def _pt_add_rms() -> Any:
        u = x + skip
        return u * torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps) * w

    out_zero = op_add_rms(x, skip, w, eps)
    out_ref = _pt_add_rms()
    err_rms = float((out_zero - out_ref).abs().max().item())
    rows.append(
        summarize_benchmark_row(
            kernel="add_rms",
            shape=f"{n_rows}x{dim}",
            zero_ms=_time_cuda(lambda: op_add_rms(x, skip, w, eps)),
            baseline_ms=_time_cuda(_pt_add_rms),
            max_abs_err=err_rms,
            total_bytes=compute_add_rms_bytes(n_rows, dim, elem_bytes=4),
        )
    )

    # 2. GEMM (1024 x 1024 x 1024, f32)
    m, n, k = 1024, 1024, 1024
    a = torch.randn((m, k), device="cuda", dtype=torch.float32)
    b = torch.randn((k, n), device="cuda", dtype=torch.float32)
    op_gemm = load_torch_op(root / "kernels" / "gemm.zero", device="cuda")
    c_zero = op_gemm(a, b)
    c_ref = torch.matmul(a, b)
    err_gemm = float((c_zero - c_ref).abs().max().item())
    rows.append(
        summarize_benchmark_row(
            kernel="gemm",
            shape=f"{m}x{n}x{k}",
            zero_ms=_time_cuda(lambda: op_gemm(a, b)),
            baseline_ms=_time_cuda(lambda: torch.matmul(a, b)),
            max_abs_err=err_gemm,
            total_flops=compute_gemm_flops(m, n, k),
        )
    )

    return {"device": device_name, "backend": backend, "warmup": warmup, "iters": iters, "results": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live NVIDIA CUDA / AMD ROCm benchmark harness for Tbench Zero kernels.")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="", help="Optional JSON output file path.")
    args = ap.parse_args(argv)
    report = run_live_gpu_benchmarks(warmup=args.warmup, iters=args.iters)
    payload = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
