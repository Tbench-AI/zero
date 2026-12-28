# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Reproducible latency & roofline benchmark harness (`zero bench`).

Measures real execution latency and effective bandwidth/GFLOP/s on the local C11 backend
(and reports honest status if no local GPU compiler/device is present — never fabricates GPU timings).
"""

from __future__ import annotations

import ctypes
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from .frontend import parse_zero_file
from .interpreter import compile_and_load_c11, f32_to_bf16_u16, find_c_compiler, simulate_kernel, unload_c11_library
from .targets import resolve_targets
from .verify import verify_module


def _aligned_buf(ctype: Any, values: list[Any]) -> tuple[ctypes.Array, Any]:
    elem_sz = ctypes.sizeof(ctype)
    raw = (ctypes.c_ubyte * (len(values) * elem_sz + 16))()
    base = ctypes.addressof(raw)
    pad = (16 - (base % 16)) % 16
    ptr = ctypes.cast(base + pad, ctypes.POINTER(ctype))
    for i, v in enumerate(values):
        ptr[i] = v
    return raw, ptr


def benchmark_kernel_file(
    path: Path,
    *,
    warmup: int = 2,
    iters: int = 10,
    subgroup: int = 32,
) -> dict[str, Any]:
    """Verify and benchmark a `.zero` kernel locally with real measured wall-clock timings."""
    mod = parse_zero_file(path)
    target = resolve_targets("cpu:c11", cpu_subgroup=subgroup)[0]
    ver = verify_module(mod, [target])
    if not ver["passed"]:
        raise RuntimeError(f"Kernel `{path}` failed verification; refusing to benchmark.")

    k = mod.kernels[0]
    has_cc = find_c_compiler() is not None
    timings_ms: list[float] = []
    flops = 0
    bytes_moved = 0
    shape_desc = ""

    with tempfile.TemporaryDirectory(prefix="zero_bench_", ignore_cleanup_errors=True) as tmp:
        lib = compile_and_load_c11(k, target, Path(tmp)) if has_cc else None
        backend_used = f"native_c11 (subgroup={subgroup})" if lib is not None else f"python_sim (subgroup={subgroup})"

        if k.name in ("add_rms", "add_rms_bf16"):
            N, D, eps = 16, 1024, 1e-5
            shape_desc = f"N={N}, D={D}"
            flops = N * D * 6
            eb = 2 if k.name == "add_rms_bf16" else 4
            bytes_moved = (3 * N * D + D) * eb
            if lib is not None:
                fn = getattr(lib, f"zero_{k.name}_cpu")
                if k.name == "add_rms_bf16":
                    _rx, px = _aligned_buf(ctypes.c_uint16, [f32_to_bf16_u16(0.5)] * (N * D))
                    _rs, ps = _aligned_buf(ctypes.c_uint16, [f32_to_bf16_u16(0.25)] * (N * D))
                    _rw, pw = _aligned_buf(ctypes.c_uint16, [f32_to_bf16_u16(1.0)] * D)
                    _ry, py = _aligned_buf(ctypes.c_uint16, [0] * (N * D))
                else:
                    _rx, px = _aligned_buf(ctypes.c_float, [0.5] * (N * D))
                    _rs, ps = _aligned_buf(ctypes.c_float, [0.25] * (N * D))
                    _rw, pw = _aligned_buf(ctypes.c_float, [1.0] * D)
                    _ry, py = _aligned_buf(ctypes.c_float, [0.0] * (N * D))
                call = lambda: fn(N, D, eps, px, ps, pw, py)  # noqa: E731
            else:
                args = {
                    "N": N,
                    "D": D,
                    "eps": eps,
                    "x": [0.5] * (N * D),
                    "skip": [0.25] * (N * D),
                    "w": [1.0] * D,
                    "y": [0.0] * (N * D),
                }
                call = lambda: (simulate_kernel(k, args, subgroup_width=subgroup) or 0)  # noqa: E731
        elif k.name in ("gemm", "gemm_bf16"):
            M, N, K = 64, 64, 64
            shape_desc = f"M={M}, N={N}, K={K}"
            flops = 2 * M * N * K
            eb = 2 if k.name == "gemm_bf16" else 4
            bytes_moved = (M * K + K * N) * eb + (M * N) * 4
            if lib is not None:
                fn = getattr(lib, f"zero_{k.name}_cpu")
                if k.name == "gemm_bf16":
                    _ra, pa = _aligned_buf(ctypes.c_uint16, [f32_to_bf16_u16(0.5)] * (M * K))
                    _rb, pb = _aligned_buf(ctypes.c_uint16, [f32_to_bf16_u16(0.25)] * (K * N))
                else:
                    _ra, pa = _aligned_buf(ctypes.c_float, [0.5] * (M * K))
                    _rb, pb = _aligned_buf(ctypes.c_float, [0.25] * (K * N))
                _rc, pc = _aligned_buf(ctypes.c_float, [0.0] * (M * N))
                call = lambda: fn(M, N, K, pa, pb, pc)  # noqa: E731
            else:
                args = {"M": M, "N": N, "K": K, "A": [0.5] * (M * K), "B": [0.25] * (K * N), "C": [0.0] * (M * N)}
                call = lambda: (simulate_kernel(k, args, subgroup_width=subgroup) or 0)  # noqa: E731
        elif k.name in ("softmax", "log_softmax"):
            N, D = 16, 1024
            shape_desc = f"N={N}, D={D}"
            flops = N * D * 5
            bytes_moved = 2 * N * D * 4
            if lib is not None:
                fn = getattr(lib, f"zero_{k.name}_cpu")
                _rx, px = _aligned_buf(ctypes.c_float, [0.1 * ((i % 13) - 6) for i in range(N * D)])
                _ry, py = _aligned_buf(ctypes.c_float, [0.0] * (N * D))
                call = lambda: fn(N, D, px, py)  # noqa: E731
            else:
                x_key = "logits" if k.name == "log_softmax" else "x"
                y_key = "out" if k.name == "log_softmax" else "y"
                args = {"N": N, "D": D, x_key: [0.1] * (N * D), y_key: [0.0] * (N * D)}
                call = lambda: (simulate_kernel(k, args, subgroup_width=subgroup) or 0)  # noqa: E731
        elif k.name == "swiglu":
            N = 16384
            shape_desc = f"N={N}"
            flops = N * 5
            bytes_moved = 3 * N * 4
            if lib is not None:
                fn = getattr(lib, "zero_swiglu_cpu")
                _rg, pg = _aligned_buf(ctypes.c_float, [0.5] * N)
                _ru, pu = _aligned_buf(ctypes.c_float, [1.25] * N)
                _ro, po = _aligned_buf(ctypes.c_float, [0.0] * N)
                call = lambda: fn(N, pg, pu, po)  # noqa: E731
            else:
                args = {"N": N, "gate": [0.5] * N, "up": [1.25] * N, "out": [0.0] * N}
                call = lambda: (simulate_kernel(k, args, subgroup_width=subgroup) or 0)  # noqa: E731
        else:
            raise ValueError(f"No built-in benchmark workload defined for `{k.name}` yet.")

        try:
            for _ in range(warmup):
                rc = call()
                if rc != 0:
                    raise RuntimeError(f"Benchmark warmup failed with rc={rc}")
            for _ in range(iters):
                t0 = time.perf_counter()
                rc = call()
                dt = (time.perf_counter() - t0) * 1000.0
                if rc != 0:
                    raise RuntimeError(f"Benchmark run failed with rc={rc}")
                timings_ms.append(dt)
        finally:
            unload_c11_library(lib)

    med_ms = statistics.median(timings_ms)
    sec = max(med_ms / 1000.0, 1e-9)
    gflops = (flops / sec) / 1e9
    gb_s = (bytes_moved / sec) / 1e9
    return {
        "kernel": k.name,
        "backend": backend_used,
        "shape": shape_desc,
        "iters": iters,
        "median_ms": round(med_ms, 4),
        "min_ms": round(min(timings_ms), 4),
        "effective_gflops": round(gflops, 4),
        "effective_gb_s": round(gb_s, 4),
        "arithmetic_intensity_flop_per_byte": round(flops / max(1, bytes_moved), 3),
        "note": "Measured locally on CPU C11 simulator; measure GPU hardware separately with nvcc/hipcc on H100/B200/MI300X.",
    }
