# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Command-line interface for Tbench Zero (`zero`)."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .autodiff import synthesize_backward_kernel
from .autotune import autotune_tiles
from .bench import benchmark_kernel_file
from .quant import verify_quant_contract
from .bindings import generate_bindings
from .codegen import (
    emit_abi_manifest,
    emit_c11_header,
    emit_c11_source,
    emit_gpu_source,
    emit_metal_source,
    emit_vulkan_source,
)
from .diagnostics import ZeroError, format_diagnostic
from .dist import DeviceSpec, format_fleet_plan_json, plan_heterogeneous_fleet
from .eval_sdk import evaluate_candidate_file, format_eval_json
from .frontend import parse_zero_file
from .interpreter import (
    bf16_u16_to_f32,
    compile_and_load_c11,
    f32_to_bf16_u16,
    find_c_compiler,
    simulate_kernel,
    unload_c11_library,
)
from .ir import KernelIR, pretty_print_kernel
from .lsp import run_lsp_server
from .perf_gate import evaluate_perf_gate, parse_compiler_resource_log
from .pkg import init_package, install_bundle, list_installed_packages, pack_bundle, verify_bundle
from .proof_report import build_proof_certificate_report, render_proof_report_markdown
from .targets import resolve_targets
from .verify import verify_module


def _strip_internal(rep: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rep.items() if not k.startswith("_")}


def _cmd_inspect(args: argparse.Namespace) -> int:
    mod = parse_zero_file(Path(args.path))
    for k in mod.kernels:
        sys.stdout.write(pretty_print_kernel(k) + "\n")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    mod = parse_zero_file(Path(args.path))
    targets = resolve_targets(args.target, cpu_subgroup=args.cpu_subgroup)
    res = verify_module(mod, targets, timeout_ms=args.timeout_ms)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if args.dump_smt:
        smt_dir = Path(args.dump_smt)
        smt_dir.mkdir(parents=True, exist_ok=True)
        for rep in res["reports"]:
            safe_t = rep["target"].replace(":", "_")
            for qname, smt2 in rep.get("_smt_queries", {}).items():
                (smt_dir / f"{rep['kernel']}.{safe_t}.{qname}.smt2").write_text(smt2, encoding="utf-8")

    public = {
        "schema": res["schema"],
        "source": res["source"],
        "status": res["status"],
        "passed": res["passed"],
        "verify_ms": elapsed_ms,
        "reports": [_strip_internal(r) for r in res["reports"]],
    }

    if args.format == "json" or getattr(args, "json", False):
        text = json.dumps(public, indent=2) + "\n"
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    else:
        out_lines: list[str] = []
        for rep in res["reports"]:
            tag = rep["status"]
            sh = rep["resources"]
            out_lines.append(
                f"ZERO  {rep['kernel']} [{rep['target']}] -> {tag} "
                f"(block={sh['block_threads']}, subgroup={sh['subgroup_width']}, "
                f"smem={sh['total_shared_bytes']}/{sh['shared_limit_bytes']} B, solver={rep['solver']})"
            )
            for diag in rep.get("_diagnostic_objects", []):
                out_lines.append("")
                out_lines.append(format_diagnostic(diag, mod.source_text))
        rendered = "\n".join(out_lines) + "\n"
        if args.out:
            Path(args.out).write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)

    return 0 if res["passed"] else 1


def _cmd_build(args: argparse.Namespace) -> int:
    mod = parse_zero_file(Path(args.path))
    targets = resolve_targets(args.target, cpu_subgroup=args.cpu_subgroup)
    res = verify_module(mod, targets, timeout_ms=args.timeout_ms)
    if not res["passed"]:
        for rep in res["reports"]:
            for diag in rep.get("_diagnostic_objects", []):
                sys.stderr.write(format_diagnostic(diag, mod.source_text) + "\n\n")
        sys.stderr.write("FAILED: formal verification did not pass; no artifacts emitted.\n")
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    proofs_dir = out_dir / "proofs"
    proofs_dir.mkdir(parents=True, exist_ok=True)

    rep_by_kt = {(r["kernel"], r["target"]): r for r in res["reports"]}
    emitted_files: list[str] = []

    for k in mod.kernels:
        abi_path = out_dir / f"{k.name}.abi.json"
        abi_path.write_text(json.dumps(emit_abi_manifest(k, targets), indent=2) + "\n", encoding="utf-8")
        emitted_files.append(str(abi_path))

        k_reports = [_strip_internal(rep_by_kt[(k.name, t.id)]) for t in targets]
        ver_path = out_dir / f"{k.name}.verify.json"
        ver_path.write_text(json.dumps({"reports": k_reports}, indent=2) + "\n", encoding="utf-8")
        emitted_files.append(str(ver_path))

        for t in targets:
            rep = rep_by_kt[(k.name, t.id)]
            safe_t = t.id.replace(":", "_")
            for qname, smt2 in rep.get("_smt_queries", {}).items():
                (proofs_dir / f"{k.name}.{safe_t}.{qname}.smt2").write_text(smt2, encoding="utf-8")

            if t.backend in ("cuda", "hip"):
                src = emit_gpu_source(k, t, verify_report=rep)
                dest = out_dir / f"{k.name}{t.file_suffix}"
                dest.write_text(src, encoding="utf-8")
                emitted_files.append(str(dest))
            elif t.backend == "metal":
                src = emit_metal_source(k, t, verify_report=rep)
                dest = out_dir / f"{k.name}{t.file_suffix}"
                dest.write_text(src, encoding="utf-8")
                emitted_files.append(str(dest))
            elif t.backend == "vulkan":
                src = emit_vulkan_source(k, t, verify_report=rep)
                dest = out_dir / f"{k.name}{t.file_suffix}"
                dest.write_text(src, encoding="utf-8")
                emitted_files.append(str(dest))
            elif t.backend == "cpu":
                h_path = out_dir / f"{k.name}.h"
                c_path = out_dir / f"{k.name}.c"
                h_path.write_text(emit_c11_header(k), encoding="utf-8")
                c_path.write_text(emit_c11_source(k, t, verify_report=rep), encoding="utf-8")
                emitted_files.extend([str(h_path), str(c_path)])
                if args.compile:
                    lib_built = compile_and_load_c11(k, t, out_dir, verify_report=rep)
                    unload_c11_library(lib_built)

    sys.stdout.write(f"ZERO  Verified and built {len(emitted_files)} artifact(s) -> {out_dir}\n")
    for f in emitted_files:
        sys.stdout.write(f"  {f}\n")
    return 0


def _ref_add_rms(x: list[float], skip: list[float], w: list[float], N: int, D: int, eps: float) -> list[float]:
    out = [0.0] * (N * D)
    for r in range(N):
        base = r * D
        u = [float(x[base + j]) + float(skip[base + j]) for j in range(D)]
        ms = sum(v * v for v in u) / float(D)
        inv = 1.0 / math.sqrt(ms + float(eps))
        for j in range(D):
            out[base + j] = u[j] * inv * float(w[j])
    return out


def _ref_gemm(A: list[float], B: list[float], M: int, N: int, K: int) -> list[float]:
    C = [0.0] * (M * N)
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                acc += float(A[i * K + k]) * float(B[k * N + j])
            C[i * N + j] = acc
    return C


def _ref_softmax(x: list[float], N: int, D: int) -> list[float]:
    out = [0.0] * (N * D)
    for r in range(N):
        row = x[r * D : (r + 1) * D]
        m = max(row)
        exps = [math.exp(v - m) for v in row]
        s = sum(exps)
        for j in range(D):
            out[r * D + j] = exps[j] / s
    return out


def _ref_log_softmax(x: list[float], N: int, D: int) -> list[float]:
    out = [0.0] * (N * D)
    for r in range(N):
        row = x[r * D : (r + 1) * D]
        m = max(row)
        lse = m + math.log(sum(math.exp(v - m) for v in row))
        for j in range(D):
            out[r * D + j] = row[j] - lse
    return out


def _run_differential_for_kernel(
    k: KernelIR,
    *,
    backend: str,
    subgroup_width: int,
    seed: int,
) -> tuple[bool, list[str]]:
    rng = random.Random(seed)
    notes: list[str] = []
    use_c11 = backend == "cpu" or (backend == "auto" and find_c_compiler() is not None)
    cpu_target = resolve_targets("cpu:c11", cpu_subgroup=subgroup_width)[0]

    lib = None
    tmp_ctx = None
    if use_c11:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="zero_c11_", ignore_cleanup_errors=True)
        lib = compile_and_load_c11(k, cpu_target, Path(tmp_ctx.name))
        notes.append(f"backend=c11 (native compiled, subgroup={subgroup_width})")
    else:
        notes.append(f"backend=sim (phase-based Python binary32 simulator, subgroup={subgroup_width})")

    try:
        if k.name == "l2_norm":
            shapes = [(1, 1024), (2, 2048)]
            worst = 0.0
            for N, D in shapes:
                x = [rng.uniform(-2.0, 2.0) for _ in range(N * D)]
                y = [0.0] * (N * D)
                eps = 1e-6
                if lib is not None:
                    fn = getattr(lib, "zero_l2_norm_cpu")
                    cx = (ctypes.c_float * len(x))(*x)
                    cy = (ctypes.c_float * len(y))()
                    rc = fn(N, D, eps, cx, cy)
                    if rc != 0:
                        return False, notes + [f"FAIL l2_norm ({N},{D}) rc={rc}"]
                    y = list(cy)
                else:
                    simulate_kernel(k, {"N": N, "D": D, "eps": eps, "x": x, "y": y}, subgroup_width=subgroup_width)
                ref = [0.0] * (N * D)
                for r in range(N):
                    row = x[r * D : (r + 1) * D]
                    inv = 1.0 / math.sqrt(sum(v * v for v in row) + eps)
                    for j in range(D):
                        ref[r * D + j] = row[j] * inv
                err = max(abs(a - b) for a, b in zip(y, ref, strict=True))
                worst = max(worst, err)
                if err > 1e-5 or any(not math.isfinite(a) for a in y):
                    return False, notes + [f"FAIL l2_norm ({N},{D}) max_abs_err={err:.3e}"]
            notes.append(f"PASS l2_norm ({len(shapes)} shapes, max_abs_err={worst:.3e})")
            return True, notes

        if k.name == "rms_norm":
            shapes = [(1, 1024), (2, 1024), (3, 2048)]
            worst = 0.0
            for N, D in shapes:
                x = [rng.uniform(-2.0, 2.0) for _ in range(N * D)]
                w = [rng.uniform(-1.5, 1.5) for _ in range(D)]
                y = [0.0] * (N * D)
                eps = 1e-5
                if lib is not None:
                    fn = getattr(lib, "zero_rms_norm_cpu")
                    cx = (ctypes.c_float * len(x))(*x)
                    cw = (ctypes.c_float * len(w))(*w)
                    cy = (ctypes.c_float * len(y))()
                    rc = fn(N, D, eps, cx, cw, cy)
                    if rc != 0:
                        return False, notes + [f"FAIL rms_norm ({N},{D}) rc={rc}"]
                    y = list(cy)
                else:
                    simulate_kernel(k, {"N": N, "D": D, "eps": eps, "x": x, "w": w, "y": y}, subgroup_width=subgroup_width)
                ref = _ref_add_rms(x, [0.0] * (N * D), w, N, D, eps)
                err = max(abs(a - b) for a, b in zip(y, ref, strict=True))
                worst = max(worst, err)
                if err > 1e-5 or any(not math.isfinite(a) for a in y):
                    return False, notes + [f"FAIL rms_norm ({N},{D}) max_abs_err={err:.3e}"]
            notes.append(f"PASS rms_norm ({len(shapes)} shapes, max_abs_err={worst:.3e})")
            return True, notes

        if k.name == "kl_div":
            N, D, eps = 2, 1024, 1e-6
            p_raw = [rng.uniform(0.01, 1.0) for _ in range(N * D)]
            q_raw = [rng.uniform(0.01, 1.0) for _ in range(N * D)]
            for r in range(N):
                sp = sum(p_raw[r * D : (r + 1) * D])
                sq = sum(q_raw[r * D : (r + 1) * D])
                for j in range(D):
                    p_raw[r * D + j] /= sp
                    q_raw[r * D + j] /= sq
            out = [0.0] * N
            if lib is not None:
                fn = getattr(lib, "zero_kl_div_cpu")
                cp = (ctypes.c_float * len(p_raw))(*p_raw)
                cq = (ctypes.c_float * len(q_raw))(*q_raw)
                co = (ctypes.c_float * N)()
                rc = fn(N, D, eps, cp, cq, co)
                if rc != 0:
                    return False, notes + [f"FAIL kl_div rc={rc}"]
                out = list(co)
            else:
                simulate_kernel(k, {"N": N, "D": D, "eps": eps, "p": p_raw, "q": q_raw, "out": out}, subgroup_width=subgroup_width)
            ref = []
            for r in range(N):
                s = 0.0
                for j in range(D):
                    pv = max(p_raw[r * D + j], 0.0) + eps
                    qv = max(q_raw[r * D + j], 0.0) + eps
                    s += pv * (math.log(pv) - math.log(qv))
                ref.append(s)
            err = max(abs(a - b) for a, b in zip(out, ref, strict=True))
            if err > 1e-4 or any(not math.isfinite(a) for a in out):
                return False, notes + [f"FAIL kl_div max_abs_err={err:.3e}"]
            notes.append(f"PASS kl_div (N={N}, D={D}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "add_rms":
            shapes = [(1, 1024), (2, 1024), (3, 2048)]
            worst = 0.0
            for N, D in shapes:
                x = [rng.uniform(-2.0, 2.0) for _ in range(N * D)]
                skip = [rng.uniform(-2.0, 2.0) for _ in range(N * D)]
                w = [rng.uniform(-1.5, 1.5) for _ in range(D)]
                y = [0.0] * (N * D)
                eps = 1e-5
                if lib is not None:
                    fn = getattr(lib, "zero_add_rms_cpu")
                    cx = (ctypes.c_float * len(x))(*x)
                    cs = (ctypes.c_float * len(skip))(*skip)
                    cw = (ctypes.c_float * len(w))(*w)
                    cy = (ctypes.c_float * len(y))()
                    rc = fn(N, D, eps, cx, cs, cw, cy)
                    if rc != 0:
                        return False, notes + [f"FAIL add_rms ({N},{D}) rc={rc}"]
                    y = list(cy)
                else:
                    simulate_kernel(k, {"N": N, "D": D, "eps": eps, "x": x, "skip": skip, "w": w, "y": y}, subgroup_width=subgroup_width)
                ref = _ref_add_rms(x, skip, w, N, D, eps)
                err = max(abs(a - b) for a, b in zip(y, ref, strict=True))
                worst = max(worst, err)
                if err > 1e-5 or any(not math.isfinite(a) for a in y):
                    return False, notes + [f"FAIL add_rms ({N},{D}) max_abs_err={err:.3e}"]
            notes.append(f"PASS add_rms ({len(shapes)} shapes, max_abs_err={worst:.3e})")
            return True, notes

        if k.name == "rms_norm_bf16":
            N, D, eps = 2, 1024, 1e-5
            x_u16 = [f32_to_bf16_u16(rng.uniform(-2.0, 2.0)) for _ in range(N * D)]
            w_u16 = [f32_to_bf16_u16(rng.uniform(-1.5, 1.5)) for _ in range(D)]
            y_u16 = [0] * (N * D)
            if lib is not None:
                fn = getattr(lib, "zero_rms_norm_bf16_cpu")
                cx = (ctypes.c_uint16 * len(x_u16))(*x_u16)
                cw = (ctypes.c_uint16 * len(w_u16))(*w_u16)
                cy = (ctypes.c_uint16 * len(y_u16))()
                rc = fn(N, D, eps, cx, cw, cy)
                if rc != 0:
                    return False, notes + [f"FAIL rms_norm_bf16 rc={rc}"]
                y_f = [bf16_u16_to_f32(v) for v in cy]
            else:
                simulate_kernel(k, {"N": N, "D": D, "eps": eps, "x": x_u16, "w": w_u16, "y": y_u16}, subgroup_width=subgroup_width)
                y_f = [bf16_u16_to_f32(v) for v in y_u16]
            ref = _ref_add_rms(
                [bf16_u16_to_f32(v) for v in x_u16],
                [0.0] * (N * D),
                [bf16_u16_to_f32(v) for v in w_u16],
                N,
                D,
                eps,
            )
            err = max(abs(a - b) for a, b in zip(y_f, ref, strict=True))
            if err > 2.5e-2:
                return False, notes + [f"FAIL rms_norm_bf16 max_abs_err={err:.3e}"]
            notes.append(f"PASS rms_norm_bf16 (bf16 storage + f32 accum, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "add_rms_bf16":
            N, D, eps = 2, 1024, 1e-5
            x_u16 = [f32_to_bf16_u16(rng.uniform(-2.0, 2.0)) for _ in range(N * D)]
            s_u16 = [f32_to_bf16_u16(rng.uniform(-2.0, 2.0)) for _ in range(N * D)]
            w_u16 = [f32_to_bf16_u16(rng.uniform(-1.5, 1.5)) for _ in range(D)]
            y_u16 = [0] * (N * D)
            if lib is not None:
                fn = getattr(lib, "zero_add_rms_bf16_cpu")
                cx = (ctypes.c_uint16 * len(x_u16))(*x_u16)
                cs = (ctypes.c_uint16 * len(s_u16))(*s_u16)
                cw = (ctypes.c_uint16 * len(w_u16))(*w_u16)
                cy = (ctypes.c_uint16 * len(y_u16))()
                rc = fn(N, D, eps, cx, cs, cw, cy)
                if rc != 0:
                    return False, notes + [f"FAIL add_rms_bf16 rc={rc}"]
                y_f = [bf16_u16_to_f32(v) for v in cy]
            else:
                simulate_kernel(k, {"N": N, "D": D, "eps": eps, "x": x_u16, "skip": s_u16, "w": w_u16, "y": y_u16}, subgroup_width=subgroup_width)
                y_f = [bf16_u16_to_f32(v) for v in y_u16]
            ref = _ref_add_rms(
                [bf16_u16_to_f32(v) for v in x_u16],
                [bf16_u16_to_f32(v) for v in s_u16],
                [bf16_u16_to_f32(v) for v in w_u16],
                N,
                D,
                eps,
            )
            err = max(abs(a - b) for a, b in zip(y_f, ref, strict=True))
            if err > 2.5e-2:
                return False, notes + [f"FAIL add_rms_bf16 max_abs_err={err:.3e}"]
            notes.append(f"PASS add_rms_bf16 (bf16 storage + f32 accum, max_abs_err={err:.3e})")
            return True, notes

        if k.name in ("gemm", "gemm_bf16", "gemm_wmma"):
            shapes = [(16, 16, 16), (32, 48, 32)] if k.name == "gemm_wmma" else [(1, 1, 1), (17, 15, 33)]
            worst = 0.0
            is_bf16 = k.name in ("gemm_bf16", "gemm_wmma")
            for M, N, K in shapes:
                A_raw = [rng.uniform(-1.5, 1.5) for _ in range(M * K)]
                B_raw = [rng.uniform(-1.5, 1.5) for _ in range(K * N)]
                A_in = [f32_to_bf16_u16(v) for v in A_raw] if is_bf16 else A_raw
                B_in = [f32_to_bf16_u16(v) for v in B_raw] if is_bf16 else B_raw
                C = [0.0] * (M * N)
                if lib is not None:
                    fn = getattr(lib, f"zero_{k.name}_cpu")
                    ct = ctypes.c_uint16 if is_bf16 else ctypes.c_float
                    ca = (ct * len(A_in))(*A_in)
                    cb = (ct * len(B_in))(*B_in)
                    cc = (ctypes.c_float * len(C))()
                    rc = fn(M, N, K, ca, cb, cc)
                    if rc != 0:
                        return False, notes + [f"FAIL {k.name} ({M},{N},{K}) rc={rc}"]
                    C = list(cc)
                else:
                    simulate_kernel(k, {"M": M, "N": N, "K": K, "A": A_in, "B": B_in, "C": C}, subgroup_width=subgroup_width)
                ref = _ref_gemm(
                    [bf16_u16_to_f32(v) for v in A_in] if is_bf16 else A_raw,
                    [bf16_u16_to_f32(v) for v in B_in] if is_bf16 else B_raw,
                    M,
                    N,
                    K,
                )
                err = max(abs(a - b) for a, b in zip(C, ref, strict=True))
                worst = max(worst, err)
                if err > 1e-4 or any(not math.isfinite(a) for a in C):
                    return False, notes + [f"FAIL {k.name} ({M},{N},{K}) max_abs_err={err:.3e}"]
            notes.append(f"PASS {k.name} ({len(shapes)} shapes, max_abs_err={worst:.3e})")
            return True, notes

        if k.name in ("softmax", "softmax_vec4", "log_softmax"):
            N, D = 2, (1024 if k.name == "softmax_vec4" else 512)
            x = [rng.uniform(-4.0, 4.0) for _ in range(N * D)]
            y = [0.0] * (N * D)
            if lib is not None:
                fn = getattr(lib, f"zero_{k.name}_cpu")
                cx = (ctypes.c_float * len(x))(*x)
                cy = (ctypes.c_float * len(y))()
                rc = fn(N, D, cx, cy)
                if rc != 0:
                    return False, notes + [f"FAIL {k.name} rc={rc}"]
                y = list(cy)
            else:
                xk, yk = ("logits", "out") if k.name == "log_softmax" else ("x", "y")
                simulate_kernel(k, {"N": N, "D": D, xk: x, yk: y}, subgroup_width=subgroup_width)
            ref = _ref_softmax(x, N, D) if k.name in ("softmax", "softmax_vec4") else _ref_log_softmax(x, N, D)
            err = max(abs(a - b) for a, b in zip(y, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL {k.name} max_abs_err={err:.3e}"]
            notes.append(f"PASS {k.name} (N={N}, D={D}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "swiglu_bf16":
            N = 1024
            g_u16 = [f32_to_bf16_u16(rng.uniform(-4.0, 4.0)) for _ in range(N)]
            u_u16 = [f32_to_bf16_u16(rng.uniform(-3.0, 3.0)) for _ in range(N)]
            o_u16 = [0] * N
            if lib is not None:
                fn = getattr(lib, "zero_swiglu_bf16_cpu")
                cg, cu, co = (ctypes.c_uint16 * N)(*g_u16), (ctypes.c_uint16 * N)(*u_u16), (ctypes.c_uint16 * N)()
                rc = fn(N, cg, cu, co)
                if rc != 0:
                    return False, notes + [f"FAIL swiglu_bf16 rc={rc}"]
                o_f = [bf16_u16_to_f32(v) for v in co]
            else:
                simulate_kernel(k, {"N": N, "gate": g_u16, "up": u_u16, "out": o_u16}, subgroup_width=subgroup_width)
                o_f = [bf16_u16_to_f32(v) for v in o_u16]
            ref = [
                (bf16_u16_to_f32(gv) / (1.0 + math.exp(-bf16_u16_to_f32(gv)))) * bf16_u16_to_f32(uv)
                for gv, uv in zip(g_u16, u_u16, strict=True)
            ]
            err = max(abs(a - b) for a, b in zip(o_f, ref, strict=True))
            if err > 3.5e-2:
                return False, notes + [f"FAIL swiglu_bf16 max_abs_err={err:.3e}"]
            notes.append(f"PASS swiglu_bf16 (N={N}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "relu2_glu":
            N = 521
            g = [rng.uniform(-4.0, 4.0) for _ in range(N)]
            u = [rng.uniform(-3.0, 3.0) for _ in range(N)]
            o = [0.0] * N
            if lib is not None:
                fn = getattr(lib, "zero_relu2_glu_cpu")
                cg, cu, co = (ctypes.c_float * N)(*g), (ctypes.c_float * N)(*u), (ctypes.c_float * N)()
                rc = fn(N, cg, cu, co)
                if rc != 0:
                    return False, notes + [f"FAIL relu2_glu rc={rc}"]
                o = list(co)
            else:
                simulate_kernel(k, {"N": N, "gate": g, "up": u, "out": o}, subgroup_width=subgroup_width)
            ref = [(max(gv, 0.0) ** 2) * uv for gv, uv in zip(g, u, strict=True)]
            err = max(abs(a - b) for a, b in zip(o, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL relu2_glu max_abs_err={err:.3e}"]
            notes.append(f"PASS relu2_glu (N={N}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "silu":
            N = 517
            x = [rng.uniform(-4.0, 4.0) for _ in range(N)]
            o = [0.0] * N
            if lib is not None:
                fn = getattr(lib, "zero_silu_cpu")
                cx, co = (ctypes.c_float * N)(*x), (ctypes.c_float * N)()
                rc = fn(N, cx, co)
                if rc != 0:
                    return False, notes + [f"FAIL silu rc={rc}"]
                o = list(co)
            else:
                simulate_kernel(k, {"N": N, "x": x, "out": o}, subgroup_width=subgroup_width)
            ref = [v / (1.0 + math.exp(-v)) for v in x]
            err = max(abs(a - b) for a, b in zip(o, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL silu max_abs_err={err:.3e}"]
            notes.append(f"PASS silu (N={N}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "gelu_tanh":
            N = 519
            x = [rng.uniform(-4.0, 4.0) for _ in range(N)]
            o = [0.0] * N
            if lib is not None:
                fn = getattr(lib, "zero_gelu_tanh_cpu")
                cx, co = (ctypes.c_float * N)(*x), (ctypes.c_float * N)()
                rc = fn(N, cx, co)
                if rc != 0:
                    return False, notes + [f"FAIL gelu_tanh rc={rc}"]
                o = list(co)
            else:
                simulate_kernel(k, {"N": N, "x": x, "out": o}, subgroup_width=subgroup_width)
            ref = [0.5 * v * (1.0 + math.tanh(0.79788456 * (v + 0.044715 * v * v * v))) for v in x]
            err = max(abs(a - b) for a, b in zip(o, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL gelu_tanh max_abs_err={err:.3e}"]
            notes.append(f"PASS gelu_tanh (N={N}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "swiglu":
            N = 513
            g = [rng.uniform(-4.0, 4.0) for _ in range(N)]
            u = [rng.uniform(-3.0, 3.0) for _ in range(N)]
            o = [0.0] * N
            if lib is not None:
                fn = getattr(lib, "zero_swiglu_cpu")
                cg, cu, co = (ctypes.c_float * N)(*g), (ctypes.c_float * N)(*u), (ctypes.c_float * N)()
                rc = fn(N, cg, cu, co)
                if rc != 0:
                    return False, notes + [f"FAIL swiglu rc={rc}"]
                o = list(co)
            else:
                simulate_kernel(k, {"N": N, "gate": g, "up": u, "out": o}, subgroup_width=subgroup_width)
            ref = [(gv / (1.0 + math.exp(-gv))) * uv for gv, uv in zip(g, u, strict=True)]
            err = max(abs(a - b) for a, b in zip(o, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL swiglu max_abs_err={err:.3e}"]
            notes.append(f"PASS swiglu (N={N}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "rope":
            N, H = 3, 130
            xe = [rng.uniform(-2.0, 2.0) for _ in range(N * H)]
            xo = [rng.uniform(-2.0, 2.0) for _ in range(N * H)]
            ct = [math.cos(0.1 * i) for i in range(N * H)]
            st = [math.sin(0.1 * i) for i in range(N * H)]
            ye, yo = [0.0] * (N * H), [0.0] * (N * H)
            if lib is not None:
                fn = getattr(lib, "zero_rope_cpu")
                cye, cyo = (ctypes.c_float * (N * H))(), (ctypes.c_float * (N * H))()
                rc = fn(
                    N,
                    H,
                    (ctypes.c_float * (N * H))(*xe),
                    (ctypes.c_float * (N * H))(*xo),
                    (ctypes.c_float * (N * H))(*ct),
                    (ctypes.c_float * (N * H))(*st),
                    cye,
                    cyo,
                )
                if rc != 0:
                    return False, notes + [f"FAIL rope rc={rc}"]
                ye, yo = list(cye), list(cyo)
            else:
                simulate_kernel(
                    k,
                    {"N": N, "HALF_D": H, "x_even": xe, "x_odd": xo, "cos_t": ct, "sin_t": st, "y_even": ye, "y_odd": yo},
                    subgroup_width=subgroup_width,
                )
            ref_e = [a * c - b * s for a, b, c, s in zip(xe, xo, ct, st, strict=True)]
            ref_o = [a * s + b * c for a, b, c, s in zip(xe, xo, ct, st, strict=True)]
            err = max(max(abs(a - b) for a, b in zip(ye, ref_e, strict=True)), max(abs(a - b) for a, b in zip(yo, ref_o, strict=True)))
            if err > 1e-5:
                return False, notes + [f"FAIL rope max_abs_err={err:.3e}"]
            notes.append(f"PASS rope (N={N}, HALF_D={H}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "flash_attn_row":
            S, D = 8, 64
            scale = 1.0 / math.sqrt(D)
            Q = [rng.uniform(-1.0, 1.0) for _ in range(S * D)]
            K = [rng.uniform(-1.0, 1.0) for _ in range(S * D)]
            V = [rng.uniform(-1.0, 1.0) for _ in range(S * D)]
            O = [0.0] * (S * D)
            if lib is not None:
                fn = getattr(lib, "zero_flash_attn_row_cpu")
                co = (ctypes.c_float * (S * D))()
                rc = fn(
                    S,
                    scale,
                    (ctypes.c_float * (S * D))(*Q),
                    (ctypes.c_float * (S * D))(*K),
                    (ctypes.c_float * (S * D))(*V),
                    co,
                )
                if rc != 0:
                    return False, notes + [f"FAIL flash_attn_row rc={rc}"]
                O = list(co)
            else:
                simulate_kernel(k, {"S": S, "scale": scale, "Q": Q, "K": K, "V": V, "O": O}, subgroup_width=subgroup_width)
            ref = [0.0] * (S * D)
            for qi in range(S):
                scores = [sum(Q[qi * D + h] * K[kj * D + h] for h in range(D)) * scale for kj in range(S)]
                m = max(scores)
                ws = [math.exp(sc - m) for sc in scores]
                denom = sum(ws)
                for d in range(D):
                    ref[qi * D + d] = sum(ws[kj] * V[kj * D + d] for kj in range(S)) / denom
            err = max(abs(a - b) for a, b in zip(O, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL flash_attn_row max_abs_err={err:.3e}"]
            notes.append(f"PASS flash_attn_row (S={S}, D={D}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "flash_attn_v2":
            S, D = 12, 64
            scale = 1.0 / math.sqrt(D)
            Q = [rng.uniform(-1.0, 1.0) for _ in range(S * D)]
            K = [rng.uniform(-1.0, 1.0) for _ in range(S * D)]
            V = [rng.uniform(-1.0, 1.0) for _ in range(S * D)]
            O = [0.0] * (S * D)
            if lib is not None:
                fn = getattr(lib, "zero_flash_attn_v2_cpu")
                co = (ctypes.c_float * (S * D))()
                rc = fn(
                    S,
                    scale,
                    (ctypes.c_float * (S * D))(*Q),
                    (ctypes.c_float * (S * D))(*K),
                    (ctypes.c_float * (S * D))(*V),
                    co,
                )
                if rc != 0:
                    return False, notes + [f"FAIL flash_attn_v2 rc={rc}"]
                O = list(co)
            else:
                simulate_kernel(k, {"S": S, "scale": scale, "Q": Q, "K": K, "V": V, "O": O}, subgroup_width=subgroup_width)
            ref = [0.0] * (S * D)
            for qi in range(S):
                scores = [sum(Q[qi * D + h] * K[kj * D + h] for h in range(D)) * scale for kj in range(qi + 1)]
                m = max(scores)
                ws = [math.exp(sc - m) for sc in scores]
                denom = sum(ws)
                for d in range(D):
                    ref[qi * D + d] = sum(ws[kj] * V[kj * D + d] for kj in range(qi + 1)) / denom
            err = max(abs(a - b) for a, b in zip(O, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL flash_attn_v2 max_abs_err={err:.3e}"]
            notes.append(f"PASS flash_attn_v2 (causal online-softmax S={S}, D={D}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "adamw_step":
            N = 300
            lr, b1, b2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 0.01
            inv_bc1, inv_bc2 = 1.0 / (1.0 - b1), 1.0 / (1.0 - b2)
            p_in = [rng.uniform(-1.0, 1.0) for _ in range(N)]
            g = [rng.uniform(-0.5, 0.5) for _ in range(N)]
            m_in = [rng.uniform(-0.1, 0.1) for _ in range(N)]
            v_in = [rng.uniform(0.0, 0.1) for _ in range(N)]
            p_out, m_out, v_out = [0.0] * N, [0.0] * N, [0.0] * N
            if lib is not None:
                fn = getattr(lib, "zero_adamw_step_cpu")
                cp, cm, cv = (ctypes.c_float * N)(), (ctypes.c_float * N)(), (ctypes.c_float * N)()
                rc = fn(
                    N, lr, b1, b2, eps, wd, inv_bc1, inv_bc2,
                    (ctypes.c_float * N)(*p_in), (ctypes.c_float * N)(*g),
                    (ctypes.c_float * N)(*m_in), (ctypes.c_float * N)(*v_in),
                    cp, cm, cv,
                )
                if rc != 0:
                    return False, notes + [f"FAIL adamw_step rc={rc}"]
                p_out, m_out, v_out = list(cp), list(cm), list(cv)
            else:
                simulate_kernel(
                    k,
                    {
                        "N": N, "lr": lr, "beta1": b1, "beta2": b2, "eps": eps, "weight_decay": wd,
                        "inv_bc1": inv_bc1, "inv_bc2": inv_bc2,
                        "param_in": p_in, "grad": g, "m_in": m_in, "v_in": v_in,
                        "param_out": p_out, "m_out": m_out, "v_out": v_out,
                    },
                    subgroup_width=subgroup_width,
                )
            worst = 0.0
            for i in range(N):
                m_ref = b1 * m_in[i] + (1.0 - b1) * g[i]
                v_ref = b2 * v_in[i] + (1.0 - b2) * (g[i] * g[i])
                p_ref = p_in[i] * (1.0 - lr * wd) - lr * ((m_ref * inv_bc1) / (math.sqrt(v_ref * inv_bc2) + eps))
                worst = max(worst, abs(p_out[i] - p_ref), abs(m_out[i] - m_ref), abs(v_out[i] - v_ref))
            if worst > 1e-5:
                return False, notes + [f"FAIL adamw_step max_abs_err={worst:.3e}"]
            notes.append(f"PASS adamw_step (N={N}, max_abs_err={worst:.3e})")
            return True, notes

        if k.name == "geglu":
            N = 300
            gate = [rng.uniform(-4.0, 4.0) for _ in range(N)]
            up = [rng.uniform(-2.0, 2.0) for _ in range(N)]
            out = [0.0] * N
            if lib is not None:
                fn = getattr(lib, "zero_geglu_cpu")
                co = (ctypes.c_float * N)()
                rc = fn(N, (ctypes.c_float * N)(*gate), (ctypes.c_float * N)(*up), co)
                if rc != 0:
                    return False, notes + [f"FAIL geglu rc={rc}"]
                out = list(co)
            else:
                simulate_kernel(k, {"N": N, "gate": gate, "up": up, "out": out}, subgroup_width=subgroup_width)
            ref = [(g / (1.0 + math.exp(-1.702 * g))) * u for g, u in zip(gate, up, strict=True)]
            err = max(abs(a - b) for a, b in zip(out, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL geglu max_abs_err={err:.3e}"]
            notes.append(f"PASS geglu (N={N}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "layernorm":
            N, D, eps = 2, 256, 1e-5
            x = [rng.uniform(-2.0, 2.0) for _ in range(N * D)]
            w = [rng.uniform(0.5, 1.5) for _ in range(D)]
            bias = [rng.uniform(-0.5, 0.5) for _ in range(D)]
            y = [0.0] * (N * D)
            if lib is not None:
                fn = getattr(lib, "zero_layernorm_cpu")
                cy = (ctypes.c_float * (N * D))()
                rc = fn(
                    N,
                    D,
                    eps,
                    (ctypes.c_float * (N * D))(*x),
                    (ctypes.c_float * D)(*w),
                    (ctypes.c_float * D)(*bias),
                    cy,
                )
                if rc != 0:
                    return False, notes + [f"FAIL layernorm rc={rc}"]
                y = list(cy)
            else:
                simulate_kernel(k, {"N": N, "D": D, "eps": eps, "x": x, "w": w, "bias": bias, "y": y}, subgroup_width=subgroup_width)
            worst = 0.0
            for r in range(N):
                row = x[r * D : (r + 1) * D]
                mu = sum(row) / D
                var = sum((v - mu) ** 2 for v in row) / D
                inv = 1.0 / math.sqrt(var + eps)
                for j in range(D):
                    ref = ((row[j] - mu) * inv) * w[j] + bias[j]
                    worst = max(worst, abs(y[r * D + j] - ref))
            if worst > 1e-4:
                return False, notes + [f"FAIL layernorm max_abs_err={worst:.3e}"]
            notes.append(f"PASS layernorm (N={N}, D={D}, max_abs_err={worst:.3e})")
            return True, notes

        if k.name == "cross_entropy":
            N, D = 2, 256
            logits = [rng.uniform(-3.0, 3.0) for _ in range(N * D)]
            targets = [0.0] * (N * D)
            targets[0 * D + 7] = 1.0
            targets[1 * D + 131] = 1.0
            loss = [0.0] * N
            if lib is not None:
                fn = getattr(lib, "zero_cross_entropy_cpu")
                cl = (ctypes.c_float * N)()
                rc = fn(N, D, (ctypes.c_float * (N * D))(*logits), (ctypes.c_float * (N * D))(*targets), cl)
                if rc != 0:
                    return False, notes + [f"FAIL cross_entropy rc={rc}"]
                loss = list(cl)
            else:
                simulate_kernel(k, {"N": N, "D": D, "logits": logits, "targets": targets, "loss": loss}, subgroup_width=subgroup_width)
            worst = 0.0
            for r, tgt in ((0, 7), (1, 131)):
                row = logits[r * D : (r + 1) * D]
                m = max(row)
                lse = m + math.log(sum(math.exp(v - m) for v in row))
                worst = max(worst, abs(loss[r] - (-(row[tgt] - lse))))
            if worst > 1e-4:
                return False, notes + [f"FAIL cross_entropy max_abs_err={worst:.3e}"]
            notes.append(f"PASS cross_entropy (N={N}, D={D}, max_abs_err={worst:.3e})")
            return True, notes

        if k.name == "moe_topk_router":
            N, E, K, eps = 4, 8, 2, 1e-6
            logits = [rng.uniform(-4.0, 4.0) for _ in range(N * E)]
            expert_bias = [rng.uniform(-0.5, 0.5) for _ in range(E)]
            routing_weights = [0.0] * (N * E)
            dispatch_mask = [0.0] * (N * E)
            if lib is not None:
                fn = getattr(lib, "zero_moe_topk_router_cpu")
                cl = (ctypes.c_float * (N * E))(*logits)
                cb = (ctypes.c_float * E)(*expert_bias)
                cw = (ctypes.c_float * (N * E))()
                cm = (ctypes.c_float * (N * E))()
                rc = fn(N, E, K, eps, cl, cb, cw, cm)
                if rc != 0:
                    return False, notes + [f"FAIL moe_topk_router rc={rc}"]
                routing_weights = list(cw)
                dispatch_mask = list(cm)
            else:
                simulate_kernel(
                    k,
                    {
                        "N": N,
                        "E": E,
                        "K": K,
                        "eps": eps,
                        "logits": logits,
                        "expert_bias": expert_bias,
                        "routing_weights": routing_weights,
                        "dispatch_mask": dispatch_mask,
                    },
                    subgroup_width=subgroup_width,
                )
            ref_w = [0.0] * (N * E)
            ref_m = [0.0] * (N * E)
            for tok in range(N):
                scores = [logits[tok * E + j] + expert_bias[j] for j in range(E)]
                row_max = max(scores)
                ranked = sorted(range(E), key=lambda idx: (-scores[idx], idx))
                top_set = set(ranked[:K])
                raw = [math.exp(min(scores[j] - row_max, 0.0)) if j in top_set else 0.0 for j in range(E)]
                denom = sum(raw) + eps
                for j in range(E):
                    ref_w[tok * E + j] = raw[j] / denom
                    ref_m[tok * E + j] = 1.0 if j in top_set else 0.0
            err_w = max(abs(a - b) for a, b in zip(routing_weights, ref_w, strict=True))
            err_m = max(abs(a - b) for a, b in zip(dispatch_mask, ref_m, strict=True))
            worst = max(err_w, err_m)
            if worst > 1e-5:
                return False, notes + [f"FAIL moe_topk_router max_abs_err={worst:.3e}"]
            notes.append(f"PASS moe_topk_router (N={N}, E={E}, K={K}, max_abs_err={worst:.3e})")
            return True, notes

        if k.name == "rope_bf16":
            N, H = 3, 130
            xe_u16 = [f32_to_bf16_u16(rng.uniform(-2.0, 2.0)) for _ in range(N * H)]
            xo_u16 = [f32_to_bf16_u16(rng.uniform(-2.0, 2.0)) for _ in range(N * H)]
            ct = [math.cos(0.1 * i) for i in range(N * H)]
            st = [math.sin(0.1 * i) for i in range(N * H)]
            ye_u16, yo_u16 = [0] * (N * H), [0] * (N * H)
            if lib is not None:
                fn = getattr(lib, "zero_rope_bf16_cpu")
                cye, cyo = (ctypes.c_uint16 * (N * H))(), (ctypes.c_uint16 * (N * H))()
                rc = fn(
                    N, H,
                    (ctypes.c_uint16 * (N * H))(*xe_u16),
                    (ctypes.c_uint16 * (N * H))(*xo_u16),
                    (ctypes.c_float * (N * H))(*ct),
                    (ctypes.c_float * (N * H))(*st),
                    cye, cyo,
                )
                if rc != 0:
                    return False, notes + [f"FAIL rope_bf16 rc={rc}"]
                ye_u16, yo_u16 = list(cye), list(cyo)
            else:
                simulate_kernel(
                    k,
                    {"N": N, "HALF_D": H, "x_even": xe_u16, "x_odd": xo_u16, "cos_t": ct, "sin_t": st, "y_even": ye_u16, "y_odd": yo_u16},
                    subgroup_width=subgroup_width,
                )
            xe_f = [bf16_u16_to_f32(v) for v in xe_u16]
            xo_f = [bf16_u16_to_f32(v) for v in xo_u16]
            ye_f = [bf16_u16_to_f32(v) for v in ye_u16]
            yo_f = [bf16_u16_to_f32(v) for v in yo_u16]
            ref_e = [a * c - b * s for a, b, c, s in zip(xe_f, xo_f, ct, st, strict=True)]
            ref_o = [a * s + b * c for a, b, c, s in zip(xe_f, xo_f, ct, st, strict=True)]
            err = max(max(abs(a - b) for a, b in zip(ye_f, ref_e, strict=True)), max(abs(a - b) for a, b in zip(yo_f, ref_o, strict=True)))
            if err > 2.5e-2:
                return False, notes + [f"FAIL rope_bf16 max_abs_err={err:.3e}"]
            notes.append(f"PASS rope_bf16 (N={N}, HALF_D={H}, max_abs_err={err:.3e})")
            return True, notes

        if k.name == "qk_norm":
            N_ROWS, HEAD_DIM, eps = 4, 128, 1e-5
            q_in = [rng.uniform(-2.0, 2.0) for _ in range(N_ROWS * HEAD_DIM)]
            k_in = [rng.uniform(-2.0, 2.0) for _ in range(N_ROWS * HEAD_DIM)]
            w_q = [rng.uniform(-1.5, 1.5) for _ in range(HEAD_DIM)]
            w_k = [rng.uniform(-1.5, 1.5) for _ in range(HEAD_DIM)]
            q_out = [0.0] * (N_ROWS * HEAD_DIM)
            k_out = [0.0] * (N_ROWS * HEAD_DIM)
            if lib is not None:
                fn = getattr(lib, "zero_qk_norm_cpu")
                cqo = (ctypes.c_float * len(q_out))()
                cko = (ctypes.c_float * len(k_out))()
                rc = fn(
                    N_ROWS, HEAD_DIM, eps,
                    (ctypes.c_float * len(q_in))(*q_in),
                    (ctypes.c_float * len(k_in))(*k_in),
                    (ctypes.c_float * len(w_q))(*w_q),
                    (ctypes.c_float * len(w_k))(*w_k),
                    cqo, cko,
                )
                if rc != 0:
                    return False, notes + [f"FAIL qk_norm rc={rc}"]
                q_out, k_out = list(cqo), list(cko)
            else:
                simulate_kernel(
                    k,
                    {
                        "N_ROWS": N_ROWS, "HEAD_DIM": HEAD_DIM, "eps": eps,
                        "q_in": q_in, "k_in": k_in, "w_q": w_q, "w_k": w_k,
                        "q_out": q_out, "k_out": k_out,
                    },
                    subgroup_width=subgroup_width,
                )
            ref_q = [0.0] * (N_ROWS * HEAD_DIM)
            ref_k = [0.0] * (N_ROWS * HEAD_DIM)
            for r in range(N_ROWS):
                base = r * HEAD_DIM
                q_inv = 1.0 / math.sqrt(sum(v * v for v in q_in[base : base + HEAD_DIM]) / HEAD_DIM + eps)
                k_inv = 1.0 / math.sqrt(sum(v * v for v in k_in[base : base + HEAD_DIM]) / HEAD_DIM + eps)
                for j in range(HEAD_DIM):
                    ref_q[base + j] = (q_in[base + j] * q_inv) * w_q[j]
                    ref_k[base + j] = (k_in[base + j] * k_inv) * w_k[j]
            worst = max(
                max(abs(a - b) for a, b in zip(q_out, ref_q, strict=True)),
                max(abs(a - b) for a, b in zip(k_out, ref_k, strict=True)),
            )
            if worst > 1e-5:
                return False, notes + [f"FAIL qk_norm max_abs_err={worst:.3e}"]
            notes.append(f"PASS qk_norm (N_ROWS={N_ROWS}, HEAD_DIM={HEAD_DIM}, max_abs_err={worst:.3e})")
            return True, notes

        if k.name == "flash_attn_gqa":
            B, H_Q, H_KV, S, D = 2, 4, 2, 4, 64
            scale = 1.0 / math.sqrt(D)
            nq = B * H_Q * S * D
            nkv = B * H_KV * S * D
            Q = [rng.uniform(-1.0, 1.0) for _ in range(nq)]
            K = [rng.uniform(-1.0, 1.0) for _ in range(nkv)]
            V = [rng.uniform(-1.0, 1.0) for _ in range(nkv)]
            O = [0.0] * nq
            if lib is not None:
                fn = getattr(lib, "zero_flash_attn_gqa_cpu")
                co = (ctypes.c_float * nq)()
                rc = fn(
                    B, H_Q, H_KV, S, scale,
                    (ctypes.c_float * nq)(*Q),
                    (ctypes.c_float * nkv)(*K),
                    (ctypes.c_float * nkv)(*V),
                    co,
                )
                if rc != 0:
                    return False, notes + [f"FAIL flash_attn_gqa rc={rc}"]
                O = list(co)
            else:
                simulate_kernel(
                    k,
                    {"B": B, "H_Q": H_Q, "H_KV": H_KV, "S": S, "scale": scale, "Q": Q, "K": K, "V": V, "O": O},
                    subgroup_width=subgroup_width,
                )
            ref = [0.0] * nq
            g = H_Q // H_KV
            for b in range(B):
                for qh in range(H_Q):
                    kvh = qh // g
                    q_base = (b * H_Q + qh) * S * D
                    kv_base = (b * H_KV + kvh) * S * D
                    for qi in range(S):
                        scores = [
                            sum(Q[q_base + qi * D + d] * K[kv_base + kj * D + d] for d in range(D)) * scale
                            for kj in range(qi + 1)
                        ]
                        m = max(scores)
                        ws = [math.exp(sc - m) for sc in scores]
                        denom = sum(ws)
                        for d in range(D):
                            ref[q_base + qi * D + d] = sum(ws[kj] * V[kv_base + kj * D + d] for kj in range(qi + 1)) / denom
            err = max(abs(a - b) for a, b in zip(O, ref, strict=True))
            if err > 1e-5:
                return False, notes + [f"FAIL flash_attn_gqa max_abs_err={err:.3e}"]
            notes.append(f"PASS flash_attn_gqa (B={B}, H_Q={H_Q}, H_KV={H_KV}, S={S}, max_abs_err={err:.3e})")
            return True, notes

        if k.name in ("paged_kv_append", "paged_kv_append_bf16"):
            is_bf16 = k.name == "paged_kv_append_bf16"
            NUM_TOKENS, NUM_BLOCKS, PHYS_BLOCK_BASE, SLOT_OFFSET = 20, 4, 1, 5
            HEAD_DIM, BLOCK_SIZE = 64, 16
            BLOCK_STRIDE = BLOCK_SIZE * HEAD_DIM
            K_raw = [rng.uniform(-4.0, 4.0) for _ in range(NUM_TOKENS * HEAD_DIM)]
            V_raw = [rng.uniform(-4.0, 4.0) for _ in range(NUM_TOKENS * HEAD_DIM)]
            K_in = [f32_to_bf16_u16(v) for v in K_raw] if is_bf16 else K_raw
            V_in = [f32_to_bf16_u16(v) for v in V_raw] if is_bf16 else V_raw
            K_cache = [0 if is_bf16 else 0.0] * (NUM_BLOCKS * BLOCK_STRIDE)
            V_cache = [0 if is_bf16 else 0.0] * (NUM_BLOCKS * BLOCK_STRIDE)
            if lib is not None:
                fn = getattr(lib, f"zero_{k.name}_cpu")
                ct = ctypes.c_uint16 if is_bf16 else ctypes.c_float
                ck_in = (ct * len(K_in))(*K_in)
                cv_in = (ct * len(V_in))(*V_in)
                ck_out = (ct * len(K_cache))(*K_cache)
                cv_out = (ct * len(V_cache))(*V_cache)
                rc = fn(NUM_TOKENS, NUM_BLOCKS, PHYS_BLOCK_BASE, SLOT_OFFSET, ck_in, cv_in, ck_out, cv_out)
                if rc != 0:
                    return False, notes + [f"FAIL {k.name} rc={rc}"]
                K_cache = list(ck_out)
                V_cache = list(cv_out)
            else:
                simulate_kernel(
                    k,
                    {
                        "NUM_TOKENS": NUM_TOKENS,
                        "NUM_BLOCKS": NUM_BLOCKS,
                        "PHYS_BLOCK_BASE": PHYS_BLOCK_BASE,
                        "SLOT_OFFSET": SLOT_OFFSET,
                        "K_new": K_in,
                        "V_new": V_in,
                        "K_cache": K_cache,
                        "V_cache": V_cache,
                    },
                    subgroup_width=subgroup_width,
                )
            ref_k = [0.0] * (NUM_BLOCKS * BLOCK_STRIDE)
            ref_v = [0.0] * (NUM_BLOCKS * BLOCK_STRIDE)
            for tok in range(NUM_TOKENS):
                lin = SLOT_OFFSET + tok
                pb = PHYS_BLOCK_BASE + (lin // BLOCK_SIZE)
                sib = lin % BLOCK_SIZE
                for d in range(HEAD_DIM):
                    src = tok * HEAD_DIM + d
                    dst = pb * BLOCK_STRIDE + sib * HEAD_DIM + d
                    ref_k[dst] = bf16_u16_to_f32(K_in[src]) if is_bf16 else K_in[src]
                    ref_v[dst] = bf16_u16_to_f32(V_in[src]) if is_bf16 else V_in[src]
            got_k = [bf16_u16_to_f32(v) for v in K_cache] if is_bf16 else K_cache
            got_v = [bf16_u16_to_f32(v) for v in V_cache] if is_bf16 else V_cache
            worst = max(
                max(abs(a - b) for a, b in zip(got_k, ref_k, strict=True)),
                max(abs(a - b) for a, b in zip(got_v, ref_v, strict=True)),
            )
            tol = 2.5e-2 if is_bf16 else 1e-6
            if worst > tol:
                return False, notes + [f"FAIL {k.name} max_abs_err={worst:.3e}"]
            notes.append(f"PASS {k.name} (tokens={NUM_TOKENS}, blocks={NUM_BLOCKS}, max_abs_err={worst:.3e})")
            return True, notes

        notes.append(f"SKIP differential reference (no built-in oracle for `{k.name}`)")
        return True, notes
    finally:
        unload_c11_library(lib)
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _cmd_test(args: argparse.Namespace) -> int:
    mod = parse_zero_file(Path(args.path))
    targets = resolve_targets("cpu:c11", cpu_subgroup=args.cpu_subgroup)
    res = verify_module(mod, targets, timeout_ms=args.timeout_ms)
    if not res["passed"]:
        for rep in res["reports"]:
            for diag in rep.get("_diagnostic_objects", []):
                sys.stderr.write(format_diagnostic(diag, mod.source_text) + "\n\n")
        return 1

    all_ok = True
    for k in mod.kernels:
        ok, notes = _run_differential_for_kernel(
            k,
            backend=args.backend,
            subgroup_width=args.cpu_subgroup,
            seed=args.seed,
        )
        for n in notes:
            sys.stdout.write(f"ZERO  {n}\n")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


def _cmd_bind(args: argparse.Namespace) -> int:
    mod = parse_zero_file(Path(args.path))
    out_dir = Path(args.out)
    written: list[Path] = []
    for k in mod.kernels:
        written.extend(generate_bindings(k, args.lang, out_dir))
    sys.stdout.write(f"ZERO  Generated {len(written)} binding file(s) -> {out_dir}\n")
    for p in written:
        sys.stdout.write(f"  {p}\n")
    return 0


def _cmd_grad(args: argparse.Namespace) -> int:
    mod = parse_zero_file(Path(args.path))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts = [synthesize_backward_kernel(k, grad_bound=args.grad_bound) for k in mod.kernels]
    out_path.write_text("\n".join(parts), encoding="utf-8")
    sys.stdout.write(f"ZERO  Synthesized verified backward kernel -> {out_path}\n")
    if args.check:
        bwd_mod = parse_zero_file(out_path)
        targets = resolve_targets(args.target)
        res = verify_module(bwd_mod, targets, timeout_ms=args.timeout_ms)
        if not res["passed"]:
            for rep in res["reports"]:
                for diag in rep.get("_diagnostic_objects", []):
                    sys.stderr.write(format_diagnostic(diag, bwd_mod.source_text) + "\n\n")
            return 1
        sys.stdout.write(f"ZERO  Verified backward kernel across {len(targets)} target(s).\n")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.fleet).read_text(encoding="utf-8"))
    devices = [DeviceSpec(**d) for d in raw["devices"]]
    plan = plan_heterogeneous_fleet(
        devices,
        global_batch=args.global_batch,
        total_layers=args.layers,
        layer_vram_gb=args.layer_vram_gb,
        diloco_inner_steps=args.diloco_steps,
        transport=args.transport,
    )
    sys.stdout.write(format_fleet_plan_json(plan) + "\n")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    res = benchmark_kernel_file(Path(args.path), warmup=args.warmup, iters=args.iters, subgroup=args.cpu_subgroup)
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    res = evaluate_candidate_file(Path(args.path), target_spec=args.target, timeout_ms=args.timeout_ms)
    sys.stdout.write(format_eval_json(res) + "\n")
    return 0 if res["reward"] >= 1.0 else 1


def _cmd_report(args: argparse.Namespace) -> int:
    rep = build_proof_certificate_report(Path(args.path), target_spec=args.target, timeout_ms=args.timeout_ms)
    text = json.dumps(rep, indent=2) + "\n" if args.format == "json" else render_proof_report_markdown(rep)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0 if rep["passed"] else 1


def _cmd_perf_gate(args: argparse.Namespace) -> int:
    log_text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    stats = parse_compiler_resource_log(log_text, backend=args.backend)
    report = evaluate_perf_gate(
        stats,
        max_spill_bytes=args.max_spill_bytes,
        max_registers=args.max_regs,
        max_smem_bytes=args.max_smem,
    )
    if args.summary_out:
        summary_path = Path(args.summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("a", encoding="utf-8") as fh:
            fh.write(report["markdown_summary"] + "\n")
    if args.format == "json":
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    elif args.format == "markdown":
        sys.stdout.write(report["markdown_summary"])
    else:
        status = "PASS" if report["passed"] else "FAIL"
        sys.stdout.write(
            f"ZERO  perf-gate -> {status} ({report['kernels_parsed']} kernel(s), {report['violations_count']} violation(s))\n"
        )
        for v in report["violations"]:
            sys.stdout.write(f"  FAIL {v['kernel']} [{v['arch']}]: {v['reason']}\n")
    return 0 if report["passed"] else 1


def _cmd_lsp(args: argparse.Namespace) -> int:
    return run_lsp_server(target_spec=args.target)


def _cmd_pkg(args: argparse.Namespace) -> int:
    if args.pkg_cmd == "init":
        toml = init_package(args.name, Path(args.dir), entry=args.entry)
        sys.stdout.write(f"ZERO  Initialized Zero package manifest -> {toml}\n")
        return 0
    if args.pkg_cmd == "pack":
        manifest = pack_bundle(Path(args.source), Path(args.build_dir))
        sys.stdout.write(f"ZERO  Packed proof-carrying bundle -> {manifest}\n")
        return 0
    if args.pkg_cmd == "verify":
        res = verify_bundle(Path(args.bundle_dir), timeout_ms=args.timeout_ms)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return 0 if res["passed"] else 1
    if args.pkg_cmd == "install":
        res = install_bundle(
            Path(args.bundle_dir),
            registry_dir=Path(args.registry_dir) if args.registry_dir else None,
            lockfile_path=Path(args.lockfile) if args.lockfile else None,
            timeout_ms=args.timeout_ms,
        )
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return 0
    if args.pkg_cmd == "list":
        res = list_installed_packages(lockfile_path=Path(args.lockfile) if args.lockfile else None)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return 0
    return 2


def _cmd_quant_check(args: argparse.Namespace) -> int:
    res = verify_quant_contract(
        args.dtype,
        input_bound=args.input_bound,
        scale=args.scale,
        block_k=args.block_k,
        target=args.target,
        f32_accum_limit=args.accum_limit,
    )
    if args.json:
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
    else:
        status = "PASS" if res["passed"] else "FAIL"
        sys.stdout.write(
            f"ZERO  quant-check {res['dtype']} [{res['target']}] -> {status} "
            f"(solver={res['solver']}, scaled_peak={res['scaled_peak']}/{res['max_abs']}, "
            f"smem={res['staging_bytes']}/{res['shared_limit_bytes']} B)\n"
        )
        for err in res["errors"]:
            sys.stdout.write(f"      {err}\n")
    return 0 if res["passed"] else 1


def _cmd_autotune(args: argparse.Namespace) -> int:
    res = autotune_tiles(
        args.target,
        m=args.m,
        n=args.n,
        k=args.k,
        dtype=args.dtype,
    )
    if args.json:
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
    else:
        best = res["best"]
        if not best:
            sys.stdout.write(f"ZERO  autotune [{res['target']}] {res['dtype']}: NO LEGAL TILE\n")
            return 1
        sys.stdout.write(
            f"ZERO  autotune [{res['target']}] {res['dtype']} ({args.m}x{args.n}x{args.k}) -> "
            f"block={best['block_threads']} tile={best['tile_m']}x{best['tile_n']}x{best['tile_k']} "
            f"stages={best['stages']} smem={best['smem_bytes']}B AI={best['arith_intensity_flops_per_byte']} "
            f"({res['ranking_method']})\n"
        )
    return 0 if res["best"] is not None else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zero",
        description="Tbench Zero: formally verified multi-vendor GPU kernel compiler (CUDA, ROCm HIP, Apple Metal, Vulkan SPIR-V, CPU C11).",
    )
    parser.add_argument("--version", action="version", version=f"tbench-zero {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Parse, type-check, and pretty-print the typed Zero IR.")
    p_ins.add_argument("path", help="Path to .zero kernel file.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_chk = sub.add_parser("check", help="Run Z3 formal verification across target profiles.")
    p_chk.add_argument("path", help="Path to .zero kernel file.")
    p_chk.add_argument("--target", default="all", help="Target profile(s): cuda:sm90, cuda:sm100, hip:gfx942, metal:apple, vulkan:spirv, cpu:c11, or all.")
    p_chk.add_argument("--cpu-subgroup", type=int, choices=[32, 64], default=32)
    p_chk.add_argument("--timeout-ms", type=int, default=3000)
    p_chk.add_argument("--format", choices=["text", "json"], default="text")
    p_chk.add_argument("--json", action="store_true", help="Shorthand for --format json (AI-agent machine-readable diagnostics).")
    p_chk.add_argument("--out", help="Optional output file path.")
    p_chk.add_argument("--dump-smt", help="Optional directory to write replayable .smt2 solver queries.")
    p_chk.set_defaults(func=_cmd_check)

    p_bld = sub.add_parser("build", help="Verify and emit CUDA (.cu), AMD HIP (.hip), Apple Metal (.metal), Vulkan (.comp), and CPU C11 (.c/.h).")
    p_bld.add_argument("path", help="Path to .zero kernel file.")
    p_bld.add_argument("--target", default="all", help="Target profile(s) or all.")
    p_bld.add_argument("--cpu-subgroup", type=int, choices=[32, 64], default=32)
    p_bld.add_argument("--timeout-ms", type=int, default=3000)
    p_bld.add_argument("--out", default="build", help="Output directory (default: build).")
    p_bld.add_argument("--compile", action="store_true", help="Compile emitted CPU C11 shared library via installed C compiler.")
    p_bld.set_defaults(func=_cmd_build)

    p_tst = sub.add_parser("test", help="Verify and run offline differential numerical tests on CPU.")
    p_tst.add_argument("path", help="Path to .zero kernel file.")
    p_tst.add_argument("--backend", choices=["auto", "cpu", "sim"], default="auto")
    p_tst.add_argument("--cpu-subgroup", type=int, choices=[32, 64], default=32)
    p_tst.add_argument("--timeout-ms", type=int, default=3000)
    p_tst.add_argument("--seed", type=int, default=42)
    p_tst.set_defaults(func=_cmd_test)

    p_bnd = sub.add_parser("bind", help="Generate PyTorch CUDA/ROCm, Rust FFI, Go cgo, JAX FFI, and CMake bindings.")
    p_bnd.add_argument("path", help="Path to .zero kernel file.")
    p_bnd.add_argument("--lang", choices=["pytorch", "rust", "go", "jax", "cmake", "all"], default="all")
    p_bnd.add_argument("--out", default="bindings", help="Output directory.")
    p_bnd.set_defaults(func=_cmd_bind)

    p_grd = sub.add_parser("grad", help="Synthesize a formally verifiable backward .zero kernel via reverse-mode autodiff.")
    p_grd.add_argument("path", help="Path to forward .zero kernel file.")
    p_grd.add_argument("--out", required=True, help="Output path for backward .zero file.")
    p_grd.add_argument("--grad-bound", type=float, default=16.0)
    p_grd.add_argument("--check", action="store_true", help="Immediately verify synthesized backward kernel with Z3.")
    p_grd.add_argument("--target", default="all")
    p_grd.add_argument("--timeout-ms", type=int, default=3000)
    p_grd.set_defaults(func=_cmd_grad)

    p_pln = sub.add_parser("plan", help="Plan heterogeneous multi-vendor GPU micro-batching, pipeline stages, and DiLoCo sync.")
    p_pln.add_argument("fleet", help="JSON file describing heterogeneous GPU devices.")
    p_pln.add_argument("--global-batch", type=int, default=128)
    p_pln.add_argument("--layers", type=int, default=32)
    p_pln.add_argument("--layer-vram-gb", type=float, default=1.5)
    p_pln.add_argument("--diloco-steps", type=int, default=100)
    p_pln.add_argument("--transport", choices=["auto", "tcp", "nccl", "rccl"], default="auto")
    p_pln.set_defaults(func=_cmd_plan)

    p_bnc = sub.add_parser("bench", help="Run reproducible local CPU C11 latency & arithmetic-intensity benchmarks.")
    p_bnc.add_argument("path", help="Path to .zero kernel file.")
    p_bnc.add_argument("--warmup", type=int, default=2)
    p_bnc.add_argument("--iters", type=int, default=10)
    p_bnc.add_argument("--cpu-subgroup", type=int, choices=[32, 64], default=32)
    p_bnc.set_defaults(func=_cmd_bench)

    p_evl = sub.add_parser("eval", help="Run deterministic RLVR proof-oracle evaluation on a candidate .zero kernel.")
    p_evl.add_argument("path", help="Path to candidate .zero kernel file.")
    p_evl.add_argument("--target", default="all")
    p_evl.add_argument("--timeout-ms", type=int, default=3000)
    p_evl.set_defaults(func=_cmd_eval)

    p_rep = sub.add_parser("report", help="Generate a SHA-256 bound Z3 proof certificate & SMEM report across targets.")
    p_rep.add_argument("path", help="Path to .zero kernel file.")
    p_rep.add_argument("--target", default="all")
    p_rep.add_argument("--timeout-ms", type=int, default=3000)
    p_rep.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_rep.add_argument("--out", default="", help="Optional output file path.")
    p_rep.set_defaults(func=_cmd_report)

    p_lsp = sub.add_parser("lsp", help="Start the stdio JSON-RPC 2.0 Language Server for live Z3 IDE diagnostics.")
    p_lsp.add_argument("--target", default="cuda:sm90,hip:gfx942")
    p_lsp.set_defaults(func=_cmd_lsp)

    p_pg = sub.add_parser("perf-gate", help="Parse ptxas -v / AMDGPU resource logs and fail on local-memory register spills.")
    p_pg.add_argument("log", help="Path to nvcc -Xptxas -v or hipcc/AMDGPU resource log.")
    p_pg.add_argument("--backend", choices=["auto", "ptxas", "amdgpu"], default="auto")
    p_pg.add_argument("--max-spill-bytes", type=int, default=0)
    p_pg.add_argument("--max-regs", type=int, default=None)
    p_pg.add_argument("--max-smem", type=int, default=None)
    p_pg.add_argument("--summary-out", default="", help="Optional path (e.g. $GITHUB_STEP_SUMMARY) to append Markdown summary.")
    p_pg.add_argument("--format", choices=["text", "json", "markdown"], default="text")
    p_pg.set_defaults(func=_cmd_perf_gate)

    p_pkg = sub.add_parser("pkg", help="Manage proof-carrying Zero kernel packages (init, pack, verify, install, list).")
    pkg_sub = p_pkg.add_subparsers(dest="pkg_cmd", required=True)
    p_pi = pkg_sub.add_parser("init", help="Scaffold a zero.toml package manifest.")
    p_pi.add_argument("name", help="Package name.")
    p_pi.add_argument("--dir", default=".", help="Target directory (default: current directory).")
    p_pi.add_argument("--entry", default="kernels/main.zero", help="Entry .zero file.")
    p_pk = pkg_sub.add_parser("pack", help="Create zero.pkg.json manifest with SHA-256 hashes over build artifacts and .smt2 proofs.")
    p_pk.add_argument("source", help="Original .zero source file.")
    p_pk.add_argument("build_dir", help="Build directory produced by `zero build`.")
    p_pv = pkg_sub.add_parser("verify", help="Verify SHA-256 digests and replay every bundled .smt2 certificate in Z3.")
    p_pv.add_argument("bundle_dir", help="Directory containing zero.pkg.json and proofs/.")
    p_pv.add_argument("--timeout-ms", type=int, default=3000)
    p_pin = pkg_sub.add_parser("install", help="Verify SHA-256 + Z3 proofs, install into .zero_packages/, and update zero.lock.json.")
    p_pin.add_argument("bundle_dir", help="Path to a packed proof-carrying Zero package directory.")
    p_pin.add_argument("--registry-dir", help="Optional target package directory (default: .zero_packages).")
    p_pin.add_argument("--lockfile", help="Optional lockfile path (default: zero.lock.json).")
    p_pin.add_argument("--timeout-ms", type=int, default=3000)
    p_pls = pkg_sub.add_parser("list", help="List installed proof-verified Zero packages from zero.lock.json.")
    p_pls.add_argument("--lockfile", help="Optional lockfile path (default: zero.lock.json).")
    p_pkg.set_defaults(func=_cmd_pkg)

    p_qc = sub.add_parser("quant-check", help="Verify FP8 (e4m3/e5m2), INT4, or Q4_K quantization bounds, alignment, and SMEM budget.")
    p_qc.add_argument("--dtype", choices=["fp8_e4m3", "fp8_e5m2", "int4", "q4_k"], required=True)
    p_qc.add_argument("--input-bound", type=float, required=True)
    p_qc.add_argument("--scale", type=float, required=True)
    p_qc.add_argument("--block-k", type=int, default=256)
    p_qc.add_argument("--target", default="cuda:sm89")
    p_qc.add_argument("--accum-limit", type=float, default=1e6)
    p_qc.add_argument("--json", action="store_true")
    p_qc.set_defaults(func=_cmd_quant_check)

    p_at = sub.add_parser("autotune", help="Filter and analytically rank legal tile configurations for consumer and datacenter GPUs.")
    p_at.add_argument("--target", default="cuda:sm89")
    p_at.add_argument("--m", type=int, default=2048)
    p_at.add_argument("--n", type=int, default=2048)
    p_at.add_argument("--k", type=int, default=2048)
    p_at.add_argument("--dtype", choices=["f32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2", "int4", "q4_k"], default="bf16")
    p_at.add_argument("--json", action="store_true")
    p_at.set_defaults(func=_cmd_autotune)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ZeroError as exc:
        sys.stderr.write(format_diagnostic(exc.diagnostic) + "\n")
        return exc.exit_code
    except Exception as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
