"""Command-line interface for Tbench Zero (`zero`)."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .codegen import emit_abi_manifest, emit_c11_header, emit_c11_source, emit_gpu_source
from .diagnostics import ZeroError, format_diagnostic
from .frontend import parse_zero_file
from .interpreter import compile_and_load_c11, find_c_compiler, simulate_kernel
from .ir import KernelIR, pretty_print_kernel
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
    mod = parse_zero_file(Path(args.path))
    targets = resolve_targets(args.target, cpu_subgroup=args.cpu_subgroup)
    res = verify_module(mod, targets, timeout_ms=args.timeout_ms)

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
        "reports": [_strip_internal(r) for r in res["reports"]],
    }

    if args.format == "json":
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
            elif t.backend == "cpu":
                h_path = out_dir / f"{k.name}.h"
                c_path = out_dir / f"{k.name}.c"
                h_path.write_text(emit_c11_header(k), encoding="utf-8")
                c_path.write_text(emit_c11_source(k, t, verify_report=rep), encoding="utf-8")
                emitted_files.extend([str(h_path), str(c_path)])
                if args.compile:
                    compile_and_load_c11(k, t, out_dir, verify_report=rep)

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
        tmp_ctx = tempfile.TemporaryDirectory(prefix="zero_c11_")
        lib = compile_and_load_c11(k, cpu_target, Path(tmp_ctx.name))
        notes.append(f"backend=c11 (native compiled, subgroup={subgroup_width})")
    else:
        notes.append(f"backend=sim (phase-based Python binary32 simulator, subgroup={subgroup_width})")

    try:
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

        if k.name == "gemm":
            shapes = [(1, 1, 1), (17, 15, 33), (31, 33, 32)]
            worst = 0.0
            for M, N, K in shapes:
                A = [rng.uniform(-1.5, 1.5) for _ in range(M * K)]
                B = [rng.uniform(-1.5, 1.5) for _ in range(K * N)]
                C = [0.0] * (M * N)
                if lib is not None:
                    fn = getattr(lib, "zero_gemm_cpu")
                    ca = (ctypes.c_float * len(A))(*A)
                    cb = (ctypes.c_float * len(B))(*B)
                    cc = (ctypes.c_float * len(C))()
                    rc = fn(M, N, K, ca, cb, cc)
                    if rc != 0:
                        return False, notes + [f"FAIL gemm ({M},{N},{K}) rc={rc}"]
                    C = list(cc)
                else:
                    simulate_kernel(k, {"M": M, "N": N, "K": K, "A": A, "B": B, "C": C}, subgroup_width=subgroup_width)
                ref = _ref_gemm(A, B, M, N, K)
                err = max(abs(a - b) for a, b in zip(C, ref, strict=True))
                worst = max(worst, err)
                if err > 1e-4 or any(not math.isfinite(a) for a in C):
                    return False, notes + [f"FAIL gemm ({M},{N},{K}) max_abs_err={err:.3e}"]
            notes.append(f"PASS gemm ({len(shapes)} shapes including partial tiles, max_abs_err={worst:.3e})")
            return True, notes

        notes.append(f"SKIP differential reference (no built-in oracle for `{k.name}`)")
        return True, notes
    finally:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zero",
        description="Tbench Zero: formally verified portable GPU kernel compiler (CUDA, AMD ROCm HIP, CPU C11).",
    )
    parser.add_argument("--version", action="version", version=f"tbench-zero {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Parse, type-check, and pretty-print the typed Zero IR.")
    p_ins.add_argument("path", help="Path to .zero kernel file.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_chk = sub.add_parser("check", help="Run Z3 formal verification across target profiles.")
    p_chk.add_argument("path", help="Path to .zero kernel file.")
    p_chk.add_argument("--target", default="all", help="Target profile(s): cuda:sm90, cuda:sm100, hip:gfx942, cpu:c11, or all.")
    p_chk.add_argument("--cpu-subgroup", type=int, choices=[32, 64], default=32)
    p_chk.add_argument("--timeout-ms", type=int, default=3000)
    p_chk.add_argument("--format", choices=["text", "json"], default="text")
    p_chk.add_argument("--out", help="Optional output file path.")
    p_chk.add_argument("--dump-smt", help="Optional directory to write replayable .smt2 solver queries.")
    p_chk.set_defaults(func=_cmd_check)

    p_bld = sub.add_parser("build", help="Verify and emit CUDA (.cu), AMD HIP (.hip), and CPU C11 (.c/.h) artifacts.")
    p_bld.add_argument("path", help="Path to .zero kernel file.")
    p_bld.add_argument("--target", default="all", help="Target profile(s): cuda:sm90, cuda:sm100, hip:gfx942, cpu:c11, or all.")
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
