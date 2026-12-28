# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Deterministic RLVR proof-oracle SDK (`zero eval`) for AI-generated GPU kernels.

Evaluates a candidate `.zero` kernel source string and returns a structured, machine-readable
reward report (syntax, Z3 proof across all targets, C11 compilation, and optional numerical
differential accuracy) plus exact counterexample feedback for agent self-repair loops.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

from .codegen import emit_c11_header, emit_c11_source, emit_gpu_source, emit_metal_source, emit_vulkan_source
from .diagnostics import ZeroError
from .frontend import parse_zero_source
from .interpreter import compile_and_load_c11, find_c_compiler, simulate_kernel, unload_c11_library
from .targets import resolve_targets
from .verify import verify_module


def evaluate_candidate(
    source: str,
    *,
    target_spec: str = "all",
    timeout_ms: int = 3000,
    test_cases: list[dict[str, Any]] | None = None,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Evaluate a candidate `.zero` kernel and return deterministic RLVR reward + counterexamples."""
    result: dict[str, Any] = {
        "schema": "zero.eval/0.1",
        "syntax_ok": False,
        "z3_verified": False,
        "codegen_ok": False,
        "differential_ok": None,
        "reward": 0.0,
        "targets_checked": [],
        "diagnostics": [],
        "feedback": [],
    }

    try:
        mod = parse_zero_source(source, filename="<candidate.zero>")
    except ZeroError as exc:
        result["diagnostics"].append(exc.diagnostic.to_dict())
        result["feedback"].append(f"[{exc.diagnostic.code}] {exc.diagnostic.message}")
        return result

    result["syntax_ok"] = True
    targets = resolve_targets(target_spec)
    result["targets_checked"] = [t.id for t in targets]

    ver = verify_module(mod, targets, timeout_ms=timeout_ms)
    seen_msgs: set[str] = set()
    for rep in ver["reports"]:
        for d in rep["diagnostics"]:
            result["diagnostics"].append(d)
            ce = f" counterexample={d['counterexample']}" if d.get("counterexample") else ""
            line = f"[{d['code']}] {d['message']}{ce}"
            if line not in seen_msgs:
                seen_msgs.add(line)
                result["feedback"].append(line)

    if not ver["passed"]:
        result["reward"] = 0.25  # Parsed cleanly but failed formal verification
        return result

    result["z3_verified"] = True

    # Verify code emission across every requested target
    k = mod.kernels[0]
    rep_by_t = {r["target"]: r for r in ver["reports"] if r["kernel"] == k.name}
    try:
        for t in targets:
            rep = rep_by_t[t.id]
            if t.backend in ("cuda", "hip"):
                emit_gpu_source(k, t, verify_report=rep)
            elif t.backend == "metal":
                emit_metal_source(k, t, verify_report=rep)
            elif t.backend == "vulkan":
                emit_vulkan_source(k, t, verify_report=rep)
            elif t.backend == "cpu":
                emit_c11_header(k)
                emit_c11_source(k, t, verify_report=rep)
                if find_c_compiler() is not None:
                    with tempfile.TemporaryDirectory(prefix="zero_eval_c11_", ignore_cleanup_errors=True) as td:
                        lib = compile_and_load_c11(k, t, Path(td), verify_report=rep)
                        unload_c11_library(lib)
    except Exception as exc:
        result["feedback"].append(f"Codegen/compile error: {exc}")
        result["reward"] = 0.5
        return result

    result["codegen_ok"] = True

    if test_cases is not None:
        all_match = True
        for idx, tc in enumerate(test_cases):
            args = {k_arg: (list(v) if isinstance(v, list) else v) for k_arg, v in tc["inputs"].items()}
            simulate_kernel(k, args, subgroup_width=tc.get("subgroup_width", 32))
            for out_name, expected in tc["expected"].items():
                got = args[out_name]
                if len(got) != len(expected):
                    all_match = False
                    result["feedback"].append(f"Case {idx}: length mismatch on `{out_name}`.")
                    break
                err = max(abs(float(a) - float(b)) for a, b in zip(got, expected, strict=True))
                if not math.isfinite(err) or err > atol:
                    all_match = False
                    result["feedback"].append(f"Case {idx}: `{out_name}` max_abs_err={err:.3e} > {atol:.3e}")
        result["differential_ok"] = all_match
        result["reward"] = 1.0 if all_match else 0.75
    else:
        result["reward"] = 1.0

    return result


def evaluate_candidate_file(path: Path, *, target_spec: str = "all", timeout_ms: int = 3000) -> dict[str, Any]:
    return evaluate_candidate(path.read_text(encoding="utf-8"), target_spec=target_spec, timeout_ms=timeout_ms)


def format_eval_json(res: dict[str, Any]) -> str:
    return json.dumps(res, indent=2)
