# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Z3 SMT solver wrapper with fail-closed presence checks and deterministic witness shrinking."""

from __future__ import annotations

from typing import Any

from ..diagnostics import Diagnostic, InconclusiveProofError, MissingSolverError


def require_z3() -> Any:
    """Import z3 or raise MissingSolverError (exit code 2). Never silently skip verification."""
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MissingSolverError(
            Diagnostic(
                code="Z2001",
                category="environment",
                message="Z3 SMT solver is required for formal verification (`zero check` / `zero build`).",
                help='Install the verification extra: pip install "tbench-zero[verify]"',
            ),
            exit_code=2,
        ) from exc
    return z3


def get_z3_version() -> str:
    z3 = require_z3()
    return str(z3.get_version_string())


def check_unsat_or_witness(
    z3: Any,
    constraints: list[Any],
    tracked_int_vars: dict[str, Any],
    tracked_real_vars: dict[str, Any] | None = None,
    *,
    minimize_keys: list[str] | None = None,
    timeout_ms: int = 3000,
    obligation_name: str = "obligation",
) -> tuple[str, dict[str, int | float] | None, str]:
    """Check constraints for UNSAT; if SAT, return a deterministic minimized counterexample and SMT-LIB2 dump."""
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    for c in constraints:
        solver.add(c)

    smt2 = solver.to_smt2() + "\n(check-sat)\n"
    res = solver.check()
    if res == z3.unsat:
        return "unsat", None, smt2
    if res != z3.sat:
        raise InconclusiveProofError(
            Diagnostic(
                code="Z2002",
                category="solver",
                message=f"SMT solver returned inconclusive result `{res}` while checking `{obligation_name}`.",
                help="Strengthen `requires(...)` bounds or increase solver timeout.",
            ),
            exit_code=3,
        )

    model = solver.model()

    # Deterministic witness shrinking via z3.Optimize (fallback cleanly to base SAT model on timeout)
    if minimize_keys:
        try:
            opt = z3.Optimize()
            opt.set("timeout", min(timeout_ms, 1200))
            for c in constraints:
                opt.add(c)
            for k in minimize_keys:
                if k in tracked_int_vars:
                    opt.minimize(tracked_int_vars[k])
            if opt.check() == z3.sat:
                model = opt.model()
        except Exception:
            pass

    witness: dict[str, int | float] = {}
    for k, var in tracked_int_vars.items():
        val = model.eval(var, model_completion=True)
        try:
            witness[k] = int(val.as_long())
        except Exception:
            witness[k] = 0
    if tracked_real_vars:
        for k, var in tracked_real_vars.items():
            val = model.eval(var, model_completion=True)
            try:
                num = val.numerator_as_long()
                den = val.denominator_as_long()
                witness[k] = float(num) / float(den) if den else 0.0
            except Exception:
                witness[k] = 0.0
    return "sat", witness, smt2
