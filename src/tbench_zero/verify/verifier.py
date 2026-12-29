# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Five-pass Z3 SMT + outward-rounded f32 interval + uniformity formal verifier for Tbench Zero."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any

from .. import ZERO_VERIFY_SCHEMA, __version__
from ..diagnostics import Diagnostic, Span
from ..ir import (
    AbsExpr,
    AssignStmt,
    BidExpr,
    BinOp,
    BlockMaxExpr,
    BlockSumExpr,
    BoolLit,
    BoundedExpr,
    CastF32,
    CeilDivExpr,
    CosExpr,
    DimRef,
    Dot4Expr,
    ExpExpr,
    Expr,
    FloatLit,
    ForStmt,
    GlobalLoad,
    GlobalStoreStmt,
    IfStmt,
    IntLit,
    IsFiniteExpr,
    KernelIR,
    Load4Expr,
    LogExpr,
    MaxExpr,
    MinExpr,
    ModuleIR,
    ScalarParam,
    SelectExpr,
    SharedLoad,
    SharedStoreStmt,
    SinExpr,
    SqrtExpr,
    Stmt,
    Store4Stmt,
    SyncThreadsStmt,
    TensorParam,
    TidExpr,
    TileMmaStmt,
    UnaryOp,
    VarRef,
    Vec4MaxExpr,
    Vec4SumExpr,
    format_expr,
)
from ..targets import TargetSpec
from .solver import check_unsat_or_witness, get_z3_version, require_z3

_F32_MAX = 3.4028234663852886e38
_F32_MIN_SUBNORMAL = 1.401298464324817e-45
_MAX_ABI_DIM = (1 << 31) - 1
_MIN_ABI_SIGNED = -(1 << 31)
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def _f32_round(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        return float(struct.unpack("<f", struct.pack("<f", float(x)))[0])
    except OverflowError:
        return float("inf") if x > 0 else float("-inf")


def _f32_next_down(f: float) -> float:
    if math.isnan(f) or f == float("-inf"):
        return f
    if f == float("inf"):
        return _F32_MAX
    if f == 0.0:
        return -_F32_MIN_SUBNORMAL
    bits = struct.unpack("<I", struct.pack("<f", f))[0]
    bits = (bits - 1) if f > 0.0 else (bits + 1)
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def _f32_next_up(f: float) -> float:
    if math.isnan(f) or f == float("inf"):
        return f
    if f == float("-inf"):
        return -_F32_MAX
    if f == 0.0:
        return _F32_MIN_SUBNORMAL
    bits = struct.unpack("<I", struct.pack("<f", f))[0]
    bits = (bits + 1) if f > 0.0 else (bits - 1)
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def _f32_down(x: float) -> float:
    """Largest IEEE-754 binary32 float <= x (sound outward lower bound)."""
    if math.isnan(x) or math.isinf(x):
        return x
    if x > _F32_MAX:
        return _F32_MAX
    if x < -_F32_MAX:
        return float("-inf")
    f = _f32_round(x)
    return _f32_next_down(f) if f > x else f


def _f32_up(x: float) -> float:
    """Smallest IEEE-754 binary32 float >= x (sound outward upper bound)."""
    if math.isnan(x) or math.isinf(x):
        return x
    if x > _F32_MAX:
        return float("inf")
    if x < -_F32_MAX:
        return -_F32_MAX
    f = _f32_round(x)
    return _f32_next_up(f) if f < x else f


@dataclass(frozen=True)
class _FloatBounds:
    lo: float
    hi: float
    may_nan: bool = False
    may_inf: bool = False
    strictly_pos: bool = False
    may_zero: bool = True

    def is_finite(self) -> bool:
        return (not self.may_nan) and (not self.may_inf) and math.isfinite(self.lo) and math.isfinite(self.hi)


def _join_float_bounds(a: _FloatBounds, b: _FloatBounds) -> _FloatBounds:
    lo = min(a.lo, b.lo)
    hi = max(a.hi, b.hi)
    may_nan = a.may_nan or b.may_nan
    may_inf = a.may_inf or b.may_inf or math.isinf(lo) or math.isinf(hi)
    strictly_pos = a.strictly_pos and b.strictly_pos and (not may_nan) and (lo > 0.0)
    may_zero = a.may_zero or b.may_zero or (not strictly_pos)
    return _FloatBounds(lo=lo, hi=hi, may_nan=may_nan, may_inf=may_inf, strictly_pos=strictly_pos, may_zero=may_zero)


def _split_and(expr: Expr) -> list[Expr]:
    if isinstance(expr, BinOp) and expr.op == "and":
        return _split_and(expr.left) + _split_and(expr.right)
    return [expr]


def _stmt_contains_sync(st: Stmt) -> bool:
    if isinstance(st, (SyncThreadsStmt, TileMmaStmt)):
        return True
    if isinstance(st, AssignStmt) and isinstance(st.value, (BlockSumExpr, BlockMaxExpr)):
        return True
    if isinstance(st, ForStmt):
        return any(_stmt_contains_sync(b) for b in st.body)
    if isinstance(st, IfStmt):
        return any(_stmt_contains_sync(b) for b in st.then_body) or any(_stmt_contains_sync(b) for b in st.else_body)
    return False


def _collect_assignments_to(stmts: tuple[Stmt, ...], name: str) -> list[Expr]:
    out: list[Expr] = []
    for st in stmts:
        if isinstance(st, AssignStmt) and st.target == name:
            out.append(st.value)
        elif isinstance(st, ForStmt):
            out.extend(_collect_assignments_to(st.body, name))
        elif isinstance(st, IfStmt):
            out.extend(_collect_assignments_to(st.then_body, name))
            out.extend(_collect_assignments_to(st.else_body, name))
    return out


def _expr_references_var(expr: Expr, name: str) -> bool:
    if isinstance(expr, VarRef):
        return expr.name == name
    if isinstance(expr, UnaryOp):
        return _expr_references_var(expr.operand, name)
    if isinstance(expr, (BinOp, Dot4Expr, MaxExpr, MinExpr)):
        return _expr_references_var(expr.left, name) or _expr_references_var(expr.right, name)
    if isinstance(expr, SelectExpr):
        return (
            _expr_references_var(expr.cond, name)
            or _expr_references_var(expr.then_expr, name)
            or _expr_references_var(expr.else_expr, name)
        )
    if isinstance(expr, (CastF32, SqrtExpr, ExpExpr, LogExpr, SinExpr, CosExpr, AbsExpr, BlockSumExpr, BlockMaxExpr, Vec4MaxExpr, Vec4SumExpr)):
        return _expr_references_var(expr.value, name)
    if isinstance(expr, CeilDivExpr):
        return _expr_references_var(expr.num, name) or _expr_references_var(expr.den, name)
    if isinstance(expr, (GlobalLoad, Load4Expr, SharedLoad)):
        return any(_expr_references_var(i, name) for i in expr.indices)
    return False


def _is_idempotent_extrema_update(stmts: tuple[Stmt, ...], name: str) -> bool:
    rhs_list = _collect_assignments_to(stmts, name)
    if not rhs_list:
        return False
    for rhs in rhs_list:
        if isinstance(rhs, (MaxExpr, MinExpr)):
            l_self = isinstance(rhs.left, VarRef) and rhs.left.name == name and not _expr_references_var(rhs.right, name)
            r_self = isinstance(rhs.right, VarRef) and rhs.right.name == name and not _expr_references_var(rhs.left, name)
            if l_self or r_self:
                continue
        return False
    return True


def _extract_additive_deltas(stmts: tuple[Stmt, ...], name: str) -> tuple[bool, bool, list[Expr]]:
    """Return `(is_pure_additive, is_unconditional_top_level, delta_exprs)` for `name` in `stmts`."""
    deltas: list[Expr] = []
    unconditional = True
    for st in stmts:
        if isinstance(st, AssignStmt) and st.target == name:
            if isinstance(st.value, BinOp) and st.value.op == "+":
                l_self = isinstance(st.value.left, VarRef) and st.value.left.name == name and not _expr_references_var(st.value.right, name)
                r_self = isinstance(st.value.right, VarRef) and st.value.right.name == name and not _expr_references_var(st.value.left, name)
                if l_self:
                    deltas.append(st.value.right)
                    continue
                if r_self:
                    deltas.append(st.value.left)
                    continue
            return (False, False, [])
        elif isinstance(st, ForStmt):
            sub_add, _, sub_d = _extract_additive_deltas(st.body, name)
            if _collect_assignments_to((st,), name):
                unconditional = False
                if not sub_add:
                    return (False, False, [])
                deltas.extend(sub_d)
        elif isinstance(st, IfStmt):
            if _collect_assignments_to((st,), name):
                unconditional = False
                t_add, _, t_d = _extract_additive_deltas(st.then_body, name)
                e_add, _, e_d = _extract_additive_deltas(st.else_body, name)
                if not (t_add or not _collect_assignments_to(st.then_body, name)):
                    return (False, False, [])
                if not (e_add or not _collect_assignments_to(st.else_body, name)):
                    return (False, False, [])
                deltas.extend(t_d)
                deltas.extend(e_d)
    return (len(deltas) > 0, unconditional and len(deltas) > 0, deltas)


def _extract_contractive_affine(stmts: tuple[Stmt, ...], name: str) -> tuple[bool, bool, Expr | None, Expr | None]:
    """Match a single unconditional top-level contractive affine update `name = name * alpha + beta`
    (or `alpha * name + beta` / `beta + name * alpha`) for online-softmax / EMA recurrences."""
    found: tuple[Expr, Expr] | None = None
    for st in stmts:
        if isinstance(st, AssignStmt) and st.target == name:
            if found is not None:
                return (False, False, None, None)
            if isinstance(st.value, BinOp) and st.value.op == "+":
                for mul_side, beta_side in ((st.value.left, st.value.right), (st.value.right, st.value.left)):
                    if isinstance(mul_side, BinOp) and mul_side.op == "*" and not _expr_references_var(beta_side, name):
                        if isinstance(mul_side.left, VarRef) and mul_side.left.name == name and not _expr_references_var(mul_side.right, name):
                            found = (mul_side.right, beta_side)
                            break
                        if isinstance(mul_side.right, VarRef) and mul_side.right.name == name and not _expr_references_var(mul_side.left, name):
                            found = (mul_side.left, beta_side)
                            break
            if found is None:
                return (False, False, None, None)
        elif isinstance(st, (ForStmt, IfStmt)):
            if _collect_assignments_to((st,), name):
                return (False, False, None, None)
    if found is None:
        return (False, False, None, None)
    return (True, True, found[0], found[1])


def _collect_assigned_names(stmts: tuple[Stmt, ...]) -> set[str]:
    out: set[str] = set()
    for st in stmts:
        if isinstance(st, AssignStmt):
            out.add(st.target)
        elif isinstance(st, ForStmt):
            out.update(_collect_assigned_names(st.body))
        elif isinstance(st, IfStmt):
            out.update(_collect_assigned_names(st.then_body))
            out.update(_collect_assigned_names(st.else_body))
    return out


def _encode_int_expr(
    z3: Any,
    expr: Expr,
    int_env: dict[str, Any],
    bid_vars: list[Any],
    tid_vars: list[Any],
) -> Any:
    if isinstance(expr, IntLit):
        return z3.IntVal(expr.value)
    if isinstance(expr, VarRef):
        if expr.name in int_env:
            return int_env[expr.name]
        raise ValueError(f"Non-integer variable `{expr.name}` in integer symbolic context.")
    if isinstance(expr, BidExpr):
        return bid_vars[expr.axis]
    if isinstance(expr, TidExpr):
        return tid_vars[expr.axis]
    if isinstance(expr, UnaryOp) and expr.op == "-":
        return -_encode_int_expr(z3, expr.operand, int_env, bid_vars, tid_vars)
    if isinstance(expr, CeilDivExpr):
        num = _encode_int_expr(z3, expr.num, int_env, bid_vars, tid_vars)
        if not isinstance(expr.den, IntLit) or expr.den.value <= 0:
            raise ValueError("`ceildiv` denominator must be a positive integer constant.")
        d = expr.den.value
        return (num + (d - 1)) / d
    if isinstance(expr, BinOp):
        lv = _encode_int_expr(z3, expr.left, int_env, bid_vars, tid_vars)
        rv = _encode_int_expr(z3, expr.right, int_env, bid_vars, tid_vars)
        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op == "//":
            return lv / rv
        if expr.op == "%":
            return lv % rv
    if isinstance(expr, SelectExpr):
        c = _encode_bool_expr(z3, expr.cond, int_env, {}, bid_vars, tid_vars, allow_float_cmp=False)
        if c is None:
            raise ValueError("Cannot encode non-integer select condition in Z3 integer context.")
        tv = _encode_int_expr(z3, expr.then_expr, int_env, bid_vars, tid_vars)
        ev = _encode_int_expr(z3, expr.else_expr, int_env, bid_vars, tid_vars)
        return z3.If(c, tv, ev)
    raise ValueError(f"Cannot encode `{format_expr(expr)}` as a Z3 integer expression.")


def _encode_real_expr(z3: Any, expr: Expr, real_env: dict[str, Any]) -> Any:
    if isinstance(expr, FloatLit):
        return z3.RealVal(repr(_f32_round(expr.value)))
    if isinstance(expr, IntLit):
        return z3.RealVal(expr.value)
    if isinstance(expr, VarRef) and expr.name in real_env:
        return real_env[expr.name]
    if isinstance(expr, UnaryOp) and expr.op == "-":
        return -_encode_real_expr(z3, expr.operand, real_env)
    if isinstance(expr, BinOp):
        lv = _encode_real_expr(z3, expr.left, real_env)
        rv = _encode_real_expr(z3, expr.right, real_env)
        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op == "/":
            return lv / rv
    raise ValueError(f"Cannot encode `{format_expr(expr)}` as Z3 Real.")


def _encode_bool_expr(
    z3: Any,
    expr: Expr,
    int_env: dict[str, Any],
    real_env: dict[str, Any],
    bid_vars: list[Any],
    tid_vars: list[Any],
    *,
    allow_float_cmp: bool = True,
) -> Any | None:
    if isinstance(expr, BoolLit):
        return z3.BoolVal(expr.value)
    if isinstance(expr, (IsFiniteExpr, BoundedExpr)):
        return z3.BoolVal(True)
    if isinstance(expr, UnaryOp) and expr.op == "not":
        inner = _encode_bool_expr(
            z3, expr.operand, int_env, real_env, bid_vars, tid_vars, allow_float_cmp=allow_float_cmp
        )
        return None if inner is None else z3.Not(inner)
    if isinstance(expr, BinOp) and expr.op in ("and", "or"):
        lv = _encode_bool_expr(z3, expr.left, int_env, real_env, bid_vars, tid_vars, allow_float_cmp=allow_float_cmp)
        rv = _encode_bool_expr(z3, expr.right, int_env, real_env, bid_vars, tid_vars, allow_float_cmp=allow_float_cmp)
        if lv is None or rv is None:
            return None
        return z3.And(lv, rv) if expr.op == "and" else z3.Or(lv, rv)
    if isinstance(expr, BinOp) and expr.op in ("==", "!=", "<", "<=", ">", ">="):
        if expr.left.ty in ("dim", "i32", "i64") and expr.right.ty in ("dim", "i32", "i64"):
            try:
                lv = _encode_int_expr(z3, expr.left, int_env, bid_vars, tid_vars)
                rv = _encode_int_expr(z3, expr.right, int_env, bid_vars, tid_vars)
            except ValueError:
                return None
        elif allow_float_cmp and expr.left.ty == "f32" and expr.right.ty == "f32":
            try:
                lv = _encode_real_expr(z3, expr.left, real_env)
                rv = _encode_real_expr(z3, expr.right, real_env)
            except ValueError:
                return None
        else:
            return None
        if expr.op == "==":
            return lv == rv
        if expr.op == "!=":
            return lv != rv
        if expr.op == "<":
            return lv < rv
        if expr.op == "<=":
            return lv <= rv
        if expr.op == ">":
            return lv > rv
        if expr.op == ">=":
            return lv >= rv
    return None


def _dim_z3(z3: Any, dim: DimRef, immutable_dims: dict[str, Any]) -> Any:
    if dim.const_val is not None:
        return z3.IntVal(dim.const_val)
    assert dim.name is not None
    return immutable_dims[dim.name]


def _expr_is_uniform(expr: Expr, uniform_vars: set[str]) -> bool:
    if isinstance(expr, (IntLit, FloatLit, BoolLit, BidExpr, BlockSumExpr, BlockMaxExpr, IsFiniteExpr, BoundedExpr)):
        return True
    if isinstance(expr, TidExpr):
        return False
    if isinstance(expr, VarRef):
        return expr.name in uniform_vars
    if isinstance(expr, UnaryOp):
        return _expr_is_uniform(expr.operand, uniform_vars)
    if isinstance(expr, (BinOp, MaxExpr, MinExpr)):
        return _expr_is_uniform(expr.left, uniform_vars) and _expr_is_uniform(expr.right, uniform_vars)
    if isinstance(expr, SelectExpr):
        return (
            _expr_is_uniform(expr.cond, uniform_vars)
            and _expr_is_uniform(expr.then_expr, uniform_vars)
            and _expr_is_uniform(expr.else_expr, uniform_vars)
        )
    if isinstance(expr, (CastF32, SqrtExpr, ExpExpr, LogExpr, SinExpr, CosExpr, AbsExpr, Vec4MaxExpr, Vec4SumExpr)):
        return _expr_is_uniform(expr.value, uniform_vars)
    if isinstance(expr, CeilDivExpr):
        return _expr_is_uniform(expr.num, uniform_vars) and _expr_is_uniform(expr.den, uniform_vars)
    return False


@dataclass
class _SharedAccess:
    kind: str  # "read" | "write"
    array: str
    indices: tuple[Expr, ...]
    int_env_snapshot: dict[str, Expr]
    loop_bounds: list[tuple[str, Expr, Expr, int]]
    path_conds: list[Expr]
    span: Span


def _subst_int_z3(
    z3: Any,
    expr: Expr,
    base_dims: dict[str, Any],
    assign_map: dict[str, Expr],
    loop_vars: dict[str, Any],
    bid_vars: list[Any],
    tid_vars: list[Any],
) -> Any:
    env: dict[str, Any] = dict(base_dims)
    env.update(loop_vars)
    for k, rhs in assign_map.items():
        try:
            env[k] = _encode_int_expr(z3, rhs, env, bid_vars, tid_vars)
        except ValueError:
            pass
    return _encode_int_expr(z3, expr, env, bid_vars, tid_vars)


def verify_kernel(
    kernel: KernelIR,
    target: TargetSpec,
    *,
    source_text: str = "",
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    z3 = require_z3()
    diagnostics: list[Diagnostic] = []
    smt_queries: dict[str, str] = {}

    # 1. Build symbolic domains for immutable parameters, grid, and block
    dim_vars: dict[str, Any] = {}
    real_vars: dict[str, Any] = {}
    param_constraints: list[Any] = []
    base_constraints: list[Any] = []
    bounded_tensors: dict[str, float] = {}
    finite_scalars: set[str] = set()
    input_assumptions: list[str] = []

    for p in kernel.params:
        if isinstance(p, ScalarParam):
            if p.dtype == "dim":
                v = z3.Int(p.name)
                dim_vars[p.name] = v
                param_constraints.append(v >= 0)
                param_constraints.append(v <= _MAX_ABI_DIM)
            elif p.dtype in ("i32", "i64"):
                v = z3.Int(p.name)
                dim_vars[p.name] = v
                param_constraints.append(v >= _MIN_ABI_SIGNED)
                param_constraints.append(v <= _MAX_ABI_DIM)
            elif p.dtype == "f32":
                rv = z3.Real(p.name)
                real_vars[p.name] = rv

    bid_vars = [z3.Int(f"blockIdx_{ax}") for ax in range(len(kernel.grid))]
    tid_vars = [z3.Int(f"threadIdx_{ax}") for ax in range(len(kernel.block))]

    tracked_base_ints: dict[str, Any] = dict(dim_vars)
    for ax, bv in enumerate(bid_vars):
        tracked_base_ints[f"blockIdx.{['x', 'y'][ax]}"] = bv
    for ax, tv in enumerate(tid_vars):
        tracked_base_ints[f"threadIdx.{['x', 'y'][ax]}"] = tv
    min_dims = (
        list(dim_vars.keys())
        + [f"blockIdx.{['x', 'y'][ax]}" for ax in range(len(bid_vars))]
        + [f"threadIdx.{['x', 'y'][ax]}" for ax in range(len(tid_vars))]
    )

    # Track per-pass statuses
    global_bounds_ok = True
    integer_safety_ok = True
    shared_bounds_ok = True
    alignment_ok = True
    used_vector_ops = False
    uniformity_ok = True
    race_ok = True
    numeric_ok = True

    query_counter = 0

    def _next_q(prefix: str) -> str:
        nonlocal query_counter
        query_counter += 1
        return f"{prefix}_{query_counter}"

    def _check_i64_range(
        expr: Expr,
        val_z3: Any,
        active_base: list[Any],
        path_z3: list[Any],
        tracked_ints: dict[str, Any],
    ) -> None:
        nonlocal integer_safety_ok
        qname = _next_q("i64_no_overflow")
        st, witness, smt2 = check_unsat_or_witness(
            z3,
            active_base + path_z3 + [z3.Or(val_z3 < _I64_MIN, val_z3 > _I64_MAX)],
            tracked_ints,
            minimize_keys=min_dims,
            timeout_ms=timeout_ms,
            obligation_name=qname,
        )
        smt_queries[qname] = smt2
        if st == "sat":
            integer_safety_ok = False
            diagnostics.append(
                Diagnostic(
                    code="Z1002",
                    category="integer_arithmetic",
                    message=f"Signed 64-bit integer overflow possible in `{format_expr(expr)}`.",
                    span=expr.span,
                    details={"expression": format_expr(expr)},
                    counterexample=witness,
                    help="Bound operands so intermediate integer arithmetic stays within signed 64-bit range.",
                )
            )

    def _check_int_expr_safety(
        expr: Expr,
        path_z3: list[Any],
        tracked_ints: dict[str, Any],
        cur_int_env: dict[str, Any],
        *,
        constraints_override: list[Any] | None = None,
    ) -> None:
        """Prove every integer op is portable & UB-free:
        - `//` and `%`: dividend >= 0 and divisor > 0 (Euclidean == C truncation, no div-by-zero).
        - `ceildiv(num, den)`: num >= 0, den > 0 const, and num + den - 1 fits in int64.
        - `+`, `-`, `*`, unary `-`: intermediate value fits in signed int64 (no UB).
        """
        nonlocal integer_safety_ok
        active_base = base_constraints if constraints_override is None else constraints_override

        if isinstance(expr, CeilDivExpr):
            _check_int_expr_safety(expr.num, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)
            if not isinstance(expr.den, IntLit) or expr.den.value <= 0:
                integer_safety_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1002",
                        category="integer_arithmetic",
                        message="`ceildiv` denominator must be a positive integer constant.",
                        span=expr.span,
                    )
                )
                return
            try:
                num_z3 = _encode_int_expr(z3, expr.num, cur_int_env, bid_vars, tid_vars)
            except ValueError:
                integer_safety_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1002",
                        category="integer_arithmetic",
                        message=f"Cannot prove nonnegative numerator for `{format_expr(expr)}`.",
                        span=expr.span,
                    )
                )
                return
            qname = _next_q("ceildiv_safe")
            st, witness, smt2 = check_unsat_or_witness(
                z3,
                active_base + path_z3 + [z3.Or(num_z3 < 0, num_z3 + (expr.den.value - 1) > _I64_MAX)],
                tracked_ints,
                minimize_keys=min_dims,
                timeout_ms=timeout_ms,
                obligation_name=qname,
            )
            smt_queries[qname] = smt2
            if st == "sat":
                integer_safety_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1002",
                        category="integer_arithmetic",
                        message="`ceildiv` numerator may be negative or overflow int64.",
                        span=expr.span,
                        details={"expression": format_expr(expr)},
                        counterexample=witness,
                        help="Ensure the `ceildiv` numerator is nonnegative (>= 0) and within signed 64-bit bounds.",
                    )
                )
            return

        if isinstance(expr, BinOp):
            _check_int_expr_safety(expr.left, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)
            _check_int_expr_safety(expr.right, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)
            if expr.left.ty in ("dim", "i32", "i64") and expr.right.ty in ("dim", "i32", "i64"):
                if expr.op in ("//", "%"):
                    try:
                        lv = _encode_int_expr(z3, expr.left, cur_int_env, bid_vars, tid_vars)
                        rv = _encode_int_expr(z3, expr.right, cur_int_env, bid_vars, tid_vars)
                    except ValueError:
                        integer_safety_ok = False
                        diagnostics.append(
                            Diagnostic(
                                code="Z1002",
                                category="integer_arithmetic",
                                message=f"Cannot prove portable integer division domain for `{format_expr(expr)}`.",
                                span=expr.span,
                            )
                        )
                        return
                    qname = _next_q("int_divmod_safe")
                    st, witness, smt2 = check_unsat_or_witness(
                        z3,
                        active_base + path_z3 + [z3.Or(lv < 0, rv <= 0)],
                        tracked_ints,
                        minimize_keys=min_dims + [k for k in tracked_ints if k not in min_dims],
                        timeout_ms=timeout_ms,
                        obligation_name=qname,
                    )
                    smt_queries[qname] = smt2
                    if st == "sat":
                        integer_safety_ok = False
                        diagnostics.append(
                            Diagnostic(
                                code="Z1002",
                                category="integer_arithmetic",
                                message=(
                                    f"Integer `{expr.op}` requires dividend >= 0 and divisor > 0 so Z3 and C11/CUDA/HIP division agree without UB."
                                ),
                                span=expr.span,
                                details={
                                    "expression": format_expr(expr),
                                    "dividend": format_expr(expr.left),
                                    "divisor": format_expr(expr.right),
                                },
                                counterexample=witness,
                                help="Guard or constrain the dividend to >= 0 and divisor to > 0.",
                            )
                        )
                elif expr.op in ("+", "-", "*"):
                    try:
                        res_z3 = _encode_int_expr(z3, expr, cur_int_env, bid_vars, tid_vars)
                    except ValueError:
                        return
                    _check_i64_range(expr, res_z3, active_base, path_z3, tracked_ints)
            return

        if isinstance(expr, UnaryOp):
            _check_int_expr_safety(expr.operand, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)
            if expr.op == "-" and expr.ty in ("dim", "i32", "i64"):
                try:
                    res_z3 = _encode_int_expr(z3, expr, cur_int_env, bid_vars, tid_vars)
                    _check_i64_range(expr, res_z3, active_base, path_z3, tracked_ints)
                except ValueError:
                    pass
        elif isinstance(expr, SelectExpr):
            _check_int_expr_safety(expr.cond, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)
            c_z3 = _encode_bool_expr(
                z3, expr.cond, cur_int_env, real_vars, bid_vars, tid_vars, allow_float_cmp=False
            )
            t_p = path_z3 + ([c_z3] if c_z3 is not None else [])
            e_p = path_z3 + ([z3.Not(c_z3)] if c_z3 is not None else [])
            _check_int_expr_safety(expr.then_expr, t_p, tracked_ints, cur_int_env, constraints_override=constraints_override)
            _check_int_expr_safety(expr.else_expr, e_p, tracked_ints, cur_int_env, constraints_override=constraints_override)
        elif isinstance(expr, (CastF32, SqrtExpr, BlockSumExpr, Vec4MaxExpr, Vec4SumExpr)):
            _check_int_expr_safety(expr.value, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)
        elif isinstance(expr, Dot4Expr):
            _check_int_expr_safety(expr.left, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)
            _check_int_expr_safety(expr.right, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)
        elif isinstance(expr, (GlobalLoad, Load4Expr, SharedLoad)):
            for idx in expr.indices:
                _check_int_expr_safety(idx, path_z3, tracked_ints, cur_int_env, constraints_override=constraints_override)

    # Encode requires(...) INCREMENTALLY so div/mod/overflow inside an atom is checked BEFORE assuming that atom!
    checked_pre_launch: list[Any] = list(param_constraints)
    for req in kernel.requires:
        for atom in _split_and(req):
            if isinstance(atom, BoundedExpr):
                bounded_tensors[atom.tensor] = min(bounded_tensors.get(atom.tensor, atom.limit), atom.limit)
                input_assumptions.append(f"bounded({atom.tensor}, {atom.limit:g})")
            elif isinstance(atom, IsFiniteExpr) and isinstance(atom.value, VarRef):
                finite_scalars.add(atom.value.name)
            else:
                _check_int_expr_safety(atom, [], dict(dim_vars), dim_vars, constraints_override=checked_pre_launch)
                enc = _encode_bool_expr(z3, atom, dim_vars, real_vars, bid_vars, tid_vars, allow_float_cmp=True)
                if enc is not None:
                    checked_pre_launch.append(enc)

    pre_launch_constraints: list[Any] = list(checked_pre_launch)
    base_constraints.extend(pre_launch_constraints)

    for ax, g_expr in enumerate(kernel.grid):
        g_z3 = _encode_int_expr(z3, g_expr, dim_vars, bid_vars, tid_vars)
        base_constraints.append(bid_vars[ax] >= 0)
        base_constraints.append(bid_vars[ax] < g_z3)
    for ax, b_dim in enumerate(kernel.block):
        base_constraints.append(tid_vars[ax] >= 0)
        base_constraints.append(tid_vars[ax] < b_dim)

    # Check 0: Launch geometry, requires satisfiability, and positive grid proof
    if kernel.block_threads > target.max_threads_per_block:
        diagnostics.append(
            Diagnostic(
                code="Z1103",
                category="target",
                message=f"Block size {kernel.block_threads} exceeds target `{target.id}` limit of {target.max_threads_per_block} threads.",
                span=kernel.span,
            )
        )
    if kernel.uses_block_reduce:
        w = target.subgroup_width
        if kernel.block_threads % w != 0 or (kernel.block_threads // w) > w:
            diagnostics.append(
                Diagnostic(
                    code="Z1104",
                    category="target",
                    message=(
                        f"Workgroup reduction (`block_sum`/`block_max`) requires block threads ({kernel.block_threads}) "
                        f"to be a multiple of target `{target.id}` subgroup width ({w}) with <= {w} subgroups."
                    ),
                    span=kernel.span,
                )
            )

    sat_status, _, smt_sat = check_unsat_or_witness(
        z3,
        base_constraints,
        tracked_base_ints,
        real_vars,
        timeout_ms=timeout_ms,
        obligation_name="requires_satisfiable",
    )
    smt_queries["requires_satisfiable"] = smt_sat
    if sat_status == "unsat":
        diagnostics.append(
            Diagnostic(
                code="Z1501",
                category="contract",
                message="Kernel `requires(...)` constraints are contradictory (no valid launch exists).",
                span=kernel.span,
                help="Remove conflicting bounds in `requires(...)` so at least one launch shape is satisfiable.",
            )
        )
    else:
        for ax, g_expr in enumerate(kernel.grid):
            _check_int_expr_safety(g_expr, [], dict(dim_vars), dim_vars, constraints_override=pre_launch_constraints)
            g_z3 = _encode_int_expr(z3, g_expr, dim_vars, bid_vars, tid_vars)
            qname = _next_q(f"grid_pos_ax{ax}")
            st_g, witness_g, smt_g = check_unsat_or_witness(
                z3,
                pre_launch_constraints + [g_z3 <= 0],
                dict(dim_vars),
                minimize_keys=list(dim_vars.keys()),
                timeout_ms=timeout_ms,
                obligation_name=qname,
            )
            smt_queries[qname] = smt_g
            if st_g == "sat":
                diagnostics.append(
                    Diagnostic(
                        code="Z1105",
                        category="target",
                        message=f"Grid axis {ax} (`{format_expr(g_expr)}`) may be <= 0 under `requires(...)`.",
                        span=g_expr.span,
                        counterexample=witness_g,
                        help="Strengthen `requires(...)` so every grid dimension is strictly positive (> 0).",
                    )
                )

    # Pass B (Part 1): Static shared-memory budget check
    user_shared_bytes = sum(s.total_bytes for s in kernel.shared_allocs)
    if kernel.uses_block_reduce:
        reduction_scratch_bytes = (
            kernel.block_threads * 4
            if target.backend == "vulkan"
            else (kernel.block_threads // target.subgroup_width) * 4
        )
    else:
        reduction_scratch_bytes = 0
    mma_scratch_bytes = 0
    if kernel.uses_tile_mma and target.backend == "metal":
        mma_scratch_bytes += 3072
    if kernel.uses_tile_mma64x128:
        if target.backend == "hip":
            mma_scratch_bytes += 24576
        elif target.backend == "metal":
            mma_scratch_bytes += 12288
    total_shared_bytes = user_shared_bytes + reduction_scratch_bytes + mma_scratch_bytes
    if total_shared_bytes > target.static_shared_limit:
        shared_bounds_ok = False
        diagnostics.append(
            Diagnostic(
                code="Z1102",
                category="shared_memory",
                message="Static shared-memory / LDS budget exceeded.",
                span=kernel.shared_allocs[-1].span if kernel.shared_allocs else kernel.span,
                details={
                    "requested": f"{total_shared_bytes:,} bytes (user={user_shared_bytes:,}, reduction_scratch={reduction_scratch_bytes:,}, mma_scratch={mma_scratch_bytes:,})",
                    "permitted": f"{target.static_shared_limit:,} bytes",
                    "excess": f"{total_shared_bytes - target.static_shared_limit:,} bytes",
                    "target_profile": target.id,
                },
                help="Reduce shared tile dimensions or use a smaller block configuration.",
            )
        )

    tensors = kernel.tensor_params()
    shared_map = kernel.shared_map()

    # Determine max dim upper bounds via Z3 Optimize for numerical interval analysis
    dim_upper_bounds: dict[str, int | None] = {}
    for dname, dvar in dim_vars.items():
        try:
            opt = z3.Optimize()
            opt.set("timeout", 600)
            for c in base_constraints:
                opt.add(c)
            h = opt.maximize(dvar)
            if opt.check() == z3.sat:
                upper = opt.upper(h)
                dim_upper_bounds[dname] = int(upper.as_long())
            else:
                dim_upper_bounds[dname] = None
        except Exception:
            dim_upper_bounds[dname] = None

    # Scalar f32 parameter intervals derived via Z3 Real queries + Optimize upper/lower bounds
    def _z3_real_bound_to_float(val: Any) -> float | None:
        try:
            if z3.is_rational_value(val):
                return float(val.numerator_as_long()) / float(val.denominator_as_long())
            if hasattr(val, "as_decimal"):
                txt = str(val.as_decimal(20)).rstrip("?")
                return float(txt)
        except Exception:
            return None
        return None

    f32_env_init: dict[str, _FloatBounds] = {}
    for pname, rvar in real_vars.items():
        st_pos, _, _ = check_unsat_or_witness(
            z3, base_constraints + [rvar <= 0], tracked_base_ints, real_vars, timeout_ms=timeout_ms, obligation_name=f"{pname}_pos"
        )
        strictly_pos = st_pos == "unsat"
        st_nonneg, _, _ = check_unsat_or_witness(
            z3, base_constraints + [rvar < 0], tracked_base_ints, real_vars, timeout_ms=timeout_ms, obligation_name=f"{pname}_nonneg"
        )
        nonneg = st_nonneg == "unsat"
        is_fin = pname in finite_scalars

        hi = float("inf")
        try:
            opt_hi = z3.Optimize()
            opt_hi.set("timeout", 600)
            for c in base_constraints:
                opt_hi.add(c)
            h_u = opt_hi.maximize(rvar)
            if opt_hi.check() == z3.sat:
                uv = opt_hi.upper_values(h_u)
                # upper_values returns (inf_coeff, finite_val, eps_coeff)
                if str(uv[0]) == "0":
                    fval = _z3_real_bound_to_float(uv[1])
                    if fval is not None and math.isfinite(fval):
                        hi = _f32_up(fval)
        except Exception:
            pass
        if math.isinf(hi):
            for ub_thresh in (0.125, 0.25, 0.5, 1.0, 2.0, 16.0, 1024.0, 1e6):
                st_ub, _, _ = check_unsat_or_witness(
                    z3,
                    base_constraints + [rvar > z3.RealVal(repr(ub_thresh))],
                    tracked_base_ints,
                    real_vars,
                    timeout_ms=timeout_ms,
                    obligation_name=f"{pname}_ub_{ub_thresh:g}",
                )
                if st_ub == "unsat":
                    hi = _f32_up(ub_thresh)
                    break

        if strictly_pos:
            lo = _F32_MIN_SUBNORMAL
            try:
                opt_lo = z3.Optimize()
                opt_lo.set("timeout", 600)
                for c in base_constraints:
                    opt_lo.add(c)
                h_l = opt_lo.minimize(rvar)
                if opt_lo.check() == z3.sat:
                    lv = opt_lo.lower_values(h_l)
                    if str(lv[0]) == "0":
                        fval = _z3_real_bound_to_float(lv[1])
                        if fval is not None and fval > 0.0:
                            lo = _f32_down(fval)
            except Exception:
                pass
            if lo <= _F32_MIN_SUBNORMAL:
                for thresh in (1e-6, 1e-12, 1e-30):
                    st_t, _, _ = check_unsat_or_witness(
                        z3,
                        base_constraints + [rvar < z3.RealVal(repr(thresh))],
                        tracked_base_ints,
                        real_vars,
                        timeout_ms=timeout_ms,
                        obligation_name=f"{pname}_lb_{thresh:g}",
                    )
                    if st_t == "unsat":
                        lo = _f32_down(thresh)
                        break
        else:
            lo = 0.0 if nonneg else float("-inf")
        f32_env_init[pname] = _FloatBounds(
            lo=lo,
            hi=hi,
            may_nan=not is_fin,
            may_inf=(not is_fin) or math.isinf(hi) or math.isinf(lo),
            strictly_pos=strictly_pos and lo > 0.0,
            may_zero=(not strictly_pos) or lo <= 0.0,
        )

    loop_stack: list[tuple[str, Expr, Expr, int]] = []
    loop_counter = 0
    shared_fbounds: dict[str, _FloatBounds] = {}

    def _eval_float_bounds(
        expr: Expr,
        fenv: dict[str, _FloatBounds],
        *,
        path_z3: list[Any] | None = None,
        cur_int_env: dict[str, Any] | None = None,
    ) -> _FloatBounds:
        nonlocal numeric_ok
        if isinstance(expr, FloatLit):
            v = _f32_round(expr.value)
            return _FloatBounds(
                lo=v, hi=v, may_nan=math.isnan(v), may_inf=math.isinf(v), strictly_pos=(v > 0.0), may_zero=(v == 0.0)
            )
        if isinstance(expr, VarRef):
            if expr.name in fenv:
                return fenv[expr.name]
            return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=True, may_inf=True, strictly_pos=False, may_zero=True)
        if isinstance(expr, CastF32):
            env_i = dim_vars if cur_int_env is None else cur_int_env
            p_z3 = [] if path_z3 is None else path_z3
            if isinstance(expr.value, VarRef) and expr.value.name in env_i:
                dname = expr.value.name
                dvar = env_i[dname]
                st_pos, _, _ = check_unsat_or_witness(
                    z3,
                    base_constraints + p_z3 + [dvar <= 0],
                    tracked_base_ints,
                    real_vars,
                    timeout_ms=timeout_ms,
                    obligation_name=_next_q(f"{dname}_gt0"),
                )
                if st_pos == "unsat":
                    lo_val = 1.0
                    strict_p = True
                    may_z = False
                else:
                    st_nn, _, _ = check_unsat_or_witness(
                        z3,
                        base_constraints + p_z3 + [dvar < 0],
                        tracked_base_ints,
                        real_vars,
                        timeout_ms=timeout_ms,
                        obligation_name=_next_q(f"{dname}_ge0"),
                    )
                    lo_val = 0.0 if st_nn == "unsat" else float(_MIN_ABI_SIGNED)
                    strict_p = False
                    may_z = True
                ub = dim_upper_bounds.get(dname)
                return _FloatBounds(
                    lo=_f32_down(lo_val),
                    hi=_f32_up(float(ub) if ub is not None else float(_MAX_ABI_DIM)),
                    may_nan=False,
                    may_inf=False,
                    strictly_pos=strict_p,
                    may_zero=may_z,
                )
            try:
                iv = _encode_int_expr(z3, expr.value, env_i, bid_vars, tid_vars)
                st_nn, _, _ = check_unsat_or_witness(
                    z3,
                    base_constraints + p_z3 + [iv < 0],
                    tracked_base_ints,
                    real_vars,
                    timeout_ms=timeout_ms,
                    obligation_name=_next_q("castf32_ge0"),
                )
                lo_val = 0.0 if st_nn == "unsat" else float(_I64_MIN)
            except ValueError:
                lo_val = float(_I64_MIN)
            return _FloatBounds(
                lo=_f32_down(lo_val),
                hi=_f32_up(float(_I64_MAX)),
                may_nan=False,
                may_inf=False,
                strictly_pos=False,
                may_zero=True,
            )
        if isinstance(expr, (GlobalLoad, Load4Expr)):
            if expr.tensor in bounded_tensors:
                lim = _f32_up(bounded_tensors[expr.tensor])
                return _FloatBounds(lo=-lim, hi=lim, may_nan=False, may_inf=False, strictly_pos=False, may_zero=True)
            return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=True, may_inf=True, strictly_pos=False, may_zero=True)
        if isinstance(expr, SharedLoad):
            if expr.array in shared_fbounds:
                return shared_fbounds[expr.array]
            return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=True, may_inf=True, strictly_pos=False, may_zero=True)
        if isinstance(expr, SelectExpr):
            _check_float_subexprs(expr.cond, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            tb = _eval_float_bounds(expr.then_expr, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            eb = _eval_float_bounds(expr.else_expr, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            return _join_float_bounds(tb, eb)
        if isinstance(expr, Dot4Expr):
            lb = _eval_float_bounds(expr.left, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            rb = _eval_float_bounds(expr.right, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            same_self = (
                isinstance(expr.left, VarRef)
                and isinstance(expr.right, VarRef)
                and expr.left.name == expr.right.name
            )
            max_abs_raw = max(abs(lb.lo), abs(lb.hi)) * max(abs(rb.lo), abs(rb.hi)) * 4.0
            max_abs = _f32_up(max_abs_raw)
            ovf = math.isinf(max_abs) or max_abs > _F32_MAX or not (lb.is_finite() and rb.is_finite())
            return _FloatBounds(
                lo=0.0 if same_self else -max_abs,
                hi=max_abs,
                may_nan=lb.may_nan or rb.may_nan,
                may_inf=ovf,
                strictly_pos=False,
                may_zero=True,
            )
        if isinstance(expr, Vec4MaxExpr):
            return _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
        if isinstance(expr, Vec4SumExpr):
            vb = _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            lo = _f32_down(vb.lo * 4.0) if math.isfinite(vb.lo) else float("-inf")
            hi = _f32_up(vb.hi * 4.0) if math.isfinite(vb.hi) else float("inf")
            ovf = math.isinf(lo) or math.isinf(hi) or not vb.is_finite()
            return _FloatBounds(
                lo=lo,
                hi=hi,
                may_nan=vb.may_nan,
                may_inf=ovf,
                strictly_pos=vb.strictly_pos and (not ovf) and lo > 0.0,
                may_zero=vb.may_zero or lo <= 0.0,
            )
        if isinstance(expr, BlockSumExpr):
            vb = _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            scale = float(kernel.block_threads)
            lo = _f32_down(vb.lo * scale) if math.isfinite(vb.lo) else float("-inf")
            hi = _f32_up(vb.hi * scale) if math.isfinite(vb.hi) else float("inf")
            ovf = math.isinf(lo) or math.isinf(hi) or not vb.is_finite()
            return _FloatBounds(
                lo=lo,
                hi=hi,
                may_nan=vb.may_nan,
                may_inf=ovf,
                strictly_pos=vb.strictly_pos and (not ovf) and lo > 0.0,
                may_zero=vb.may_zero or lo <= 0.0,
            )
        if isinstance(expr, BlockMaxExpr):
            vb = _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            return _FloatBounds(
                lo=vb.lo,
                hi=vb.hi,
                may_nan=vb.may_nan,
                may_inf=vb.may_inf,
                strictly_pos=vb.strictly_pos,
                may_zero=vb.may_zero,
            )
        if isinstance(expr, ExpExpr):
            vb = _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            if vb.may_nan or vb.may_inf or vb.hi > 88.0:
                numeric_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1302",
                        category="numerics",
                        message="Argument to `exp(...)` may overflow IEEE-754 binary32 (`> 88.0`) or be NaN/Inf.",
                        span=expr.span,
                        details={"argument": format_expr(expr.value), "estimated_upper_bound": vb.hi},
                        help="Shift logits by `block_max` and clamp with `min(x - m, 0.0)` or tighten `bounded(...)`.",
                    )
                )
                return _FloatBounds(lo=0.0, hi=float("inf"), may_nan=vb.may_nan, may_inf=True, strictly_pos=False, may_zero=True)
            lo = _f32_down(math.exp(max(vb.lo, -104.0))) if vb.lo > -104.0 else 0.0
            hi = _f32_up(math.exp(vb.hi))
            strict_p = (vb.lo >= -87.0) and (lo > 0.0) and math.isfinite(hi)
            return _FloatBounds(
                lo=lo,
                hi=hi,
                may_nan=False,
                may_inf=math.isinf(hi),
                strictly_pos=strict_p,
                may_zero=not strict_p,
            )
        if isinstance(expr, LogExpr):
            vb = _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            if vb.may_nan or vb.may_zero or (not vb.strictly_pos) or vb.lo <= 0.0:
                numeric_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1302",
                        category="numerics",
                        message="Argument to `log(...)` may be <= 0.0 or NaN.",
                        span=expr.span,
                        details={"argument": format_expr(expr.value), "estimated_lower_bound": vb.lo},
                        help="Prove the `log(...)` argument is strictly positive (e.g., `+ eps` with `requires(eps > 0.0)`).",
                    )
                )
                return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=True, may_inf=True, strictly_pos=False, may_zero=True)
            lo = _f32_down(math.log(vb.lo))
            hi = _f32_up(math.log(vb.hi)) if math.isfinite(vb.hi) else float("inf")
            return _FloatBounds(
                lo=lo,
                hi=hi,
                may_nan=False,
                may_inf=math.isinf(lo) or math.isinf(hi),
                strictly_pos=lo > 0.0,
                may_zero=lo <= 0.0 <= hi,
            )
        if isinstance(expr, (SinExpr, CosExpr)):
            vb = _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            if vb.may_nan or vb.may_inf:
                return _FloatBounds(lo=-1.0, hi=1.0, may_nan=True, may_inf=False, strictly_pos=False, may_zero=True)
            return _FloatBounds(lo=-1.0, hi=1.0, may_nan=False, may_inf=False, strictly_pos=False, may_zero=True)
        if isinstance(expr, AbsExpr):
            vb = _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            if vb.may_nan or vb.may_inf:
                return _FloatBounds(lo=0.0, hi=float("inf"), may_nan=vb.may_nan, may_inf=vb.may_inf, strictly_pos=False, may_zero=True)
            lo = 0.0 if (vb.lo <= 0.0 <= vb.hi) else min(abs(vb.lo), abs(vb.hi))
            hi = max(abs(vb.lo), abs(vb.hi))
            return _FloatBounds(lo=lo, hi=hi, may_nan=False, may_inf=False, strictly_pos=lo > 0.0, may_zero=lo <= 0.0)
        if isinstance(expr, MaxExpr):
            lb = _eval_float_bounds(expr.left, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            rb = _eval_float_bounds(expr.right, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            lo = max(lb.lo, rb.lo)
            hi = max(lb.hi, rb.hi)
            may_nan = lb.may_nan or rb.may_nan
            may_inf = lb.may_inf or rb.may_inf or math.isinf(lo) or math.isinf(hi)
            strict_p = (not may_nan) and (lo > 0.0) and (not may_inf)
            return _FloatBounds(lo=lo, hi=hi, may_nan=may_nan, may_inf=may_inf, strictly_pos=strict_p, may_zero=not strict_p)
        if isinstance(expr, MinExpr):
            lb = _eval_float_bounds(expr.left, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            rb = _eval_float_bounds(expr.right, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            lo = min(lb.lo, rb.lo)
            hi = min(lb.hi, rb.hi)
            may_nan = lb.may_nan or rb.may_nan
            may_inf = lb.may_inf or rb.may_inf or math.isinf(lo) or math.isinf(hi)
            strict_p = (not may_nan) and (lo > 0.0) and (not may_inf)
            return _FloatBounds(lo=lo, hi=hi, may_nan=may_nan, may_inf=may_inf, strictly_pos=strict_p, may_zero=not strict_p)
        if isinstance(expr, SqrtExpr):
            vb = _eval_float_bounds(expr.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            if vb.may_nan or vb.lo < 0.0:
                numeric_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1302",
                        category="numerics",
                        message="Argument to `sqrt(...)` may be negative or NaN.",
                        span=expr.span,
                        details={"argument": format_expr(expr.value), "estimated_lower_bound": vb.lo},
                        help="Ensure all terms inside `sqrt(...)` are nonnegative and add `requires(eps > 0.0)`.",
                    )
                )
            lo = _f32_down(math.sqrt(max(0.0, vb.lo))) if math.isfinite(vb.lo) else 0.0
            hi = _f32_up(math.sqrt(vb.hi)) if (math.isfinite(vb.hi) and vb.hi >= 0.0) else float("inf")
            return _FloatBounds(
                lo=lo,
                hi=hi,
                may_nan=vb.may_nan or vb.lo < 0.0,
                may_inf=vb.may_inf or math.isinf(hi),
                strictly_pos=vb.strictly_pos and vb.is_finite() and lo > 0.0,
                may_zero=(not vb.strictly_pos) or vb.may_zero or lo <= 0.0,
            )
        if isinstance(expr, UnaryOp) and expr.op == "-":
            vb = _eval_float_bounds(expr.operand, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            return _FloatBounds(
                lo=-vb.hi,
                hi=-vb.lo,
                may_nan=vb.may_nan,
                may_inf=vb.may_inf,
                strictly_pos=(-vb.hi > 0.0) and (not vb.may_nan),
                may_zero=vb.may_zero,
            )
        if isinstance(expr, BinOp):
            lb = _eval_float_bounds(expr.left, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            rb = _eval_float_bounds(expr.right, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            if expr.op == "+":
                if not (lb.is_finite() and rb.is_finite()):
                    return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=lb.may_nan or rb.may_nan or True, may_inf=True, strictly_pos=False, may_zero=True)
                lo = _f32_down(lb.lo + rb.lo)
                hi = _f32_up(lb.hi + rb.hi)
                ovf = math.isinf(lo) or math.isinf(hi)
                strict_pos = (lo > 0.0) and (not ovf)
                return _FloatBounds(
                    lo=lo,
                    hi=hi,
                    may_nan=lb.may_nan or rb.may_nan,
                    may_inf=ovf,
                    strictly_pos=strict_pos,
                    may_zero=not strict_pos,
                )
            if expr.op == "-":
                if not (lb.is_finite() and rb.is_finite()):
                    return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=lb.may_nan or rb.may_nan or True, may_inf=True, strictly_pos=False, may_zero=True)
                lo = _f32_down(lb.lo - rb.hi)
                hi = _f32_up(lb.hi - rb.lo)
                ovf = math.isinf(lo) or math.isinf(hi)
                strict_pos = (lo > 0.0) and (not ovf)
                return _FloatBounds(
                    lo=lo,
                    hi=hi,
                    may_nan=lb.may_nan or rb.may_nan,
                    may_inf=ovf,
                    strictly_pos=strict_pos,
                    may_zero=(lo <= 0.0 <= hi) or (not strict_pos),
                )
            if expr.op == "*":
                if not (lb.is_finite() and rb.is_finite()):
                    return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=True, may_inf=True, strictly_pos=False, may_zero=True)
                cands = [lb.lo * rb.lo, lb.lo * rb.hi, lb.hi * rb.lo, lb.hi * rb.hi]
                if any(math.isnan(c) for c in cands):
                    return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=True, may_inf=True, strictly_pos=False, may_zero=True)
                lo = _f32_down(min(cands))
                hi = _f32_up(max(cands))
                ovf = math.isinf(lo) or math.isinf(hi)
                strict_pos = (lo > 0.0) and (not ovf)
                return _FloatBounds(
                    lo=lo,
                    hi=hi,
                    may_nan=False,
                    may_inf=ovf,
                    strictly_pos=strict_pos,
                    may_zero=(lo <= 0.0 <= hi) or (not strict_pos),
                )
            if expr.op == "/":
                if rb.may_zero or rb.may_nan or (rb.lo <= 0.0 <= rb.hi and not rb.strictly_pos):
                    numeric_ok = False
                    extra_w: list[Any] = []
                    if "eps" in real_vars:
                        extra_w.append(real_vars["eps"] == 0)
                    _, witness, smt_w = check_unsat_or_witness(
                        z3,
                        base_constraints + extra_w,
                        tracked_base_ints,
                        real_vars,
                        minimize_keys=min_dims,
                        timeout_ms=timeout_ms,
                        obligation_name=_next_q("div_zero"),
                    )
                    smt_queries["numeric_div_zero"] = smt_w
                    ce: dict[str, Any] = dict(witness) if witness else {}
                    for tname, tp in tensors.items():
                        if tp.access == "In":
                            ce[f"{tname}[...]"] = "0.0f"
                    diagnostics.append(
                        Diagnostic(
                            code="Z1301",
                            category="numerics",
                            message="Floating-point division denominator may be zero.",
                            span=expr.span,
                            details={
                                "expression": format_expr(expr),
                                "denominator": format_expr(expr.right),
                            },
                            counterexample=ce if ce else None,
                            help="Add `requires(eps > 0.0)` (or prove denominator strictly nonzero).",
                        )
                    )
                if rb.strictly_pos and lb.is_finite() and rb.is_finite() and rb.lo > 0.0:
                    lo = _f32_down(lb.lo / rb.hi) if rb.hi > 0.0 else 0.0
                    hi = _f32_up(lb.hi / rb.lo)
                    ovf = math.isinf(lo) or math.isinf(hi)
                    strict_pos = lb.strictly_pos and rb.strictly_pos and (not ovf) and lo > 0.0
                    return _FloatBounds(
                        lo=lo,
                        hi=hi,
                        may_nan=False,
                        may_inf=ovf,
                        strictly_pos=strict_pos,
                        may_zero=(not strict_pos) or lb.may_zero,
                    )
                return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=True, may_inf=True, strictly_pos=False, may_zero=True)
        return _FloatBounds(lo=float("-inf"), hi=float("inf"), may_nan=True, may_inf=True, strictly_pos=False, may_zero=True)

    def _check_float_subexprs(
        expr: Expr,
        fenv: dict[str, _FloatBounds],
        *,
        path_z3: list[Any] | None = None,
        cur_int_env: dict[str, Any] | None = None,
    ) -> None:
        """Ensure float domain checks (`Z1301`/`Z1302`) run on ALL f32/vec4_f32 subexpressions, even inside bool conditions."""
        if expr.ty in ("f32", "vec4_f32"):
            _eval_float_bounds(expr, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            return
        if isinstance(expr, BinOp):
            _check_float_subexprs(expr.left, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            _check_float_subexprs(expr.right, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
        elif isinstance(expr, UnaryOp):
            _check_float_subexprs(expr.operand, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
        elif isinstance(expr, SelectExpr):
            _check_float_subexprs(expr.cond, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            _check_float_subexprs(expr.then_expr, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            _check_float_subexprs(expr.else_expr, fenv, path_z3=path_z3, cur_int_env=cur_int_env)

    def _recheck_float_stmts(
        stmts: tuple[Stmt, ...],
        fenv: dict[str, _FloatBounds],
        *,
        path_z3: list[Any],
        cur_int_env: dict[str, Any],
    ) -> None:
        """Second-pass float interval verification under widened loop-invariant bounds."""
        for st in stmts:
            if isinstance(st, AssignStmt):
                if st.value.ty in ("f32", "vec4_f32"):
                    fenv[st.target] = _eval_float_bounds(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                else:
                    _check_float_subexprs(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            elif isinstance(st, SharedStoreStmt):
                _check_float_subexprs(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                sv_fb = _eval_float_bounds(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                if st.array in shared_fbounds:
                    shared_fbounds[st.array] = _join_float_bounds(shared_fbounds[st.array], sv_fb)
                else:
                    shared_fbounds[st.array] = sv_fb
            elif isinstance(st, (GlobalStoreStmt, Store4Stmt)):
                _check_float_subexprs(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
            elif isinstance(st, IfStmt):
                _check_float_subexprs(st.cond, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                tf = dict(fenv)
                ef = dict(fenv)
                _recheck_float_stmts(st.then_body, tf, path_z3=path_z3, cur_int_env=cur_int_env)
                _recheck_float_stmts(st.else_body, ef, path_z3=path_z3, cur_int_env=cur_int_env)
                for k in list(fenv.keys()):
                    if tf.get(k) != fenv[k] or ef.get(k) != fenv[k]:
                        fenv[k] = _join_float_bounds(tf.get(k, fenv[k]), ef.get(k, fenv[k]))
            elif isinstance(st, ForStmt):
                _recheck_float_stmts(st.body, dict(fenv), path_z3=path_z3, cur_int_env=cur_int_env)

    def _check_global_access(
        tensor_name: str,
        indices: tuple[Expr, ...],
        span: Span,
        path_z3: list[Any],
        tracked_ints: dict[str, Any],
        cur_int_env: dict[str, Any],
        *,
        vec_width: int = 1,
    ) -> None:
        nonlocal global_bounds_ok, alignment_ok, used_vector_ops
        tp = tensors[tensor_name]
        if vec_width > 1:
            used_vector_ops = True
        for ie in indices:
            _check_int_expr_safety(ie, path_z3, tracked_ints, cur_int_env)
        try:
            idx_z3 = [_encode_int_expr(z3, ie, cur_int_env, bid_vars, tid_vars) for ie in indices]
        except ValueError:
            global_bounds_ok = False
            diagnostics.append(
                Diagnostic(
                    code="Z1001",
                    category="global_bounds",
                    message=f"Cannot prove global bounds on `{tensor_name}` due to non-symbolic index expression.",
                    span=span,
                )
            )
            return
        dims_z3 = [_dim_z3(z3, d, dim_vars) for d in tp.shape]

        for ax, (iv, dv) in enumerate(zip(idx_z3, dims_z3, strict=True)):
            extra = (vec_width - 1) if (ax == tp.rank - 1 and vec_width > 1) else 0
            neg_obligation = z3.Or(iv < 0, iv + extra >= dv)
            qname = _next_q(f"gbounds_{tensor_name}_ax{ax}")
            st, witness, smt2 = check_unsat_or_witness(
                z3,
                base_constraints + path_z3 + [neg_obligation],
                tracked_ints,
                minimize_keys=min_dims + [k for k in tracked_ints if k not in min_dims],
                timeout_ms=timeout_ms,
                obligation_name=qname,
            )
            smt_queries[qname] = smt2
            if st == "sat":
                global_bounds_ok = False
                code = "Z1202" if vec_width > 1 else "Z1001"
                diagnostics.append(
                    Diagnostic(
                        code=code,
                        category="global_bounds",
                        message=(
                            f"Vector load/store (`vec{vec_width}`) on `{tensor_name}` may exceed tensor shape."
                            if vec_width > 1
                            else f"Global tensor access on `{tensor_name}` may exceed its shape."
                        ),
                        span=span,
                        details={
                            "tensor": tensor_name,
                            "shape": f"[{', '.join(d.format() for d in tp.shape)}]",
                            "failing_axis": ax,
                            "index_expr": format_expr(indices[ax]),
                        },
                        counterexample=witness,
                        help="Tighten the index guard (e.g., use `<` instead of `<=`) or add a `requires(...)` divisibility clause.",
                    )
                )

        # Pass B2: Symbolic multi-dimensional stride/offset i64 overflow check for 3D/4D+ tensors
        if tp.rank >= 3:
            lin_stride = idx_z3[0]
            for ax in range(1, tp.rank):
                lin_stride = lin_stride * dims_z3[ax] + idx_z3[ax]
            extra_tail = (vec_width - 1) if vec_width > 1 else 0
            byte_off = (lin_stride + extra_tail) * tp.elem_bytes
            qname = _next_q(f"stride_ovf_{tensor_name}")
            st, witness, smt2 = check_unsat_or_witness(
                z3,
                base_constraints + path_z3 + [z3.Or(lin_stride < 0, byte_off > _I64_MAX)],
                tracked_ints,
                minimize_keys=min_dims,
                timeout_ms=timeout_ms,
                obligation_name=qname,
            )
            smt_queries[qname] = smt2
            if st == "sat":
                global_bounds_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1002",
                        category="overflow",
                        message=(
                            f"Multi-dimensional linear stride byte offset on rank-{tp.rank} tensor `{tensor_name}` "
                            "may overflow signed 64-bit integer range."
                        ),
                        span=span,
                        details={
                            "tensor": tensor_name,
                            "shape": f"[{', '.join(d.format() for d in tp.shape)}]",
                            "rank": tp.rank,
                        },
                        counterexample=witness,
                        help="Add upper bounds on batch/head/sequence dimensions in `requires(...)` so the strided offset fits in i64.",
                    )
                )

        # Pass C: 16-byte vector alignment check for load4/store4
        if vec_width == 4:
            lin_off = idx_z3[0]
            for ax in range(1, tp.rank):
                lin_off = lin_off * dims_z3[ax] + idx_z3[ax]
            qname = _next_q(f"align4_{tensor_name}")
            st, witness, smt2 = check_unsat_or_witness(
                z3,
                base_constraints + path_z3 + [(lin_off % 4) != 0],
                tracked_ints,
                minimize_keys=min_dims,
                timeout_ms=timeout_ms,
                obligation_name=qname,
            )
            smt_queries[qname] = smt2
            if st == "sat":
                alignment_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1201",
                        category="alignment",
                        message=f"Vector access (`load4`/`store4`) on `{tensor_name}` requires 16-byte alignment (element offset % 4 == 0).",
                        span=span,
                        details={
                            "tensor": tensor_name,
                            "required_alignment": "16 bytes (4 x f32)",
                            "last_index_expr": format_expr(indices[-1]),
                        },
                        counterexample=witness,
                        help="Ensure the innermost dimension and vector index are multiples of 4.",
                    )
                )

    def _check_shared_access(
        array_name: str,
        indices: tuple[Expr, ...],
        span: Span,
        path_z3: list[Any],
        tracked_ints: dict[str, Any],
        cur_int_env: dict[str, Any],
    ) -> None:
        nonlocal shared_bounds_ok
        sh = shared_map[array_name]
        for ie in indices:
            _check_int_expr_safety(ie, path_z3, tracked_ints, cur_int_env)
        try:
            idx_z3 = [_encode_int_expr(z3, ie, cur_int_env, bid_vars, tid_vars) for ie in indices]
        except ValueError:
            shared_bounds_ok = False
            diagnostics.append(
                Diagnostic(
                    code="Z1101",
                    category="shared_bounds",
                    message=f"Cannot prove shared-memory bounds on `{array_name}` due to non-symbolic index expression.",
                    span=span,
                )
            )
            return
        for ax, (iv, dim_sz) in enumerate(zip(idx_z3, sh.shape, strict=True)):
            qname = _next_q(f"sbounds_{array_name}_ax{ax}")
            st, witness, smt2 = check_unsat_or_witness(
                z3,
                base_constraints + path_z3 + [z3.Or(iv < 0, iv >= dim_sz)],
                tracked_ints,
                minimize_keys=min_dims,
                timeout_ms=timeout_ms,
                obligation_name=qname,
            )
            smt_queries[qname] = smt2
            if st == "sat":
                shared_bounds_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1101",
                        category="shared_bounds",
                        message=f"Shared-memory access on `{array_name}` may exceed declared tile bounds.",
                        span=span,
                        details={
                            "shared_buffer": array_name,
                            "shape": str(list(sh.shape)),
                            "failing_axis": ax,
                            "index_expr": format_expr(indices[ax]),
                        },
                        counterexample=witness,
                        help="Ensure shared-memory index stays within `0 <= idx < dim`.",
                    )
                )

    def _build_two_thread_base(t1: list[Any], t2: list[Any]) -> list[Any]:
        c_two: list[Any] = list(pre_launch_constraints)
        for ax, g_expr in enumerate(kernel.grid):
            g_z3 = _encode_int_expr(z3, g_expr, dim_vars, bid_vars, t1)
            c_two.append(bid_vars[ax] >= 0)
            c_two.append(bid_vars[ax] < g_z3)
        for ax, b_dim in enumerate(kernel.block):
            c_two.append(t1[ax] >= 0)
            c_two.append(t1[ax] < b_dim)
            c_two.append(t2[ax] >= 0)
            c_two.append(t2[ax] < b_dim)
        return c_two

    def _check_barrier_uniformity(
        span: Span,
        non_uniform_conds: list[Expr],
        non_uniform_loops: list[tuple[Expr, Expr]],
        assign_map: dict[str, Expr],
        label: str,
    ) -> None:
        nonlocal uniformity_ok
        if not non_uniform_conds and not non_uniform_loops:
            return
        t1 = [z3.Int(f"thread1_{ax}") for ax in range(len(kernel.block))]
        t2 = [z3.Int(f"thread2_{ax}") for ax in range(len(kernel.block))]
        c_two = _build_two_thread_base(t1, t2)

        env1: dict[str, Any] = dict(dim_vars)
        env2: dict[str, Any] = dict(dim_vars)
        for lvar, lstart, lstop, lstep in loop_stack:
            q = z3.Int(f"_uni_q_{lvar}")
            c_two.append(q >= 0)
            try:
                s1 = _encode_int_expr(z3, lstart, env1, bid_vars, t1)
                e1 = _encode_int_expr(z3, lstop, env1, bid_vars, t1)
                v1 = s1 + lstep * q
                c_two.append(v1 < e1)
                env1[lvar] = v1
                env2[lvar] = v1
            except ValueError:
                pass
        for k, rhs in assign_map.items():
            try:
                env1[k] = _encode_int_expr(z3, rhs, env1, bid_vars, t1)
                env2[k] = _encode_int_expr(z3, rhs, env2, bid_vars, t2)
            except ValueError:
                pass

        tracked_two: dict[str, Any] = dict(dim_vars)
        for ax in range(len(t1)):
            tracked_two[f"thread_a.{['x', 'y'][ax]}"] = t1[ax]
            tracked_two[f"thread_b.{['x', 'y'][ax]}"] = t2[ax]

        for cond in non_uniform_conds:
            g1 = _encode_bool_expr(z3, cond, env1, real_vars, bid_vars, t1, allow_float_cmp=False)
            g2 = _encode_bool_expr(z3, cond, env2, real_vars, bid_vars, t2, allow_float_cmp=False)
            if g1 is None or g2 is None:
                uniformity_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1401",
                        category="synchronization",
                        message=f"Non-uniform workgroup barrier (`{label}`) inside thread-dependent branch.",
                        span=span,
                        details={"predicate": format_expr(cond), "workgroup_size": kernel.block_threads},
                        help=f"Move `{label}` outside the thread-dependent branch.",
                    )
                )
                return
            qname = _next_q("barrier_uniform")
            st, witness, smt2 = check_unsat_or_witness(
                z3,
                c_two + [g1, z3.Not(g2)],
                tracked_two,
                minimize_keys=list(dim_vars.keys()) + [f"thread_a.{['x', 'y'][ax]}" for ax in range(len(t1))],
                timeout_ms=timeout_ms,
                obligation_name=qname,
            )
            smt_queries[qname] = smt2
            if st == "sat":
                uniformity_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1401",
                        category="synchronization",
                        message=f"Non-uniform workgroup barrier (`{label}`) can deadlock on GPU hardware.",
                        span=span,
                        details={
                            "predicate": format_expr(cond),
                            "workgroup_size": kernel.block_threads,
                            "behavior": "thread_a enters barrier (predicate=true) while thread_b skips barrier (predicate=false)",
                        },
                        counterexample=witness,
                        help=f"Hoist `{label}` outside the thread-dependent branch so all threads participate uniformly.",
                    )
                )

        for s_expr, e_expr in non_uniform_loops:
            try:
                s1 = _encode_int_expr(z3, s_expr, env1, bid_vars, t1)
                e1 = _encode_int_expr(z3, e_expr, env1, bid_vars, t1)
                s2 = _encode_int_expr(z3, s_expr, env2, bid_vars, t2)
                e2 = _encode_int_expr(z3, e_expr, env2, bid_vars, t2)
            except ValueError:
                uniformity_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1401",
                        category="synchronization",
                        message=f"Non-uniform workgroup barrier (`{label}`) inside thread-dependent loop bounds.",
                        span=span,
                        details={"loop_bounds": f"range({format_expr(s_expr)}, {format_expr(e_expr)})"},
                        help=f"Make enclosing loop bounds workgroup-uniform before calling `{label}`.",
                    )
                )
                return
            diff_trip = z3.And(z3.Or(e1 > s1, e2 > s2), (e1 - s1) != (e2 - s2))
            qname = _next_q("barrier_loop_uniform")
            st, witness, smt2 = check_unsat_or_witness(
                z3,
                c_two + [diff_trip],
                tracked_two,
                minimize_keys=list(dim_vars.keys()) + [f"thread_a.{['x', 'y'][ax]}" for ax in range(len(t1))],
                timeout_ms=timeout_ms,
                obligation_name=qname,
            )
            smt_queries[qname] = smt2
            if st == "sat":
                uniformity_ok = False
                diagnostics.append(
                    Diagnostic(
                        code="Z1401",
                        category="synchronization",
                        message=f"Non-uniform workgroup barrier (`{label}`) inside loop with thread-dependent trip count.",
                        span=span,
                        details={
                            "loop_bounds": f"range({format_expr(s_expr)}, {format_expr(e_expr)})",
                            "workgroup_size": kernel.block_threads,
                            "behavior": "thread_a and thread_b execute different numbers of barrier iterations",
                        },
                        counterexample=witness,
                        help=f"Ensure enclosing loop start/stop expressions are workgroup-uniform when calling `{label}`.",
                    )
                )

    def _check_phase_races(phase_accesses: list[_SharedAccess], *, label: str = "same_phase") -> None:
        nonlocal race_ok
        writes = [a for a in phase_accesses if a.kind == "write"]
        if not writes:
            return
        for w in writes:
            for other in phase_accesses:
                if other is w or other.array != w.array:
                    continue
                t1 = [z3.Int(f"race_t1_{ax}") for ax in range(len(kernel.block))]
                t2 = [z3.Int(f"race_t2_{ax}") for ax in range(len(kernel.block))]
                c_r = _build_two_thread_base(t1, t2)
                c_r.append(z3.Or(*[t1[ax] != t2[ax] for ax in range(len(t1))]))

                lv1: dict[str, Any] = {}
                lv2: dict[str, Any] = {}
                try:
                    for lvar, lstart, lstop, lstep in w.loop_bounds:
                        q = z3.Int(f"_rq1_{lvar}")
                        c_r.append(q >= 0)
                        s_z = _subst_int_z3(z3, lstart, dim_vars, {}, lv1, bid_vars, t1)
                        e_z = _subst_int_z3(z3, lstop, dim_vars, {}, lv1, bid_vars, t1)
                        v_z = s_z + lstep * q
                        c_r.append(v_z < e_z)
                        lv1[lvar] = v_z
                    for lvar, lstart, lstop, lstep in other.loop_bounds:
                        q = z3.Int(f"_rq2_{lvar}")
                        c_r.append(q >= 0)
                        s_z = _subst_int_z3(z3, lstart, dim_vars, {}, lv2, bid_vars, t2)
                        e_z = _subst_int_z3(z3, lstop, dim_vars, {}, lv2, bid_vars, t2)
                        v_z = s_z + lstep * q
                        c_r.append(v_z < e_z)
                        lv2[lvar] = v_z

                    env_w = dict(dim_vars)
                    env_w.update(lv1)
                    for k, rhs in w.int_env_snapshot.items():
                        try:
                            env_w[k] = _encode_int_expr(z3, rhs, env_w, bid_vars, t1)
                        except ValueError:
                            pass
                    for pc in w.path_conds:
                        enc_pc = _encode_bool_expr(z3, pc, env_w, real_vars, bid_vars, t1, allow_float_cmp=False)
                        if enc_pc is not None:
                            c_r.append(enc_pc)

                    env_o = dict(dim_vars)
                    env_o.update(lv2)
                    for k, rhs in other.int_env_snapshot.items():
                        try:
                            env_o[k] = _encode_int_expr(z3, rhs, env_o, bid_vars, t2)
                        except ValueError:
                            pass
                    for pc in other.path_conds:
                        enc_pc = _encode_bool_expr(z3, pc, env_o, real_vars, bid_vars, t2, allow_float_cmp=False)
                        if enc_pc is not None:
                            c_r.append(enc_pc)

                    for iw, io in zip(w.indices, other.indices, strict=True):
                        ew = _subst_int_z3(z3, iw, dim_vars, w.int_env_snapshot, lv1, bid_vars, t1)
                        eo = _subst_int_z3(z3, io, dim_vars, other.int_env_snapshot, lv2, bid_vars, t2)
                        c_r.append(ew == eo)
                except ValueError:
                    race_ok = False
                    diagnostics.append(
                        Diagnostic(
                            code="Z1402",
                            category="synchronization",
                            message=f"Cannot prove race freedom on shared buffer `{w.array}` ({label}).",
                            span=other.span,
                            details={
                                "shared_buffer": w.array,
                                "conflict": f"write at line {w.span.line} may conflict with {other.kind} at line {other.span.line}",
                            },
                            help="Insert `sync_threads()` between shared-memory writes and cross-thread accesses.",
                        )
                    )
                    return

                tracked_r: dict[str, Any] = {}
                for ax in range(len(t1)):
                    tracked_r[f"writer_tid.{['x', 'y'][ax]}"] = t1[ax]
                    tracked_r[f"peer_tid.{['x', 'y'][ax]}"] = t2[ax]
                qname = _next_q(f"race_{w.array}_{label}")
                st, witness, smt2 = check_unsat_or_witness(
                    z3,
                    c_r,
                    tracked_r,
                    minimize_keys=list(tracked_r.keys()),
                    timeout_ms=timeout_ms,
                    obligation_name=qname,
                )
                smt_queries[qname] = smt2
                if st == "sat":
                    race_ok = False
                    diagnostics.append(
                        Diagnostic(
                            code="Z1402",
                            category="synchronization",
                            message=f"Unguarded cross-thread shared-memory race on `{w.array}` ({label}).",
                            span=other.span,
                            details={
                                "shared_buffer": w.array,
                                "conflict": f"write at line {w.span.line} conflicts with {other.kind} at line {other.span.line} without an intervening `sync_threads()`",
                            },
                            counterexample=witness,
                            help="Insert `sync_threads()` between shared-memory writes and cross-thread reads (and before overwriting in the next loop iteration).",
                        )
                    )
                    return

    def _walk_expr(
        expr: Expr,
        path_z3: list[Any],
        path_exprs: list[Expr],
        non_uniform_conds: list[Expr],
        non_uniform_loops: list[tuple[Expr, Expr]],
        tracked_ints: dict[str, Any],
        cur_int_env: dict[str, Any],
        cur_assign_map: dict[str, Expr],
        phase_accesses: list[_SharedAccess],
        fenv: dict[str, _FloatBounds],
    ) -> None:
        if isinstance(expr, GlobalLoad):
            _check_global_access(expr.tensor, expr.indices, expr.span, path_z3, tracked_ints, cur_int_env, vec_width=1)
        elif isinstance(expr, Load4Expr):
            _check_global_access(expr.tensor, expr.indices, expr.span, path_z3, tracked_ints, cur_int_env, vec_width=4)
        elif isinstance(expr, SharedLoad):
            _check_shared_access(expr.array, expr.indices, expr.span, path_z3, tracked_ints, cur_int_env)
            phase_accesses.append(
                _SharedAccess(
                    kind="read",
                    array=expr.array,
                    indices=expr.indices,
                    int_env_snapshot=dict(cur_assign_map),
                    loop_bounds=list(loop_stack),
                    path_conds=list(path_exprs),
                    span=expr.span,
                )
            )
        elif isinstance(expr, BlockSumExpr):
            _check_barrier_uniformity(expr.span, non_uniform_conds, non_uniform_loops, cur_assign_map, "block_sum")
            _walk_expr(
                expr.value,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
        elif isinstance(expr, BlockMaxExpr):
            _check_barrier_uniformity(expr.span, non_uniform_conds, non_uniform_loops, cur_assign_map, "block_max")
            _walk_expr(
                expr.value,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
        elif isinstance(expr, SelectExpr):
            _check_int_expr_safety(expr.cond, path_z3, tracked_ints, cur_int_env)
            _walk_expr(
                expr.cond,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
            c_z3 = _encode_bool_expr(
                z3, expr.cond, cur_int_env, real_vars, bid_vars, tid_vars, allow_float_cmp=False
            )
            t_path = path_z3 + ([c_z3] if c_z3 is not None else [])
            e_path = path_z3 + ([z3.Not(c_z3)] if c_z3 is not None else [])
            not_cond = UnaryOp(ty="bool", span=expr.cond.span, op="not", operand=expr.cond)
            _walk_expr(
                expr.then_expr,
                t_path,
                path_exprs + [expr.cond],
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
            _walk_expr(
                expr.else_expr,
                e_path,
                path_exprs + [not_cond],
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
        elif isinstance(expr, BinOp):
            if expr.left.ty in ("dim", "i32", "i64") and expr.right.ty in ("dim", "i32", "i64"):
                _check_int_expr_safety(expr, path_z3, tracked_ints, cur_int_env)
            _walk_expr(
                expr.left,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
            _walk_expr(
                expr.right,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
        elif isinstance(expr, CeilDivExpr):
            _check_int_expr_safety(expr, path_z3, tracked_ints, cur_int_env)
            _walk_expr(
                expr.num,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
        elif isinstance(expr, UnaryOp):
            if expr.ty in ("dim", "i32", "i64"):
                _check_int_expr_safety(expr, path_z3, tracked_ints, cur_int_env)
            _walk_expr(
                expr.operand,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
        elif isinstance(expr, (Dot4Expr, MaxExpr, MinExpr)):
            _walk_expr(
                expr.left,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
            _walk_expr(
                expr.right,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )
        elif isinstance(expr, (CastF32, SqrtExpr, ExpExpr, LogExpr, SinExpr, CosExpr, AbsExpr, Vec4MaxExpr, Vec4SumExpr)):
            if isinstance(expr, CastF32) and expr.value.ty in ("dim", "i32", "i64"):
                _check_int_expr_safety(expr.value, path_z3, tracked_ints, cur_int_env)
            _walk_expr(
                expr.value,
                path_z3,
                path_exprs,
                non_uniform_conds,
                non_uniform_loops,
                tracked_ints,
                cur_int_env,
                cur_assign_map,
                phase_accesses,
                fenv,
            )

    def _walk_stmts(
        stmts: tuple[Stmt, ...],
        path_z3: list[Any],
        path_exprs: list[Expr],
        non_uniform_conds: list[Expr],
        non_uniform_loops: list[tuple[Expr, Expr]],
        tracked_ints: dict[str, Any],
        cur_int_env: dict[str, Any],
        cur_assign_map: dict[str, Expr],
        cur_uniform_vars: set[str],
        phase_accesses: list[_SharedAccess],
        fenv: dict[str, _FloatBounds],
    ) -> list[_SharedAccess]:
        nonlocal loop_counter
        current_phase = phase_accesses

        for st in stmts:
            if isinstance(st, AssignStmt):
                if isinstance(st.value, (BlockSumExpr, BlockMaxExpr)):
                    red_label = "block_sum" if isinstance(st.value, BlockSumExpr) else "block_max"
                    _check_barrier_uniformity(st.value.span, non_uniform_conds, non_uniform_loops, cur_assign_map, red_label)
                    _walk_expr(
                        st.value.value,
                        path_z3,
                        path_exprs,
                        non_uniform_conds,
                        non_uniform_loops,
                        tracked_ints,
                        cur_int_env,
                        cur_assign_map,
                        current_phase,
                        fenv,
                    )
                    _check_phase_races(current_phase, label=f"before_{red_label}")
                    current_phase = []
                else:
                    _walk_expr(
                        st.value,
                        path_z3,
                        path_exprs,
                        non_uniform_conds,
                        non_uniform_loops,
                        tracked_ints,
                        cur_int_env,
                        cur_assign_map,
                        current_phase,
                        fenv,
                    )
                if st.value.ty in ("dim", "i32", "i64"):
                    _check_int_expr_safety(st.value, path_z3, tracked_ints, cur_int_env)
                    _check_float_subexprs(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                    try:
                        cur_int_env[st.target] = _encode_int_expr(z3, st.value, cur_int_env, bid_vars, tid_vars)
                        cur_assign_map[st.target] = st.value
                    except ValueError:
                        loop_counter += 1
                        cur_int_env[st.target] = z3.Int(f"_havoc_{st.target}_{loop_counter}")
                        cur_assign_map.pop(st.target, None)
                elif st.value.ty in ("f32", "vec4_f32"):
                    fb = _eval_float_bounds(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                    fenv[st.target] = fb
                else:
                    _check_float_subexprs(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                if _expr_is_uniform(st.value, cur_uniform_vars):
                    cur_uniform_vars.add(st.target)
                else:
                    cur_uniform_vars.discard(st.target)

            elif isinstance(st, SharedStoreStmt):
                _walk_expr(
                    st.value,
                    path_z3,
                    path_exprs,
                    non_uniform_conds,
                    non_uniform_loops,
                    tracked_ints,
                    cur_int_env,
                    cur_assign_map,
                    current_phase,
                    fenv,
                )
                _check_float_subexprs(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                sv_fb = _eval_float_bounds(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                if st.array in shared_fbounds:
                    shared_fbounds[st.array] = _join_float_bounds(shared_fbounds[st.array], sv_fb)
                else:
                    shared_fbounds[st.array] = sv_fb
                _check_shared_access(st.array, st.indices, st.span, path_z3, tracked_ints, cur_int_env)
                current_phase.append(
                    _SharedAccess(
                        kind="write",
                        array=st.array,
                        indices=st.indices,
                        int_env_snapshot=dict(cur_assign_map),
                        loop_bounds=list(loop_stack),
                        path_conds=list(path_exprs),
                        span=st.span,
                    )
                )

            elif isinstance(st, GlobalStoreStmt):
                _walk_expr(
                    st.value,
                    path_z3,
                    path_exprs,
                    non_uniform_conds,
                    non_uniform_loops,
                    tracked_ints,
                    cur_int_env,
                    cur_assign_map,
                    current_phase,
                    fenv,
                )
                _check_float_subexprs(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                _check_global_access(st.tensor, st.indices, st.span, path_z3, tracked_ints, cur_int_env, vec_width=1)

            elif isinstance(st, Store4Stmt):
                _walk_expr(
                    st.value,
                    path_z3,
                    path_exprs,
                    non_uniform_conds,
                    non_uniform_loops,
                    tracked_ints,
                    cur_int_env,
                    cur_assign_map,
                    current_phase,
                    fenv,
                )
                _check_float_subexprs(st.value, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                _check_global_access(st.tensor, st.indices, st.span, path_z3, tracked_ints, cur_int_env, vec_width=4)

            elif isinstance(st, SyncThreadsStmt):
                _check_barrier_uniformity(st.span, non_uniform_conds, non_uniform_loops, cur_assign_map, "sync_threads")
                _check_phase_races(current_phase, label="before_barrier")
                current_phase = []

            elif isinstance(st, TileMmaStmt):
                nonlocal global_bounds_ok, numeric_ok, used_vector_ops
                used_vector_ops = True
                tm, tn, tk = st.tile_m, st.tile_n, st.tile_k
                mma_name = "mma_tile64x128" if tm == 64 else "mma_tile16"
                _check_barrier_uniformity(st.span, non_uniform_conds, non_uniform_loops, cur_assign_map, mma_name)
                if not (_expr_is_uniform(st.row0, cur_uniform_vars) and _expr_is_uniform(st.col0, cur_uniform_vars) and _expr_is_uniform(st.k_dim, cur_uniform_vars)):
                    nonlocal uniformity_ok
                    uniformity_ok = False
                    diagnostics.append(
                        Diagnostic(
                            code="Z1401",
                            category="synchronization",
                            message=f"`{mma_name}` coordinates (`row0`, `col0`, `K`) must be workgroup-uniform.",
                            span=st.span,
                            help="Compute `row0`/`col0` from `bid(...)` and uniform dimensions rather than `tid(...)`.",
                        )
                    )
                _check_phase_races(current_phase, label=f"before_{mma_name}")
                current_phase = []
                min_threads = 128 if tm == 64 else target.subgroup_width
                req_mult = 128 if tm == 64 else target.subgroup_width
                if kernel.block_threads < min_threads or (kernel.block_threads % req_mult != 0):
                    global_bounds_ok = False
                    diagnostics.append(
                        Diagnostic(
                            code="Z1501",
                            category="resources",
                            message=(
                                f"`{mma_name}` requires block size to be a positive multiple of {req_mult} "
                                f"(got {kernel.block_threads} for `{target.id}`)."
                            ),
                            span=st.span,
                            details={"block_threads": kernel.block_threads, "required_multiple": req_mult},
                            help=(
                                "Use `block=(128,)` (1 Hopper warpgroup / 2 AMD Wave64s / 4 Apple SIMDgroups)."
                                if tm == 64
                                else "Use `block=(64,)` (or any multiple of 64) so both 32-lane CUDA/Metal and 64-lane AMD CDNA3 wavefronts execute cleanly."
                            ),
                        )
                    )
                _check_int_expr_safety(st.row0, path_z3, tracked_ints, cur_int_env)
                _check_int_expr_safety(st.col0, path_z3, tracked_ints, cur_int_env)
                _check_int_expr_safety(st.k_dim, path_z3, tracked_ints, cur_int_env)
                tc = tensors[st.c_tensor]
                ta = tensors[st.a_tensor]
                tb = tensors[st.b_tensor]
                row0_z = _encode_int_expr(z3, st.row0, cur_int_env, bid_vars, tid_vars)
                col0_z = _encode_int_expr(z3, st.col0, cur_int_env, bid_vars, tid_vars)
                k_z = _encode_int_expr(z3, st.k_dim, cur_int_env, bid_vars, tid_vars)
                m_c = _dim_z3(z3, tc.shape[0], dim_vars)
                n_c = _dim_z3(z3, tc.shape[1], dim_vars)
                m_a = _dim_z3(z3, ta.shape[0], dim_vars)
                k_a = _dim_z3(z3, ta.shape[1], dim_vars)
                k_b = _dim_z3(z3, tb.shape[0], dim_vars)
                n_b = _dim_z3(z3, tb.shape[1], dim_vars)
                mma_checks = [
                    ("row0_ge_0", row0_z < 0, "row0 may be negative"),
                    ("row0_in_C", row0_z + tm > m_c, f"row0 + {tm} may exceed C rows"),
                    ("row0_in_A", row0_z + tm > m_a, f"row0 + {tm} may exceed A rows"),
                    ("col0_ge_0", col0_z < 0, "col0 may be negative"),
                    ("col0_in_C", col0_z + tn > n_c, f"col0 + {tn} may exceed C cols"),
                    ("col0_in_B", col0_z + tn > n_b, f"col0 + {tn} may exceed B cols"),
                    ("k_pos", k_z <= 0, "K must be > 0"),
                    ("k_in_A", k_z > k_a, "K may exceed A cols"),
                    ("k_in_B", k_z > k_b, "K may exceed B rows"),
                    ("k_mod", (k_z % tk) != 0, f"K must be a multiple of {tk} for {tm}x{tn}x{tk} Tensor/Matrix Cores"),
                    ("n_mod", (n_c % tn) != 0, f"N must be a multiple of {tn} for {tm}x{tn}x{tk} Tensor/Matrix Cores"),
                    ("m_mod", (m_c % tm) != 0, f"M must be a multiple of {tm} for {tm}x{tn}x{tk} Tensor/Matrix Cores"),
                    ("row0_mod", (row0_z % tm) != 0, f"row0 must be a multiple of {tm}"),
                    ("col0_mod", (col0_z % tn) != 0, f"col0 must be a multiple of {tn}"),
                ]
                for cname, bad_cond, msg in mma_checks:
                    qname = _next_q(f"mma_{cname}")
                    st_m, wit_m, smt_m = check_unsat_or_witness(
                        z3,
                        base_constraints + path_z3 + [bad_cond],
                        tracked_ints,
                        real_vars,
                        minimize_keys=min_dims,
                        timeout_ms=timeout_ms,
                        obligation_name=qname,
                    )
                    smt_queries[qname] = smt_m
                    if st_m != "unsat":
                        global_bounds_ok = False
                        diagnostics.append(
                            Diagnostic(
                                code="Z1502",
                                category="bounds",
                                message=f"`{mma_name}` precondition failed: {msg}.",
                                span=st.span,
                                counterexample=wit_m,
                                help=f"Add `requires(M % {tm} == 0 and N % {tn} == 0 and K % {tk} == 0)` and valid tile coordinates.",
                            )
                        )
                        break
                # Numeric finiteness check for FP32 accumulation over K
                if st.a_tensor not in bounded_tensors or st.b_tensor not in bounded_tensors:
                    numeric_ok = False
                    diagnostics.append(
                        Diagnostic(
                            code="Z1302",
                            category="numerics",
                            message=f"`{mma_name}` inputs `{st.a_tensor}` and `{st.b_tensor}` require `bounded(...)` assumptions to prove overflow-free FP32 accumulation.",
                            span=st.span,
                            help=f"Add `requires(bounded({st.a_tensor}, 64.0) and bounded({st.b_tensor}, 64.0))`.",
                        )
                    )
                else:
                    st_kbig, wit_k, smt_k = check_unsat_or_witness(
                        z3,
                        base_constraints + path_z3 + [k_z > 65536],
                        tracked_ints,
                        real_vars,
                        minimize_keys=min_dims,
                        timeout_ms=timeout_ms,
                        obligation_name=_next_q("mma_k_bound"),
                    )
                    smt_queries[_next_q("mma_k_bound_log")] = smt_k
                    if st_kbig != "unsat":
                        numeric_ok = False
                        diagnostics.append(
                            Diagnostic(
                                code="Z1302",
                                category="numerics",
                                message=f"`{mma_name}` K dimension is unbounded (> 65536); add an upper bound `requires(K <= 16384)` to prove finite FP32 accumulation.",
                                span=st.span,
                                counterexample=wit_k,
                            )
                        )
                    else:
                        max_prod = _f32_up(bounded_tensors[st.a_tensor]) * _f32_up(bounded_tensors[st.b_tensor]) * 65536.0
                        if math.isinf(max_prod) or max_prod > _F32_MAX:
                            numeric_ok = False
                            diagnostics.append(
                                Diagnostic(
                                    code="Z1302",
                                    category="numerics",
                                    message=f"`{mma_name}` worst-case FP32 dot product may overflow IEEE-754 binary32.",
                                    span=st.span,
                                )
                            )

            elif isinstance(st, ForStmt):
                loop_counter += 1
                _check_int_expr_safety(st.start, path_z3, tracked_ints, cur_int_env)
                _check_int_expr_safety(st.stop, path_z3, tracked_ints, cur_int_env)
                qvar = z3.Int(f"_q_{st.var}_{loop_counter}")
                start_z3 = _encode_int_expr(z3, st.start, cur_int_env, bid_vars, tid_vars)
                stop_z3 = _encode_int_expr(z3, st.stop, cur_int_env, bid_vars, tid_vars)
                # Ensure C loop increment `i += step` cannot overflow int64 at loop termination
                _check_i64_range(st.stop, stop_z3 + st.step, base_constraints, path_z3, tracked_ints)
                lvar_z3 = start_z3 + st.step * qvar
                loop_constraints = [qvar >= 0, lvar_z3 < stop_z3]

                assigned_in_loop = _collect_assigned_names(st.body)
                outer_mutated_ints = [v for v in assigned_in_loop if v in cur_int_env and v != st.var]
                body_int_env = dict(cur_int_env)
                body_assign_map = dict(cur_assign_map)
                body_uniform_vars = set(cur_uniform_vars)
                for mv in outer_mutated_ints:
                    loop_counter += 1
                    body_int_env[mv] = z3.Int(f"_loop_havoc_{mv}_{loop_counter}")
                    body_assign_map.pop(mv, None)
                    body_uniform_vars.discard(mv)

                body_int_env[st.var] = lvar_z3
                new_tracked = dict(tracked_ints)
                new_tracked[st.var] = lvar_z3

                bounds_uniform = _expr_is_uniform(st.start, cur_uniform_vars) and _expr_is_uniform(st.stop, cur_uniform_vars)
                if bounds_uniform:
                    body_uniform_vars.add(st.var)
                else:
                    body_uniform_vars.discard(st.var)
                inner_nu_loops = non_uniform_loops if bounds_uniform else (non_uniform_loops + [(st.start, st.stop)])
                loop_stack.append((st.var, st.start, st.stop, st.step))

                pre_fenv = dict(fenv)
                body_fenv = dict(fenv)
                first_barrier_idx = next((i for i, b in enumerate(st.body) if _stmt_contains_sync(b)), None)
                if first_barrier_idx is None:
                    current_phase = _walk_stmts(
                        st.body,
                        path_z3 + loop_constraints,
                        path_exprs,
                        non_uniform_conds,
                        inner_nu_loops,
                        new_tracked,
                        body_int_env,
                        body_assign_map,
                        body_uniform_vars,
                        current_phase,
                        body_fenv,
                    )
                    _check_phase_races(current_phase, label="loop_body")
                else:
                    pre_b = _walk_stmts(
                        st.body[:first_barrier_idx],
                        path_z3 + loop_constraints,
                        path_exprs,
                        non_uniform_conds,
                        inner_nu_loops,
                        new_tracked,
                        body_int_env,
                        body_assign_map,
                        body_uniform_vars,
                        list(current_phase),
                        body_fenv,
                    )
                    _check_phase_races(pre_b, label="loop_pre_barrier")
                    tail_phase = _walk_stmts(
                        st.body[first_barrier_idx:],
                        path_z3 + loop_constraints,
                        path_exprs,
                        non_uniform_conds,
                        inner_nu_loops,
                        new_tracked,
                        body_int_env,
                        body_assign_map,
                        body_uniform_vars,
                        pre_b,
                        body_fenv,
                    )
                    _check_phase_races(tail_phase, label="loop_post_barrier")
                    if tail_phase and pre_b:
                        _check_phase_races(tail_phase + pre_b, label="loop_backedge_missing_barrier")
                    current_phase = tail_phase

                # Compute sound upper bound on loop iterations via Z3 Optimize on (stop - start)
                max_iters: int | None = None
                try:
                    opt_it = z3.Optimize()
                    opt_it.set("timeout", 600)
                    for c in base_constraints + path_z3:
                        opt_it.add(c)
                    h_diff = opt_it.maximize(stop_z3 - start_z3)
                    if opt_it.check() == z3.sat:
                        upper_diff = opt_it.upper(h_diff)
                        d_hi = int(upper_diff.as_long())
                        max_iters = max(1, (max(0, d_hi) + st.step - 1) // st.step)
                except Exception:
                    max_iters = None

                # Check if loop is guaranteed non-empty (stop <= start is UNSAT)
                st_nonempty, _, _ = check_unsat_or_witness(
                    z3,
                    base_constraints + path_z3 + [stop_z3 <= start_z3],
                    tracked_ints,
                    real_vars,
                    timeout_ms=timeout_ms,
                    obligation_name=_next_q(f"loop_nonempty_{st.var}"),
                )
                loop_always_runs = st_nonempty == "unsat"

                # Widen modified outer float variables and run 2nd-pass fixed-point float verification over loop body
                widened_any = False
                for k_var in list(pre_fenv.keys()):
                    if k_var in assigned_in_loop and k_var in body_fenv and body_fenv[k_var] != pre_fenv[k_var]:
                        pre_fb = pre_fenv[k_var]
                        post_fb = body_fenv[k_var]
                        if _is_idempotent_extrema_update(st.body, k_var):
                            joined = _join_float_bounds(pre_fb, post_fb)
                            if joined != pre_fb:
                                widened_any = True
                            fenv[k_var] = joined
                            continue

                        is_add, is_uncond, delta_exprs = _extract_additive_deltas(st.body, k_var)
                        if is_add and max_iters is not None and pre_fb.is_finite():
                            delta_fbs = [
                                _eval_float_bounds(
                                    de, body_fenv, path_z3=path_z3 + loop_constraints, cur_int_env=body_int_env
                                )
                                for de in delta_exprs
                            ]
                            if all(df.is_finite() for df in delta_fbs):
                                if is_uncond:
                                    step_lo = _f32_down(sum(df.lo for df in delta_fbs))
                                    step_hi = _f32_up(sum(df.hi for df in delta_fbs))
                                else:
                                    step_lo = _f32_down(sum(min(0.0, df.lo) for df in delta_fbs))
                                    step_hi = _f32_up(sum(max(0.0, df.hi) for df in delta_fbs))

                                if loop_always_runs and is_uncond and step_lo > 0.0 and pre_fb.lo >= 0.0:
                                    lo = _f32_down(pre_fb.lo + step_lo)
                                elif step_lo < 0.0:
                                    lo = _f32_down(pre_fb.lo + step_lo * max_iters)
                                else:
                                    lo = pre_fb.lo

                                if step_hi > 0.0:
                                    hi = _f32_up(pre_fb.hi + step_hi * max_iters)
                                elif loop_always_runs and is_uncond and step_hi < 0.0:
                                    hi = _f32_up(pre_fb.hi + step_hi)
                                else:
                                    hi = pre_fb.hi

                                ovf = math.isinf(lo) or math.isinf(hi) or any(not df.is_finite() for df in delta_fbs)
                                pos_accum_ok = (
                                    loop_always_runs
                                    and is_uncond
                                    and pre_fb.lo >= 0.0
                                    and step_lo > 0.0
                                    and (not ovf)
                                    and lo > 0.0
                                )
                                widened = _FloatBounds(
                                    lo=lo,
                                    hi=hi,
                                    may_nan=pre_fb.may_nan or any(df.may_nan for df in delta_fbs),
                                    may_inf=ovf,
                                    strictly_pos=pos_accum_ok,
                                    may_zero=not pos_accum_ok,
                                )
                                joined = widened if pos_accum_ok else _join_float_bounds(pre_fb, widened)
                                if joined != pre_fb:
                                    widened_any = True
                                fenv[k_var] = joined
                                continue

                        is_ca, ca_uncond, alpha_e, beta_e = _extract_contractive_affine(st.body, k_var)
                        if is_ca and ca_uncond and alpha_e is not None and beta_e is not None and max_iters is not None and pre_fb.is_finite():
                            alpha_fb = _eval_float_bounds(
                                alpha_e, body_fenv, path_z3=path_z3 + loop_constraints, cur_int_env=body_int_env
                            )
                            beta_fb = _eval_float_bounds(
                                beta_e, body_fenv, path_z3=path_z3 + loop_constraints, cur_int_env=body_int_env
                            )
                            if (
                                alpha_fb.is_finite()
                                and beta_fb.is_finite()
                                and alpha_fb.lo >= 0.0
                                and alpha_fb.hi <= 1.0
                            ):
                                hi = _f32_up(max(pre_fb.hi, 0.0) + max(beta_fb.hi, 0.0) * max_iters)
                                pos_ca = (
                                    loop_always_runs
                                    and pre_fb.lo >= 0.0
                                    and beta_fb.lo > 0.0
                                )
                                if pos_ca:
                                    lo = _f32_down(beta_fb.lo)
                                elif pre_fb.lo >= 0.0 and beta_fb.lo >= 0.0:
                                    lo = 0.0
                                else:
                                    lo = _f32_down(min(pre_fb.lo, 0.0) + min(beta_fb.lo, 0.0) * max_iters)
                                ovf = math.isinf(lo) or math.isinf(hi)
                                widened = _FloatBounds(
                                    lo=lo,
                                    hi=hi,
                                    may_nan=pre_fb.may_nan or alpha_fb.may_nan or beta_fb.may_nan,
                                    may_inf=ovf,
                                    strictly_pos=pos_ca and (not ovf) and lo > 0.0,
                                    may_zero=not (pos_ca and (not ovf) and lo > 0.0),
                                )
                                joined = widened if (pos_ca and not ovf and lo > 0.0) else _join_float_bounds(pre_fb, widened)
                                if joined != pre_fb:
                                    widened_any = True
                                fenv[k_var] = joined
                                continue

                        # General non-additive / unbounded loop mutation: soundly widen to [-inf, +inf]
                        widened = _FloatBounds(
                            lo=float("-inf"),
                            hi=float("inf"),
                            may_nan=post_fb.may_nan or pre_fb.may_nan,
                            may_inf=True,
                            strictly_pos=False,
                            may_zero=True,
                        )
                        if widened != pre_fb:
                            widened_any = True
                        fenv[k_var] = widened

                if widened_any:
                    _recheck_float_stmts(
                        st.body,
                        dict(fenv),
                        path_z3=path_z3 + loop_constraints,
                        cur_int_env=body_int_env,
                    )

                for mv in outer_mutated_ints:
                    loop_counter += 1
                    cur_int_env[mv] = z3.Int(f"_post_loop_havoc_{mv}_{loop_counter}")
                    cur_assign_map.pop(mv, None)
                    cur_uniform_vars.discard(mv)

                loop_stack.pop()

            elif isinstance(st, IfStmt):
                _check_int_expr_safety(st.cond, path_z3, tracked_ints, cur_int_env)
                _check_float_subexprs(st.cond, fenv, path_z3=path_z3, cur_int_env=cur_int_env)
                _walk_expr(
                    st.cond,
                    path_z3,
                    path_exprs,
                    non_uniform_conds,
                    non_uniform_loops,
                    tracked_ints,
                    cur_int_env,
                    cur_assign_map,
                    current_phase,
                    fenv,
                )
                # NEVER prune kernel branches using idealized Real float comparisons (f32 rounding can differ!)
                c_z3 = _encode_bool_expr(
                    z3, st.cond, cur_int_env, real_vars, bid_vars, tid_vars, allow_float_cmp=False
                )
                cond_uniform = _expr_is_uniform(st.cond, cur_uniform_vars)
                extra_nu = non_uniform_conds if cond_uniform else (non_uniform_conds + [st.cond])
                not_cond = UnaryOp(ty="bool", span=st.cond.span, op="not", operand=st.cond)

                then_int = dict(cur_int_env)
                then_assign = dict(cur_assign_map)
                then_uni = set(cur_uniform_vars)
                then_fenv = dict(fenv)
                t_phase = _walk_stmts(
                    st.then_body,
                    path_z3 + ([c_z3] if c_z3 is not None else []),
                    path_exprs + [st.cond],
                    extra_nu,
                    non_uniform_loops,
                    tracked_ints,
                    then_int,
                    then_assign,
                    then_uni,
                    list(current_phase),
                    then_fenv,
                )

                else_int = dict(cur_int_env)
                else_assign = dict(cur_assign_map)
                else_uni = set(cur_uniform_vars)
                else_fenv = dict(fenv)
                e_phase = _walk_stmts(
                    st.else_body,
                    path_z3 + ([z3.Not(c_z3)] if c_z3 is not None else []),
                    path_exprs + [not_cond],
                    extra_nu,
                    non_uniform_loops,
                    tracked_ints,
                    else_int,
                    else_assign,
                    else_uni,
                    list(current_phase),
                    else_fenv,
                )

                for k_int in list(cur_int_env.keys()):
                    t_changed = then_int.get(k_int) is not cur_int_env[k_int]
                    e_changed = else_int.get(k_int) is not cur_int_env[k_int]
                    if t_changed or e_changed:
                        if c_z3 is not None:
                            cur_int_env[k_int] = z3.If(c_z3, then_int[k_int], else_int[k_int])
                        else:
                            loop_counter += 1
                            cur_int_env[k_int] = z3.Int(f"_if_havoc_{k_int}_{loop_counter}")
                        t_expr = then_assign.get(k_int)
                        e_expr = else_assign.get(k_int)
                        if t_expr is not None and e_expr is not None:
                            cur_assign_map[k_int] = SelectExpr(
                                ty="i64", span=st.span, cond=st.cond, then_expr=t_expr, else_expr=e_expr
                            )
                        else:
                            cur_assign_map.pop(k_int, None)
                        if (not cond_uniform) or (k_int not in then_uni) or (k_int not in else_uni):
                            cur_uniform_vars.discard(k_int)

                for k_f in list(fenv.keys()):
                    t_fb = then_fenv.get(k_f, fenv[k_f])
                    e_fb = else_fenv.get(k_f, fenv[k_f])
                    if t_fb != fenv[k_f] or e_fb != fenv[k_f]:
                        fenv[k_f] = _join_float_bounds(t_fb, e_fb)
                        if (not cond_uniform) or (k_f not in then_uni) or (k_f not in else_uni):
                            cur_uniform_vars.discard(k_f)

                current_phase = t_phase + [x for x in e_phase if x not in t_phase]

        return current_phase

    if sat_status != "unsat":
        init_int_env: dict[str, Any] = dict(dim_vars)
        init_assign_map: dict[str, Expr] = {}
        init_uniform_vars: set[str] = set(dim_vars.keys()) | set(real_vars.keys())
        final_phase = _walk_stmts(
            kernel.body,
            [],
            [],
            [],
            [],
            dict(tracked_base_ints),
            init_int_env,
            init_assign_map,
            init_uniform_vars,
            [],
            dict(f32_env_init),
        )
        _check_phase_races(final_phase, label="kernel_exit")

    all_passed = len(diagnostics) == 0
    if not all_passed:
        status = "FAILED"
    elif input_assumptions or used_vector_ops:
        status = "VERIFIED_CONDITIONAL"
    else:
        status = "VERIFIED"

    source_sha = hashlib.sha256(source_text.encode("utf-8")).hexdigest() if source_text else ""

    return {
        "schema": ZERO_VERIFY_SCHEMA,
        "compiler_version": __version__,
        "solver": f"z3 {get_z3_version()}",
        "kernel": kernel.name,
        "target": target.id,
        "status": status,
        "passed": all_passed,
        "numerical_profile": "strict-f32",
        "source_sha256": source_sha,
        "resources": {
            "block_threads": kernel.block_threads,
            "subgroup_width": target.subgroup_width,
            "user_shared_bytes": user_shared_bytes,
            "reduction_scratch_bytes": reduction_scratch_bytes,
            "total_shared_bytes": total_shared_bytes,
            "shared_limit_bytes": target.static_shared_limit,
        },
        "obligations": {
            "requires_satisfiable": "PROVED" if sat_status == "sat" else "FAILED",
            "global_bounds": "PROVED" if (global_bounds_ok and integer_safety_ok) else "FAILED",
            "integer_arithmetic": "PROVED" if integer_safety_ok else "FAILED",
            "shared_bounds_and_budget": "PROVED" if shared_bounds_ok else "FAILED",
            "alignment": (
                ("PROVED_WITH_LAUNCH_GUARDS" if used_vector_ops else "NOT_APPLICABLE")
                if alignment_ok
                else "FAILED"
            ),
            "barrier_uniformity": "PROVED" if uniformity_ok else "FAILED",
            "shared_memory_races": "PROVED" if race_ok else "FAILED",
            "numeric_domains": (
                ("PROVED_WITH_INPUT_CONTRACT" if input_assumptions else "PROVED")
                if numeric_ok
                else "FAILED"
            ),
        },
        "launch_checks": [
            "shape_conformance",
            "allocation_capacity",
            *(["pointer_16b_alignment"] if used_vector_ops else []),
            "nonaliasing_byte_ranges",
            "strict_f32_scalar_guards",
            "target_compatibility",
        ],
        "input_assumptions": input_assumptions,
        "diagnostics": [d.to_dict() for d in diagnostics],
        "_diagnostic_objects": diagnostics,
        "_smt_queries": smt_queries,
    }


def verify_module(
    module: ModuleIR,
    targets: list[TargetSpec],
    *,
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    all_passed = True
    for k in module.kernels:
        for t in targets:
            rep = verify_kernel(k, t, source_text=module.source_text, timeout_ms=timeout_ms)
            reports.append(rep)
            if not rep["passed"]:
                all_passed = False
    return {
        "schema": ZERO_VERIFY_SCHEMA,
        "source": module.source_path,
        "passed": all_passed,
        "status": "PASS" if all_passed else "FAIL",
        "reports": reports,
    }
