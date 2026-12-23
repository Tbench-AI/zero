"""Reference phase-based workgroup interpreter + native C11 ctypes runner for differential testing."""

from __future__ import annotations

import ctypes
import math
import platform
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

from .codegen.c11 import emit_c11_header, emit_c11_source
from .ir import (
    AssignStmt,
    BidExpr,
    BinOp,
    BlockSumExpr,
    BoolLit,
    BoundedExpr,
    CastF32,
    CeilDivExpr,
    Dot4Expr,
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
    ScalarParam,
    SelectExpr,
    SharedLoad,
    SharedStoreStmt,
    SqrtExpr,
    Stmt,
    Store4Stmt,
    SyncThreadsStmt,
    TensorParam,
    TidExpr,
    UnaryOp,
    VarRef,
)
from .targets import TargetSpec


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def _v4_op(op: str, a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if op == "+":
        return (_f32(a[0] + b[0]), _f32(a[1] + b[1]), _f32(a[2] + b[2]), _f32(a[3] + b[3]))
    if op == "-":
        return (_f32(a[0] - b[0]), _f32(a[1] - b[1]), _f32(a[2] - b[2]), _f32(a[3] - b[3]))
    if op == "*":
        return (_f32(a[0] * b[0]), _f32(a[1] * b[1]), _f32(a[2] * b[2]), _f32(a[3] * b[3]))
    if op == "/":
        return (_f32(a[0] / b[0]), _f32(a[1] / b[1]), _f32(a[2] / b[2]), _f32(a[3] / b[3]))
    raise ValueError(f"Unsupported vec4 op `{op}`.")


def _subgroup_sum_f32(vals: list[float], w: int) -> float:
    n = len(vals)
    n_sub = n // w
    scratch = [0.0] * n_sub
    for s in range(n_sub):
        lanes = [_f32(vals[s * w + i]) for i in range(w)]
        delta = w >> 1
        while delta > 0:
            for i in range(w - delta):
                lanes[i] = _f32(lanes[i] + lanes[i + delta])
            delta >>= 1
        scratch[s] = lanes[0]
    top = [scratch[i] if i < n_sub else 0.0 for i in range(w)]
    delta = w >> 1
    while delta > 0:
        for i in range(w - delta):
            top[i] = _f32(top[i] + top[i + delta])
        delta >>= 1
    return top[0]


def _stmt_has_sync(st: Stmt) -> bool:
    if isinstance(st, SyncThreadsStmt):
        return True
    if isinstance(st, AssignStmt) and isinstance(st.value, BlockSumExpr):
        return True
    if isinstance(st, ForStmt):
        return any(_stmt_has_sync(b) for b in st.body)
    if isinstance(st, IfStmt):
        return any(_stmt_has_sync(b) for b in st.then_body) or any(_stmt_has_sync(b) for b in st.else_body)
    return False


def _split_and(expr: Expr) -> list[Expr]:
    if isinstance(expr, BinOp) and expr.op == "and":
        return _split_and(expr.left) + _split_and(expr.right)
    return [expr]


def simulate_kernel(
    kernel: KernelIR,
    args: dict[str, Any],
    *,
    subgroup_width: int = 32,
) -> None:
    """Execute a Zero KernelIR directly via phase-based workgroup simulation in binary32."""
    tensors = kernel.tensor_params()
    dims = {p.name: int(args[p.name]) for p in kernel.params if isinstance(p, ScalarParam) and p.dtype in ("dim", "i32", "i64")}
    scalars: dict[str, Any] = dict(dims)
    for p in kernel.params:
        if isinstance(p, ScalarParam) and p.dtype == "f32":
            scalars[p.name] = _f32(float(args[p.name]))

    def tensor_shape(tp: TensorParam) -> tuple[int, ...]:
        return tuple(d.const_val if d.const_val is not None else dims[d.name] for d in tp.shape)  # type: ignore[index]

    def flat_index(tp: TensorParam, idxs: tuple[int, ...]) -> int:
        shape = tensor_shape(tp)
        off = 0
        for ax, (iv, dv) in enumerate(zip(idxs, shape, strict=True)):
            if iv < 0 or iv >= dv:
                raise IndexError(f"Global OOB access on `{tp.name}` axis {ax}: {iv} not in [0, {dv}).")
            off = off * dv + iv
        return off

    def eval_expr(
        e: Expr,
        env: dict[str, Any],
        bx: int,
        by: int,
        tx: int,
        ty: int,
        shared_bufs: dict[str, list[float]],
    ) -> Any:
        if isinstance(e, IntLit):
            return e.value
        if isinstance(e, FloatLit):
            return _f32(e.value)
        if isinstance(e, BoolLit):
            return e.value
        if isinstance(e, VarRef):
            return env[e.name]
        if isinstance(e, BidExpr):
            return bx if e.axis == 0 else by
        if isinstance(e, TidExpr):
            return tx if e.axis == 0 else ty
        if isinstance(e, CeilDivExpr):
            n = int(eval_expr(e.num, env, bx, by, tx, ty, shared_bufs))
            d = int(eval_expr(e.den, env, bx, by, tx, ty, shared_bufs))
            return (n + d - 1) // d
        if isinstance(e, CastF32):
            return _f32(float(eval_expr(e.value, env, bx, by, tx, ty, shared_bufs)))
        if isinstance(e, SqrtExpr):
            v = _f32(float(eval_expr(e.value, env, bx, by, tx, ty, shared_bufs)))
            return _f32(math.sqrt(v))
        if isinstance(e, IsFiniteExpr):
            v = float(eval_expr(e.value, env, bx, by, tx, ty, shared_bufs))
            return math.isfinite(v)
        if isinstance(e, BoundedExpr):
            arr = args[e.tensor]
            return all(math.isfinite(float(x)) and abs(float(x)) <= e.limit for x in arr)
        if isinstance(e, UnaryOp):
            v = eval_expr(e.operand, env, bx, by, tx, ty, shared_bufs)
            if e.op == "not":
                return not bool(v)
            if isinstance(v, tuple):
                return tuple(_f32(-x) for x in v)
            return _f32(-v) if e.ty == "f32" else -v
        if isinstance(e, SelectExpr):
            c = bool(eval_expr(e.cond, env, bx, by, tx, ty, shared_bufs))
            return eval_expr(e.then_expr if c else e.else_expr, env, bx, by, tx, ty, shared_bufs)
        if isinstance(e, BinOp):
            if e.op == "and":
                return bool(eval_expr(e.left, env, bx, by, tx, ty, shared_bufs)) and bool(
                    eval_expr(e.right, env, bx, by, tx, ty, shared_bufs)
                )
            if e.op == "or":
                return bool(eval_expr(e.left, env, bx, by, tx, ty, shared_bufs)) or bool(
                    eval_expr(e.right, env, bx, by, tx, ty, shared_bufs)
                )
            lv = eval_expr(e.left, env, bx, by, tx, ty, shared_bufs)
            rv = eval_expr(e.right, env, bx, by, tx, ty, shared_bufs)
            if e.op == "==":
                return lv == rv
            if e.op == "!=":
                return lv != rv
            if e.op == "<":
                return lv < rv
            if e.op == "<=":
                return lv <= rv
            if e.op == ">":
                return lv > rv
            if e.op == ">=":
                return lv >= rv
            if e.ty == "vec4_f32":
                la = lv if isinstance(lv, tuple) else (_f32(lv),) * 4
                rb = rv if isinstance(rv, tuple) else (_f32(rv),) * 4
                return _v4_op(e.op, la, rb)
            if e.ty == "f32":
                if e.op == "+":
                    return _f32(lv + rv)
                if e.op == "-":
                    return _f32(lv - rv)
                if e.op == "*":
                    return _f32(lv * rv)
                if e.op == "/":
                    return _f32(lv / rv)
            if e.op == "+":
                return int(lv) + int(rv)
            if e.op == "-":
                return int(lv) - int(rv)
            if e.op == "*":
                return int(lv) * int(rv)
            if e.op == "//":
                return int(lv) // int(rv)
            if e.op == "%":
                return int(lv) % int(rv)
        if isinstance(e, GlobalLoad):
            tp = tensors[e.tensor]
            idxs = tuple(int(eval_expr(i, env, bx, by, tx, ty, shared_bufs)) for i in e.indices)
            off = flat_index(tp, idxs)
            return _f32(args[e.tensor][off])
        if isinstance(e, Load4Expr):
            tp = tensors[e.tensor]
            idxs = tuple(int(eval_expr(i, env, bx, by, tx, ty, shared_bufs)) for i in e.indices)
            shape = tensor_shape(tp)
            if idxs[-1] + 3 >= shape[-1]:
                raise IndexError(f"Global vec4 OOB on `{tp.name}`: {idxs[-1]}..{idxs[-1]+3} >= {shape[-1]}.")
            off = flat_index(tp, idxs)
            buf = args[e.tensor]
            return (_f32(buf[off]), _f32(buf[off + 1]), _f32(buf[off + 2]), _f32(buf[off + 3]))
        if isinstance(e, Dot4Expr):
            a = eval_expr(e.left, env, bx, by, tx, ty, shared_bufs)
            b = eval_expr(e.right, env, bx, by, tx, ty, shared_bufs)
            return _f32(_f32(_f32(a[0] * b[0]) + _f32(a[1] * b[1])) + _f32(_f32(a[2] * b[2]) + _f32(a[3] * b[3])))
        if isinstance(e, SharedLoad):
            sh = kernel.shared_map()[e.array]
            idxs = tuple(int(eval_expr(i, env, bx, by, tx, ty, shared_bufs)) for i in e.indices)
            off = 0
            for iv, dv in zip(idxs, sh.shape, strict=True):
                if iv < 0 or iv >= dv:
                    raise IndexError(f"Shared OOB on `{sh.name}`: {iv} not in [0, {dv}).")
                off = off * dv + iv
            return _f32(shared_bufs[e.array][off])
        raise ValueError(f"Unsupported simulated expr: {e}")

    # Validate requires before launch
    for req in kernel.requires:
        for atom in _split_and(req):
            if isinstance(atom, BoundedExpr):
                continue
            if not bool(eval_expr(atom, scalars, 0, 0, 0, 0, {})):
                raise ValueError(f"Launch contract violated: `{atom}`")

    gx = int(eval_expr(kernel.grid[0], scalars, 0, 0, 0, 0, {}))
    gy = int(eval_expr(kernel.grid[1], scalars, 0, 0, 0, 0, {})) if len(kernel.grid) > 1 else 1
    bx_dim = kernel.block[0]
    by_dim = kernel.block[1] if len(kernel.block) > 1 else 1
    n_threads = bx_dim * by_dim

    def exec_inner(
        stmts: list[Stmt] | tuple[Stmt, ...],
        env: dict[str, Any],
        bx: int,
        by: int,
        tx: int,
        ty: int,
        shared_bufs: dict[str, list[float]],
    ) -> None:
        for st in stmts:
            if isinstance(st, AssignStmt):
                env[st.target] = eval_expr(st.value, env, bx, by, tx, ty, shared_bufs)
            elif isinstance(st, SharedStoreStmt):
                sh = kernel.shared_map()[st.array]
                idxs = tuple(int(eval_expr(i, env, bx, by, tx, ty, shared_bufs)) for i in st.indices)
                off = 0
                for iv, dv in zip(idxs, sh.shape, strict=True):
                    if iv < 0 or iv >= dv:
                        raise IndexError(f"Shared OOB write on `{sh.name}`.")
                    off = off * dv + iv
                shared_bufs[st.array][off] = _f32(eval_expr(st.value, env, bx, by, tx, ty, shared_bufs))
            elif isinstance(st, GlobalStoreStmt):
                tp = tensors[st.tensor]
                idxs = tuple(int(eval_expr(i, env, bx, by, tx, ty, shared_bufs)) for i in st.indices)
                off = flat_index(tp, idxs)
                args[st.tensor][off] = _f32(eval_expr(st.value, env, bx, by, tx, ty, shared_bufs))
            elif isinstance(st, Store4Stmt):
                tp = tensors[st.tensor]
                idxs = tuple(int(eval_expr(i, env, bx, by, tx, ty, shared_bufs)) for i in st.indices)
                off = flat_index(tp, idxs)
                v = eval_expr(st.value, env, bx, by, tx, ty, shared_bufs)
                buf = args[st.tensor]
                for lane in range(4):
                    buf[off + lane] = _f32(v[lane])
            elif isinstance(st, ForStmt):
                sv = int(eval_expr(st.start, env, bx, by, tx, ty, shared_bufs))
                ev = int(eval_expr(st.stop, env, bx, by, tx, ty, shared_bufs))
                cur = sv
                while cur < ev:
                    env[st.var] = cur
                    exec_inner(st.body, env, bx, by, tx, ty, shared_bufs)
                    cur += st.step
            elif isinstance(st, IfStmt):
                cond = bool(eval_expr(st.cond, env, bx, by, tx, ty, shared_bufs))
                exec_inner(st.then_body if cond else st.else_body, env, bx, by, tx, ty, shared_bufs)

    def exec_phased(
        stmts: tuple[Stmt, ...],
        envs: list[dict[str, Any]],
        bx: int,
        by: int,
        shared_bufs: dict[str, list[float]],
    ) -> None:
        pending: list[Stmt] = []

        def flush() -> None:
            if not pending:
                return
            for ty in range(by_dim):
                for tx in range(bx_dim):
                    lt = ty * bx_dim + tx
                    exec_inner(pending, envs[lt], bx, by, tx, ty, shared_bufs)
            pending.clear()

        for st in stmts:
            if isinstance(st, SyncThreadsStmt):
                flush()
            elif isinstance(st, AssignStmt) and isinstance(st.value, BlockSumExpr):
                flush()
                vals: list[float] = []
                for ty in range(by_dim):
                    for tx in range(bx_dim):
                        lt = ty * bx_dim + tx
                        vals.append(_f32(eval_expr(st.value.value, envs[lt], bx, by, tx, ty, shared_bufs)))
                total = _subgroup_sum_f32(vals, subgroup_width)
                for lt in range(n_threads):
                    envs[lt][st.target] = total
            elif isinstance(st, ForStmt) and _stmt_has_sync(st):
                flush()
                sv = int(eval_expr(st.start, envs[0], bx, by, 0, 0, shared_bufs))
                ev = int(eval_expr(st.stop, envs[0], bx, by, 0, 0, shared_bufs))
                cur = sv
                while cur < ev:
                    for lt in range(n_threads):
                        envs[lt][st.var] = cur
                    exec_phased(st.body, envs, bx, by, shared_bufs)
                    cur += st.step
            elif isinstance(st, IfStmt) and _stmt_has_sync(st):
                flush()
                cond = bool(eval_expr(st.cond, envs[0], bx, by, 0, 0, shared_bufs))
                exec_phased(st.then_body if cond else st.else_body, envs, bx, by, shared_bufs)
            else:
                pending.append(st)
        flush()

    for by in range(gy):
        for bx in range(gx):
            shared_bufs = {sh.name: [0.0] * sh.num_elements for sh in kernel.shared_allocs}
            envs = [dict(scalars) for _ in range(n_threads)]
            exec_phased(kernel.body, envs, bx, by, shared_bufs)


def find_c_compiler() -> tuple[str, str] | None:
    for cand in ("cc", "gcc", "clang"):
        p = shutil.which(cand)
        if p:
            return cand, p
    cl = shutil.which("cl")
    if cl:
        return "cl", cl
    return None


def compile_and_load_c11(
    kernel: KernelIR,
    target: TargetSpec,
    build_dir: Path,
    *,
    verify_report: dict[str, Any] | None = None,
) -> ctypes.CDLL:
    cc = find_c_compiler()
    if cc is None:
        raise RuntimeError("No C11 compiler (`cc`, `gcc`, `clang`, or `cl`) found in PATH.")
    kind, exe = cc
    build_dir.mkdir(parents=True, exist_ok=True)
    h_path = build_dir / f"{kernel.name}.h"
    c_path = build_dir / f"{kernel.name}.c"
    h_path.write_text(emit_c11_header(kernel), encoding="utf-8")
    c_path.write_text(emit_c11_source(kernel, target, verify_report=verify_report), encoding="utf-8")

    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else (".dylib" if platform.system() == "Darwin" else ".so")
    lib_path = build_dir / f"lib{kernel.name}{ext}"

    if kind == "cl":
        cmd = [exe, "/nologo", "/std:c11", "/O2", "/fp:strict", "/LD", str(c_path), f"/Fe:{lib_path}"]
    else:
        cmd = [
            exe,
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-shared",
        ]
        if not is_win:
            cmd.append("-fPIC")
        cmd.extend([str(c_path), "-o", str(lib_path)])
        if not is_win:
            cmd.append("-lm")

    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(build_dir))
    if proc.returncode != 0:
        raise RuntimeError(f"C11 compilation failed ({' '.join(cmd)}):\n{proc.stdout}\n{proc.stderr}")

    lib = ctypes.CDLL(str(lib_path))
    fn = getattr(lib, f"zero_{kernel.name}_cpu")
    argtypes: list[Any] = []
    for p in kernel.params:
        if isinstance(p, TensorParam):
            argtypes.append(ctypes.POINTER(ctypes.c_float))
        elif isinstance(p, ScalarParam):
            if p.dtype == "dim":
                argtypes.append(ctypes.c_uint64)
            elif p.dtype == "i64":
                argtypes.append(ctypes.c_int64)
            elif p.dtype == "i32":
                argtypes.append(ctypes.c_int32)
            elif p.dtype == "f32":
                argtypes.append(ctypes.c_float)
            elif p.dtype == "bool":
                argtypes.append(ctypes.c_bool)
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int
    return lib
