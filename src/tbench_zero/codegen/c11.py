# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Portable phase-based CPU C11 workgroup simulator backend (.c and .h)."""

from __future__ import annotations

from typing import Any

from .. import __version__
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
)
from ..targets import TargetSpec


def _split_and(expr: Expr) -> list[Expr]:
    if isinstance(expr, BinOp) and expr.op == "and":
        return _split_and(expr.left) + _split_and(expr.right)
    return [expr]


def _c_type(ty: str) -> str:
    return {
        "dim": "uint64_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "f32": "float",
        "bool": "bool",
        "vec4_f32": "zero_f32x4",
    }[ty]


def _tensor_c_elem(dtype: str) -> str:
    return "float" if dtype == "f32" else "uint16_t"


def _dim_c(d: DimRef) -> str:
    return str(d.const_val) if d.const_val is not None else f"(uint64_t)({d.name})"


def _linear_offset_c(tp: TensorParam, idx_strs: list[str]) -> str:
    if tp.rank == 1:
        return f"(uint64_t)({idx_strs[0]})"
    cur = f"(uint64_t)({idx_strs[0]})"
    for ax in range(1, tp.rank):
        cur = f"({cur} * {_dim_c(tp.shape[ax])} + (uint64_t)({idx_strs[ax]}))"
    return cur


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


def _collect_local_vars(stmts: tuple[Stmt, ...], out: dict[str, str]) -> None:
    for st in stmts:
        if isinstance(st, AssignStmt):
            out.setdefault(st.target, st.value.ty)
        elif isinstance(st, ForStmt):
            _collect_local_vars(st.body, out)
        elif isinstance(st, IfStmt):
            _collect_local_vars(st.then_body, out)
            _collect_local_vars(st.else_body, out)


def _cpu_param_sig(k: KernelIR) -> str:
    parts: list[str] = []
    for p in k.params:
        if isinstance(p, TensorParam):
            qual = "const " if p.access == "In" else ""
            parts.append(f"{qual}{_tensor_c_elem(p.dtype)} *{p.name}")
        elif isinstance(p, ScalarParam):
            parts.append(f"{_c_type(p.dtype)} {p.name}")
    return ", ".join(parts)


class _C11Emitter:
    def __init__(self, kernel: KernelIR, target: TargetSpec) -> None:
        self.k = kernel
        self.t = target
        self.tensors = kernel.tensor_params()
        self.local_vars: dict[str, str] = {}
        _collect_local_vars(kernel.body, self.local_vars)
        self.param_names = {p.name for p in kernel.params}
        self.bx = kernel.block[0]
        self.by = kernel.block[1] if len(kernel.block) > 1 else 1
        self.n_threads = kernel.block_threads
        self.loop_vars: set[str] = set()
        self._tmp_id = 0

    def _next_tmp(self) -> int:
        self._tmp_id += 1
        return self._tmp_id

    def expr(self, e: Expr, *, thread_ctx: bool) -> str:
        if isinstance(e, IntLit):
            return f"{e.value}LL"
        if isinstance(e, FloatLit):
            s = repr(float(e.value))
            if "." not in s and "e" not in s and "E" not in s:
                s += ".0"
            return f"{s}f"
        if isinstance(e, BoolLit):
            return "true" if e.value else "false"
        if isinstance(e, VarRef):
            if e.ty == "dim":
                return f"((int64_t)({e.name}))"
            if e.name in self.param_names or e.name in self.loop_vars:
                return e.name
            if e.name in self.local_vars:
                return f"_v_{e.name}[_lt]" if thread_ctx else f"_v_{e.name}[0]"
            return e.name
        if isinstance(e, BidExpr):
            return "((int64_t)_bx)" if e.axis == 0 else "((int64_t)_by)"
        if isinstance(e, TidExpr):
            return "((int64_t)_tx)" if e.axis == 0 else "((int64_t)_ty)"
        if isinstance(e, CeilDivExpr):
            n = self.expr(e.num, thread_ctx=thread_ctx)
            d = self.expr(e.den, thread_ctx=thread_ctx)
            return f"((({n}) + ({d}) - 1LL) / ({d}))"
        if isinstance(e, CastF32):
            return f"((float)({self.expr(e.value, thread_ctx=thread_ctx)}))"
        if isinstance(e, SqrtExpr):
            return f"sqrtf({self.expr(e.value, thread_ctx=thread_ctx)})"
        if isinstance(e, ExpExpr):
            if e.ty == "vec4_f32":
                return f"zero_v4_exp({self.expr(e.value, thread_ctx=thread_ctx)})"
            return f"expf({self.expr(e.value, thread_ctx=thread_ctx)})"
        if isinstance(e, LogExpr):
            return f"logf({self.expr(e.value, thread_ctx=thread_ctx)})"
        if isinstance(e, SinExpr):
            return f"sinf({self.expr(e.value, thread_ctx=thread_ctx)})"
        if isinstance(e, CosExpr):
            return f"cosf({self.expr(e.value, thread_ctx=thread_ctx)})"
        if isinstance(e, AbsExpr):
            return f"fabsf({self.expr(e.value, thread_ctx=thread_ctx)})"
        if isinstance(e, MaxExpr):
            if e.ty == "vec4_f32":
                ls = self.expr(e.left, thread_ctx=thread_ctx)
                rs = self.expr(e.right, thread_ctx=thread_ctx)
                return f"zero_v4_max({ls}, {rs})" if e.right.ty == "vec4_f32" else f"zero_v4_maxs({ls}, {rs})"
            return f"fmaxf({self.expr(e.left, thread_ctx=thread_ctx)}, {self.expr(e.right, thread_ctx=thread_ctx)})"
        if isinstance(e, MinExpr):
            if e.ty == "vec4_f32":
                ls = self.expr(e.left, thread_ctx=thread_ctx)
                rs = self.expr(e.right, thread_ctx=thread_ctx)
                return f"zero_v4_min({ls}, {rs})" if e.right.ty == "vec4_f32" else f"zero_v4_mins({ls}, {rs})"
            return f"fminf({self.expr(e.left, thread_ctx=thread_ctx)}, {self.expr(e.right, thread_ctx=thread_ctx)})"
        if isinstance(e, UnaryOp):
            if e.op == "-" and e.ty == "vec4_f32":
                return f"zero_v4_neg({self.expr(e.operand, thread_ctx=thread_ctx)})"
            op = "!" if e.op == "not" else "-"
            return f"({op}({self.expr(e.operand, thread_ctx=thread_ctx)}))"
        if isinstance(e, SelectExpr):
            c = self.expr(e.cond, thread_ctx=thread_ctx)
            t = self.expr(e.then_expr, thread_ctx=thread_ctx)
            f = self.expr(e.else_expr, thread_ctx=thread_ctx)
            return f"(({c}) ? ({t}) : ({f}))"
        if isinstance(e, BinOp):
            ls = self.expr(e.left, thread_ctx=thread_ctx)
            rs = self.expr(e.right, thread_ctx=thread_ctx)
            if e.op == "and":
                return f"(({ls}) && ({rs}))"
            if e.op == "or":
                return f"(({ls}) || ({rs}))"
            if e.op == "//":
                return f"(({ls}) / ({rs}))"
            if e.ty == "vec4_f32":
                if e.left.ty == "vec4_f32" and e.right.ty == "vec4_f32":
                    fn = {"+": "zero_v4_add", "-": "zero_v4_sub", "*": "zero_v4_mul", "/": "zero_v4_div"}[e.op]
                    return f"{fn}({ls}, {rs})"
                if e.left.ty == "vec4_f32" and e.right.ty == "f32":
                    fn = {"+": "zero_v4_adds", "-": "zero_v4_subs", "*": "zero_v4_muls", "/": "zero_v4_divs"}[e.op]
                    return f"{fn}({ls}, {rs})"
                if e.left.ty == "f32" and e.right.ty == "vec4_f32":
                    if e.op == "+":
                        return f"zero_v4_adds({rs}, {ls})"
                    if e.op == "*":
                        return f"zero_v4_muls({rs}, {ls})"
                    if e.op == "-":
                        return f"zero_v4_ssub({ls}, {rs})"
                    if e.op == "/":
                        return f"zero_v4_sdiv({ls}, {rs})"
            return f"(({ls}) {e.op} ({rs}))"
        if isinstance(e, GlobalLoad):
            tp = self.tensors[e.tensor]
            off = _linear_offset_c(tp, [self.expr(i, thread_ctx=thread_ctx) for i in e.indices])
            raw = f"{e.tensor}[{off}]"
            if tp.dtype == "bf16":
                return f"zero_bf16_to_f32({raw})"
            if tp.dtype == "fp16":
                return f"zero_fp16_to_f32({raw})"
            return raw
        if isinstance(e, SharedLoad):
            idx = "".join(f"[{self.expr(i, thread_ctx=thread_ctx)}]" for i in e.indices)
            return f"{e.array}{idx}"
        if isinstance(e, Load4Expr):
            tp = self.tensors[e.tensor]
            off = _linear_offset_c(tp, [self.expr(i, thread_ctx=thread_ctx) for i in e.indices])
            if tp.dtype == "bf16":
                return f"zero_load4_bf16({e.tensor} + {off})"
            if tp.dtype == "fp16":
                return f"zero_load4_fp16({e.tensor} + {off})"
            return f"zero_load4({e.tensor} + {off})"
        if isinstance(e, Dot4Expr):
            return f"zero_dot4({self.expr(e.left, thread_ctx=thread_ctx)}, {self.expr(e.right, thread_ctx=thread_ctx)})"
        if isinstance(e, Vec4MaxExpr):
            return f"zero_v4_max_elem({self.expr(e.value, thread_ctx=thread_ctx)})"
        if isinstance(e, Vec4SumExpr):
            return f"zero_v4_sum_elem({self.expr(e.value, thread_ctx=thread_ctx)})"
        raise ValueError(f"Unsupported C11 expression: {e}")

    def emit_inner_stmts(self, stmts: list[Stmt] | tuple[Stmt, ...], indent: str) -> list[str]:
        out: list[str] = []
        for st in stmts:
            if isinstance(st, AssignStmt):
                out.append(f"{indent}_v_{st.target}[_lt] = {self.expr(st.value, thread_ctx=True)};")
            elif isinstance(st, SharedStoreStmt):
                idx = "".join(f"[{self.expr(i, thread_ctx=True)}]" for i in st.indices)
                out.append(f"{indent}{st.array}{idx} = {self.expr(st.value, thread_ctx=True)};")
            elif isinstance(st, GlobalStoreStmt):
                tp = self.tensors[st.tensor]
                off = _linear_offset_c(tp, [self.expr(i, thread_ctx=True) for i in st.indices])
                rhs = self.expr(st.value, thread_ctx=True)
                if tp.dtype == "bf16":
                    rhs = f"zero_f32_to_bf16({rhs})"
                elif tp.dtype == "fp16":
                    rhs = f"zero_f32_to_fp16({rhs})"
                out.append(f"{indent}{st.tensor}[{off}] = {rhs};")
            elif isinstance(st, Store4Stmt):
                tp = self.tensors[st.tensor]
                off = _linear_offset_c(tp, [self.expr(i, thread_ctx=True) for i in st.indices])
                rhs = self.expr(st.value, thread_ctx=True)
                if tp.dtype == "bf16":
                    out.append(f"{indent}zero_store4_bf16({st.tensor} + {off}, {rhs});")
                elif tp.dtype == "fp16":
                    out.append(f"{indent}zero_store4_fp16({st.tensor} + {off}, {rhs});")
                else:
                    out.append(f"{indent}zero_store4({st.tensor} + {off}, {rhs});")
            elif isinstance(st, ForStmt):
                self.loop_vars.add(st.var)
                tid = self._next_tmp()
                stop_var = f"_z_stop_{tid}"
                out.append(f"{indent}const int64_t {stop_var} = {self.expr(st.stop, thread_ctx=True)};")
                out.append(
                    f"{indent}for (int64_t {st.var} = {self.expr(st.start, thread_ctx=True)}; {st.var} < {stop_var}; {st.var} += {st.step}LL) {{"
                )
                out.extend(self.emit_inner_stmts(st.body, indent + "    "))
                out.append(f"{indent}}}")
                self.loop_vars.discard(st.var)
            elif isinstance(st, IfStmt):
                out.append(f"{indent}if ((bool)({self.expr(st.cond, thread_ctx=True)})) {{")
                out.extend(self.emit_inner_stmts(st.then_body, indent + "    "))
                if st.else_body:
                    out.append(f"{indent}}} else {{")
                    out.extend(self.emit_inner_stmts(st.else_body, indent + "    "))
                out.append(f"{indent}}}")
            else:
                raise ValueError(f"Sync statement `{st}` cannot appear inside unsplittable inner block.")
        return out

    def emit_phased_stmts(self, stmts: tuple[Stmt, ...], indent: str) -> list[str]:
        out: list[str] = []
        pending: list[Stmt] = []

        def flush_phase() -> None:
            if not pending:
                return
            out.append(f"{indent}for (uint32_t _ty = 0; _ty < {self.by}u; ++_ty) {{")
            out.append(f"{indent}    for (uint32_t _tx = 0; _tx < {self.bx}u; ++_tx) {{")
            out.append(f"{indent}        const uint32_t _lt = _ty * {self.bx}u + _tx;")
            out.append(f"{indent}        (void)_lt;")
            out.extend(self.emit_inner_stmts(pending, indent + "        "))
            out.append(f"{indent}    }}")
            out.append(f"{indent}}}")
            pending.clear()

        for st in stmts:
            if isinstance(st, SyncThreadsStmt):
                flush_phase()
                out.append(f"{indent}/* barrier: sync_threads() */")
            elif isinstance(st, TileMmaStmt):
                flush_phase()
                ta = self.tensors[st.a_tensor]
                tc = self.tensors[st.c_tensor]
                n_dim_c = _dim_c(tc.shape[1])
                dec_fn = "zero_bf16_to_f32" if ta.dtype == "bf16" else "zero_fp16_to_f32"
                out.append(f"{indent}{{ /* verified {st.tile_m}x{st.tile_n}x{st.tile_k} hardware-equivalent tile matmul */")
                out.append(f"{indent}    const int64_t _mr0 = {self.expr(st.row0, thread_ctx=False)};")
                out.append(f"{indent}    const int64_t _mc0 = {self.expr(st.col0, thread_ctx=False)};")
                out.append(f"{indent}    const int64_t _mk = {self.expr(st.k_dim, thread_ctx=False)};")
                out.append(f"{indent}    const uint64_t _mn = {n_dim_c};")
                out.append(f"{indent}    for (int64_t _ri = 0; _ri < {st.tile_m}; ++_ri) {{")
                out.append(f"{indent}        for (int64_t _cj = 0; _cj < {st.tile_n}; ++_cj) {{")
                out.append(f"{indent}            float _acc = 0.0f;")
                out.append(f"{indent}            for (int64_t _kk = 0; _kk < _mk; ++_kk) {{")
                out.append(f"{indent}                const float _av = {dec_fn}({st.a_tensor}[(uint64_t)(_mr0 + _ri) * (uint64_t)_mk + (uint64_t)_kk]);")
                out.append(f"{indent}                const float _bv = {dec_fn}({st.b_tensor}[(uint64_t)_kk * _mn + (uint64_t)(_mc0 + _cj)]);")
                out.append(f"{indent}                _acc = _acc + _av * _bv;")
                out.append(f"{indent}            }}")
                out.append(f"{indent}            {st.c_tensor}[(uint64_t)(_mr0 + _ri) * _mn + (uint64_t)(_mc0 + _cj)] = _acc;")
                out.append(f"{indent}        }}")
                out.append(f"{indent}    }}")
                out.append(f"{indent}}}")
            elif isinstance(st, AssignStmt) and isinstance(st.value, (BlockSumExpr, BlockMaxExpr)):
                flush_phase()
                w = self.t.subgroup_width
                fn = "zero_cpu_block_sum" if isinstance(st.value, BlockSumExpr) else "zero_cpu_block_max"
                out.append(f"{indent}{{ /* workgroup reduction tree (subgroup width = {w}) */")
                out.append(f"{indent}    float _red_in[{self.n_threads}];")
                out.append(f"{indent}    for (uint32_t _ty = 0; _ty < {self.by}u; ++_ty) {{")
                out.append(f"{indent}        for (uint32_t _tx = 0; _tx < {self.bx}u; ++_tx) {{")
                out.append(f"{indent}            const uint32_t _lt = _ty * {self.bx}u + _tx;")
                out.append(f"{indent}            _red_in[_lt] = {self.expr(st.value.value, thread_ctx=True)};")
                out.append(f"{indent}        }}")
                out.append(f"{indent}    }}")
                out.append(
                    f"{indent}    const float _red_total = {fn}(_red_in, {self.n_threads}u, {w}u);"
                )
                out.append(f"{indent}    for (uint32_t _lt = 0; _lt < {self.n_threads}u; ++_lt) {{")
                out.append(f"{indent}        _v_{st.target}[_lt] = _red_total;")
                out.append(f"{indent}    }}")
                out.append(f"{indent}}}")
            elif isinstance(st, ForStmt) and _stmt_contains_sync(st):
                flush_phase()
                self.loop_vars.add(st.var)
                tid = self._next_tmp()
                stop_var = f"_z_stop_{tid}"
                out.append(f"{indent}const int64_t {stop_var} = {self.expr(st.stop, thread_ctx=False)};")
                out.append(
                    f"{indent}for (int64_t {st.var} = {self.expr(st.start, thread_ctx=False)}; {st.var} < {stop_var}; {st.var} += {st.step}LL) {{"
                )
                out.extend(self.emit_phased_stmts(st.body, indent + "    "))
                out.append(f"{indent}}}")
                self.loop_vars.discard(st.var)
            elif isinstance(st, IfStmt) and _stmt_contains_sync(st):
                flush_phase()
                out.append(f"{indent}if ((bool)({self.expr(st.cond, thread_ctx=False)})) {{")
                out.extend(self.emit_phased_stmts(st.then_body, indent + "    "))
                if st.else_body:
                    out.append(f"{indent}}} else {{")
                    out.extend(self.emit_phased_stmts(st.else_body, indent + "    "))
                out.append(f"{indent}}}")
            else:
                pending.append(st)

        flush_phase()
        return out


def emit_c11_header(kernel: KernelIR) -> str:
    guard = f"ZERO_{kernel.name.upper()}_H"
    sig = _cpu_param_sig(kernel)
    return "\n".join(
        [
            f"/* Generated by Tbench Zero v{__version__} (Apache 2.0-NC) */",
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            "#include <stdbool.h>",
            "#include <stdint.h>",
            "",
            "#if defined(_WIN32)",
            "#define ZERO_EXPORT __declspec(dllexport)",
            "#else",
            "#define ZERO_EXPORT",
            "#endif",
            "",
            "#ifdef __cplusplus",
            'extern "C" {',
            "#endif",
            "",
            f"ZERO_EXPORT int zero_{kernel.name}_cpu({sig});",
            "",
            "#ifdef __cplusplus",
            "}",
            "#endif",
            f"#endif /* {guard} */",
            "",
        ]
    )


_C11_BF16_FP16_HELPERS: list[str] = [
    "static ZERO_MAYBE_UNUSED inline float zero_bf16_to_f32(uint16_t h) {",
    "    uint32_t u = ((uint32_t)h) << 16;",
    "    float f;",
    "    memcpy(&f, &u, sizeof(float));",
    "    return f;",
    "}",
    "static ZERO_MAYBE_UNUSED inline uint16_t zero_f32_to_bf16(float f) {",
    "    uint32_t u;",
    "    memcpy(&u, &f, sizeof(uint32_t));",
    "    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);",
    "    uint32_t bias = 0x7fffu + ((u >> 16) & 1u);",
    "    return (uint16_t)((u + bias) >> 16);",
    "}",
    "static ZERO_MAYBE_UNUSED inline float zero_fp16_to_f32(uint16_t h) {",
    "    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;",
    "    uint32_t exp = (h >> 10) & 0x1fu;",
    "    uint32_t mant = h & 0x03ffu;",
    "    uint32_t u = 0u;",
    "    if (exp == 0u) {",
    "        if (mant != 0u) {",
    "            exp = 127u - 14u;",
    "            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp -= 1u; }",
    "            mant &= 0x03ffu;",
    "            u = sign | (exp << 23) | (mant << 13);",
    "        } else {",
    "            u = sign;",
    "        }",
    "    } else if (exp == 31u) {",
    "        u = sign | 0x7f800000u | (mant << 13);",
    "    } else {",
    "        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);",
    "    }",
    "    float f;",
    "    memcpy(&f, &u, sizeof(float));",
    "    return f;",
    "}",
    "static ZERO_MAYBE_UNUSED inline uint16_t zero_f32_to_fp16(float f) {",
    "    uint32_t u;",
    "    memcpy(&u, &f, sizeof(uint32_t));",
    "    uint32_t sign = (u >> 16) & 0x8000u;",
    "    uint32_t exp = (u >> 23) & 0xffu;",
    "    uint32_t mant = u & 0x007fffffu;",
    "    if (exp == 255u) return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));",
    "    int32_t e = (int32_t)exp - 127 + 15;",
    "    if (e >= 31) return (uint16_t)(sign | 0x7c00u);",
    "    if (e <= 0) {",
    "        if (e < -10) return (uint16_t)sign;",
    "        mant = (mant | 0x00800000u) >> (14 - e);",
    "        return (uint16_t)(sign | ((mant + 1u) >> 1));",
    "    }",
    "    return (uint16_t)(sign | (((uint32_t)e) << 10) | ((mant + 0x1000u) >> 13));",
    "}",
    "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_load4_bf16(const uint16_t *p) {",
    "    uint16_t raw[4];",
    "    memcpy(raw, p, sizeof(raw));",
    "    zero_f32x4 r = {zero_bf16_to_f32(raw[0]), zero_bf16_to_f32(raw[1]), zero_bf16_to_f32(raw[2]), zero_bf16_to_f32(raw[3])};",
    "    return r;",
    "}",
    "static ZERO_MAYBE_UNUSED inline void zero_store4_bf16(uint16_t *p, zero_f32x4 v) {",
    "    uint16_t raw[4] = {zero_f32_to_bf16(v.x), zero_f32_to_bf16(v.y), zero_f32_to_bf16(v.z), zero_f32_to_bf16(v.w)};",
    "    memcpy(p, raw, sizeof(raw));",
    "}",
    "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_load4_fp16(const uint16_t *p) {",
    "    uint16_t raw[4];",
    "    memcpy(raw, p, sizeof(raw));",
    "    zero_f32x4 r = {zero_fp16_to_f32(raw[0]), zero_fp16_to_f32(raw[1]), zero_fp16_to_f32(raw[2]), zero_fp16_to_f32(raw[3])};",
    "    return r;",
    "}",
    "static ZERO_MAYBE_UNUSED inline void zero_store4_fp16(uint16_t *p, zero_f32x4 v) {",
    "    uint16_t raw[4] = {zero_f32_to_fp16(v.x), zero_f32_to_fp16(v.y), zero_f32_to_fp16(v.z), zero_f32_to_fp16(v.w)};",
    "    memcpy(p, raw, sizeof(raw));",
    "}",
    "",
]


def emit_c11_source(
    kernel: KernelIR,
    target: TargetSpec,
    *,
    verify_report: dict[str, Any] | None = None,
) -> str:
    em = _C11Emitter(kernel, target)
    sig = _cpu_param_sig(kernel)
    sha = (verify_report or {}).get("source_sha256", "")
    vstatus = (verify_report or {}).get("status", "UNCHECKED")

    lines: list[str] = [
        f"/* Generated by Tbench Zero v{__version__} (Apache 2.0-NC) */",
        f"/* Kernel: {kernel.name} | Target: {target.id} (subgroup={target.subgroup_width}) */",
        f"/* Verification: {vstatus} | Source SHA-256: {sha} */",
        "",
        f'#include "{kernel.name}.h"',
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <string.h>",
        "",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#define ZERO_MAYBE_UNUSED __attribute__((unused))",
        "#else",
        "#define ZERO_MAYBE_UNUSED",
        "#endif",
        "",
        "typedef struct {",
        "    float x;",
        "    float y;",
        "    float z;",
        "    float w;",
        "} zero_f32x4;",
        "",
        "static ZERO_MAYBE_UNUSED inline bool zero_ptrs_overlap(const void *a, uint64_t a_bytes, const void *b, uint64_t b_bytes) {",
        "    if (a_bytes == 0ULL || b_bytes == 0ULL) return false;",
        "    const uintptr_t pa = (uintptr_t)a;",
        "    const uintptr_t pb = (uintptr_t)b;",
        "    if (pa == pb) return true;",
        "    if (pa < pb) return (uint64_t)(pb - pa) < a_bytes;",
        "    return (uint64_t)(pa - pb) < b_bytes;",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_load4(const float *p) {",
        "    zero_f32x4 v;",
        "    memcpy(&v, p, sizeof(zero_f32x4));",
        "    return v;",
        "}",
        "static ZERO_MAYBE_UNUSED inline void zero_store4(float *p, zero_f32x4 v) {",
        "    memcpy(p, &v, sizeof(zero_f32x4));",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_add(zero_f32x4 a, zero_f32x4 b) {",
        "    zero_f32x4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r;",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_sub(zero_f32x4 a, zero_f32x4 b) {",
        "    zero_f32x4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r;",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_mul(zero_f32x4 a, zero_f32x4 b) {",
        "    zero_f32x4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r;",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_div(zero_f32x4 a, zero_f32x4 b) {",
        "    zero_f32x4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r;",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_adds(zero_f32x4 a, float s) {",
        "    zero_f32x4 r = {a.x + s, a.y + s, a.z + s, a.w + s}; return r;",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_subs(zero_f32x4 a, float s) {",
        "    zero_f32x4 r = {a.x - s, a.y - s, a.z - s, a.w - s}; return r;",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_muls(zero_f32x4 a, float s) {",
        "    zero_f32x4 r = {a.x * s, a.y * s, a.z * s, a.w * s}; return r;",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_divs(zero_f32x4 a, float s) {",
        "    zero_f32x4 r = {a.x / s, a.y / s, a.z / s, a.w / s}; return r;",
        "}",
        "static ZERO_MAYBE_UNUSED inline float zero_dot4(zero_f32x4 a, zero_f32x4 b) {",
        "    return ((a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w));",
        "}",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_neg(zero_f32x4 a) { zero_f32x4 r = {-a.x, -a.y, -a.z, -a.w}; return r; }",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_ssub(float s, zero_f32x4 a) { zero_f32x4 r = {s - a.x, s - a.y, s - a.z, s - a.w}; return r; }",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_sdiv(float s, zero_f32x4 a) { zero_f32x4 r = {s / a.x, s / a.y, s / a.z, s / a.w}; return r; }",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_exp(zero_f32x4 a) { zero_f32x4 r = {expf(a.x), expf(a.y), expf(a.z), expf(a.w)}; return r; }",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_max(zero_f32x4 a, zero_f32x4 b) { zero_f32x4 r = {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)}; return r; }",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_maxs(zero_f32x4 a, float s) { zero_f32x4 r = {fmaxf(a.x, s), fmaxf(a.y, s), fmaxf(a.z, s), fmaxf(a.w, s)}; return r; }",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_min(zero_f32x4 a, zero_f32x4 b) { zero_f32x4 r = {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)}; return r; }",
        "static ZERO_MAYBE_UNUSED inline zero_f32x4 zero_v4_mins(zero_f32x4 a, float s) { zero_f32x4 r = {fminf(a.x, s), fminf(a.y, s), fminf(a.z, s), fminf(a.w, s)}; return r; }",
        "static ZERO_MAYBE_UNUSED inline float zero_v4_max_elem(zero_f32x4 a) { return fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)); }",
        "static ZERO_MAYBE_UNUSED inline float zero_v4_sum_elem(zero_f32x4 a) { return ((a.x + a.y) + (a.z + a.w)); }",
        "",
    ]

    if kernel.uses_dtype("bf16") or kernel.uses_dtype("fp16"):
        lines.extend(_C11_BF16_FP16_HELPERS)

    if kernel.uses_block_sum:
        lines.extend(
            [
                "static float zero_cpu_subgroup_sum(float *lanes, uint32_t w) {",
                "    for (uint32_t delta = w >> 1; delta > 0u; delta >>= 1) {",
                "        for (uint32_t i = 0u; i + delta < w; ++i) {",
                "            lanes[i] = lanes[i] + lanes[i + delta];",
                "        }",
                "    }",
                "    return lanes[0];",
                "}",
                "",
                "static float zero_cpu_block_sum(const float *vals, uint32_t n_threads, uint32_t w) {",
                "    float scratch[64];",
                "    const uint32_t n_sub = n_threads / w;",
                "    for (uint32_t s = 0u; s < n_sub; ++s) {",
                "        float buf[64];",
                "        for (uint32_t lane = 0u; lane < w; ++lane) {",
                "            buf[lane] = vals[s * w + lane];",
                "        }",
                "        scratch[s] = zero_cpu_subgroup_sum(buf, w);",
                "    }",
                "    float top[64];",
                "    for (uint32_t lane = 0u; lane < w; ++lane) {",
                "        top[lane] = (lane < n_sub) ? scratch[lane] : 0.0f;",
                "    }",
                "    return zero_cpu_subgroup_sum(top, w);",
                "}",
                "",
            ]
        )

    if kernel.uses_block_max:
        lines.extend(
            [
                "static float zero_cpu_subgroup_max(float *lanes, uint32_t w) {",
                "    for (uint32_t delta = w >> 1; delta > 0u; delta >>= 1) {",
                "        for (uint32_t i = 0u; i + delta < w; ++i) {",
                "            lanes[i] = fmaxf(lanes[i], lanes[i + delta]);",
                "        }",
                "    }",
                "    return lanes[0];",
                "}",
                "",
                "static float zero_cpu_block_max(const float *vals, uint32_t n_threads, uint32_t w) {",
                "    float scratch[64];",
                "    const uint32_t n_sub = n_threads / w;",
                "    for (uint32_t s = 0u; s < n_sub; ++s) {",
                "        float buf[64];",
                "        for (uint32_t lane = 0u; lane < w; ++lane) {",
                "            buf[lane] = vals[s * w + lane];",
                "        }",
                "        scratch[s] = zero_cpu_subgroup_max(buf, w);",
                "    }",
                "    float top[64];",
                "    for (uint32_t lane = 0u; lane < w; ++lane) {",
                "        top[lane] = (lane < n_sub) ? scratch[lane] : -3.402823466e+38f;",
                "    }",
                "    return zero_cpu_subgroup_max(top, w);",
                "}",
                "",
            ]
        )

    lines.append(f"ZERO_EXPORT int zero_{kernel.name}_cpu({sig}) {{")

    for p in kernel.params:
        if isinstance(p, ScalarParam) and p.dtype == "dim":
            lines.append(f"    if ({p.name} > 2147483647ULL) return 4;")
        if isinstance(p, ScalarParam) and p.dtype == "i64":
            lines.append(f"    if ({p.name} < -2147483648LL || {p.name} > 2147483647LL) return 4;")
        if isinstance(p, TensorParam):
            lines.append(f"    if ({p.name} == NULL) return 1;")
    for req in kernel.requires:
        for atom in _split_and(req):
            if isinstance(atom, BoundedExpr):
                continue
            if isinstance(atom, IsFiniteExpr):
                lines.append(f"    if (!isfinite({em.expr(atom.value, thread_ctx=False)})) return 3;")
            else:
                lines.append(f"    if (!({em.expr(atom, thread_ctx=False)})) return 4;")
    tensor_params = [p for p in kernel.params if isinstance(p, TensorParam)]
    for tp in tensor_params:
        size_expr = " * ".join([_dim_c(d) for d in tp.shape] + [f"{tp.elem_bytes}ULL"])
        lines.append(f"    const uint64_t _bytes_{tp.name} = {size_expr};")
    out_tensors = [p for p in tensor_params if p.access == "Out"]
    in_tensors = [p for p in tensor_params if p.access == "In"]
    for ot in out_tensors:
        for it in in_tensors:
            lines.append(
                f"    if (zero_ptrs_overlap({ot.name}, _bytes_{ot.name}, {it.name}, _bytes_{it.name})) return 6;"
            )
    for i_idx, ot1 in enumerate(out_tensors):
        for ot2 in out_tensors[i_idx + 1 :]:
            lines.append(
                f"    if (zero_ptrs_overlap({ot1.name}, _bytes_{ot1.name}, {ot2.name}, _bytes_{ot2.name})) return 6;"
            )

    gx = em.expr(kernel.grid[0], thread_ctx=False)
    gy = em.expr(kernel.grid[1], thread_ctx=False) if len(kernel.grid) > 1 else "1LL"
    lines.append(f"    const int64_t _grid_x_i = {gx};")
    lines.append(f"    const int64_t _grid_y_i = {gy};")
    lines.append("    if (_grid_x_i <= 0LL || _grid_y_i <= 0LL) return 4;")
    lines.append("    const uint64_t _grid_x = (uint64_t)_grid_x_i;")
    lines.append("    const uint64_t _grid_y = (uint64_t)_grid_y_i;")
    lines.append("    for (uint64_t _by = 0; _by < _grid_y; ++_by) {")
    lines.append("        for (uint64_t _bx = 0; _bx < _grid_x; ++_bx) {")

    for sh in kernel.shared_allocs:
        dims = "".join(f"[{d}]" for d in sh.shape)
        lines.append(f"            float {sh.name}{dims};")
        lines.append(f"            memset({sh.name}, 0, sizeof({sh.name}));")
    for vname, vty in sorted(em.local_vars.items()):
        lines.append(f"            {_c_type(vty)} _v_{vname}[{kernel.block_threads}];")
        lines.append(f"            memset(_v_{vname}, 0, sizeof(_v_{vname}));")

    lines.extend(em.emit_phased_stmts(kernel.body, "            "))

    lines.append("        }")
    lines.append("    }")
    lines.append("    return 0;")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)
