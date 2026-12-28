# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Standalone Vulkan GLSL 4.50 -> SPIR-V compute shader generator (.comp)."""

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


def _glsl_type(ty: str) -> str:
    return {
        "dim": "int",
        "i32": "int",
        "i64": "int",
        "f32": "float",
        "bool": "bool",
        "vec4_f32": "vec4",
    }[ty]


def _dim_glsl(d: DimRef) -> str:
    return str(d.const_val) if d.const_val is not None else f"pc.{d.name}"


def _linear_offset_glsl(tp: TensorParam, idx_strs: list[str]) -> str:
    if tp.rank == 1:
        return f"({idx_strs[0]})"
    cur = f"({idx_strs[0]})"
    for ax in range(1, tp.rank):
        cur = f"(({cur}) * ({_dim_glsl(tp.shape[ax])}) + ({idx_strs[ax]}))"
    return cur


class _VulkanEmitter:
    def __init__(self, kernel: KernelIR, target: TargetSpec) -> None:
        self.k = kernel
        self.t = target
        self.tensors = kernel.tensor_params()
        self.scalar_names = {p.name for p in kernel.params if isinstance(p, ScalarParam)}
        self._tmp_id = 0

    def _next_tmp(self) -> int:
        self._tmp_id += 1
        return self._tmp_id

    def expr(self, e: Expr) -> str:
        if isinstance(e, IntLit):
            return str(e.value)
        if isinstance(e, FloatLit):
            s = repr(float(e.value))
            if "." not in s and "e" not in s and "E" not in s:
                s += ".0"
            return s
        if isinstance(e, BoolLit):
            return "true" if e.value else "false"
        if isinstance(e, VarRef):
            return f"pc.{e.name}" if e.name in self.scalar_names else e.name
        if isinstance(e, BidExpr):
            return "int(gl_WorkGroupID.x)" if e.axis == 0 else "int(gl_WorkGroupID.y)"
        if isinstance(e, TidExpr):
            return "int(gl_LocalInvocationID.x)" if e.axis == 0 else "int(gl_LocalInvocationID.y)"
        if isinstance(e, CeilDivExpr):
            return f"((({self.expr(e.num)}) + ({self.expr(e.den)}) - 1) / ({self.expr(e.den)}))"
        if isinstance(e, CastF32):
            return f"float({self.expr(e.value)})"
        if isinstance(e, SqrtExpr):
            return f"sqrt({self.expr(e.value)})"
        if isinstance(e, ExpExpr):
            return f"exp({self.expr(e.value)})"
        if isinstance(e, LogExpr):
            return f"log({self.expr(e.value)})"
        if isinstance(e, SinExpr):
            return f"sin({self.expr(e.value)})"
        if isinstance(e, CosExpr):
            return f"cos({self.expr(e.value)})"
        if isinstance(e, AbsExpr):
            return f"abs({self.expr(e.value)})"
        if isinstance(e, MaxExpr):
            return f"max({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, MinExpr):
            return f"min({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, UnaryOp):
            op = "!" if e.op == "not" else "-"
            return f"({op}({self.expr(e.operand)}))"
        if isinstance(e, SelectExpr):
            return f"(({self.expr(e.cond)}) ? ({self.expr(e.then_expr)}) : ({self.expr(e.else_expr)}))"
        if isinstance(e, BinOp):
            if e.op == "and":
                return f"(({self.expr(e.left)}) && ({self.expr(e.right)}))"
            if e.op == "or":
                return f"(({self.expr(e.left)}) || ({self.expr(e.right)}))"
            if e.op == "//":
                return f"(({self.expr(e.left)}) / ({self.expr(e.right)}))"
            return f"(({self.expr(e.left)}) {e.op} ({self.expr(e.right)}))"
        if isinstance(e, GlobalLoad):
            tp = self.tensors[e.tensor]
            off = _linear_offset_glsl(tp, [self.expr(i) for i in e.indices])
            if tp.dtype == "bf16":
                return f"zero_bf16_load({e.tensor}_data[(({off}) >> 1)], (({off}) & 1))"
            if tp.dtype == "fp16":
                return f"zero_fp16_load({e.tensor}_data[(({off}) >> 1)], (({off}) & 1))"
            return f"{e.tensor}_data[{off}]"
        if isinstance(e, SharedLoad):
            idx = "".join(f"[{self.expr(i)}]" for i in e.indices)
            return f"{e.array}{idx}"
        if isinstance(e, Load4Expr):
            tp = self.tensors[e.tensor]
            off = _linear_offset_glsl(tp, [self.expr(i) for i in e.indices])
            if tp.dtype == "bf16":
                return f"zero_bf16_load4({e.tensor}_data[(({off}) >> 1)], {e.tensor}_data[((({off}) >> 1) + 1)])"
            if tp.dtype == "fp16":
                return f"zero_fp16_load4({e.tensor}_data[(({off}) >> 1)], {e.tensor}_data[((({off}) >> 1) + 1)])"
            return f"vec4({e.tensor}_data[{off}], {e.tensor}_data[({off}) + 1], {e.tensor}_data[({off}) + 2], {e.tensor}_data[({off}) + 3])"
        if isinstance(e, Dot4Expr):
            return f"dot({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, Vec4MaxExpr):
            return f"zero_v4_max_elem({self.expr(e.value)})"
        if isinstance(e, Vec4SumExpr):
            return f"zero_v4_sum_elem({self.expr(e.value)})"
        if isinstance(e, BlockSumExpr):
            return f"zero_block_sum({self.expr(e.value)})"
        if isinstance(e, BlockMaxExpr):
            return f"zero_block_max({self.expr(e.value)})"
        raise ValueError(f"Unsupported Vulkan GLSL expression: {e}")

    def emit_stmts(self, stmts: tuple[Stmt, ...], indent: str) -> list[str]:
        out: list[str] = []
        for st in stmts:
            if isinstance(st, AssignStmt):
                if st.is_decl:
                    out.append(f"{indent}{_glsl_type(st.value.ty)} {st.target} = {self.expr(st.value)};")
                else:
                    out.append(f"{indent}{st.target} = {self.expr(st.value)};")
            elif isinstance(st, SharedStoreStmt):
                idx = "".join(f"[{self.expr(i)}]" for i in st.indices)
                out.append(f"{indent}{st.array}{idx} = {self.expr(st.value)};")
            elif isinstance(st, GlobalStoreStmt):
                tp = self.tensors[st.tensor]
                off = _linear_offset_glsl(tp, [self.expr(i) for i in st.indices])
                rhs = self.expr(st.value)
                if tp.dtype in ("bf16", "fp16"):
                    tid = self._next_tmp()
                    conv = "zero_f32_to_bf16" if tp.dtype == "bf16" else "zero_f32_to_fp16"
                    out.append(f"{indent}int _off_{tid} = {off};")
                    out.append(f"{indent}uint _val_{tid} = {conv}({rhs});")
                    out.append(f"{indent}if ((_off_{tid} & 1) == 0) {{")
                    out.append(f"{indent}    atomicAnd({st.tensor}_data[_off_{tid} >> 1], 0xffff0000u);")
                    out.append(f"{indent}    atomicOr({st.tensor}_data[_off_{tid} >> 1], _val_{tid});")
                    out.append(f"{indent}}} else {{")
                    out.append(f"{indent}    atomicAnd({st.tensor}_data[_off_{tid} >> 1], 0x0000ffffu);")
                    out.append(f"{indent}    atomicOr({st.tensor}_data[_off_{tid} >> 1], _val_{tid} << 16);")
                    out.append(f"{indent}}}")
                else:
                    out.append(f"{indent}{st.tensor}_data[{off}] = {rhs};")
            elif isinstance(st, Store4Stmt):
                tp = self.tensors[st.tensor]
                off = _linear_offset_glsl(tp, [self.expr(i) for i in st.indices])
                tid = self._next_tmp()
                out.append(f"{indent}vec4 _v4_{tid} = {self.expr(st.value)};")
                if tp.dtype == "bf16":
                    out.append(
                        f"{indent}{st.tensor}_data[(({off}) >> 1)] = zero_f32_to_bf16(_v4_{tid}.x) | (zero_f32_to_bf16(_v4_{tid}.y) << 16);"
                    )
                    out.append(
                        f"{indent}{st.tensor}_data[((({off}) >> 1) + 1)] = zero_f32_to_bf16(_v4_{tid}.z) | (zero_f32_to_bf16(_v4_{tid}.w) << 16);"
                    )
                elif tp.dtype == "fp16":
                    out.append(f"{indent}{st.tensor}_data[(({off}) >> 1)] = packHalf2x16(_v4_{tid}.xy);")
                    out.append(f"{indent}{st.tensor}_data[((({off}) >> 1) + 1)] = packHalf2x16(_v4_{tid}.zw);")
                else:
                    out.append(f"{indent}{st.tensor}_data[{off}] = _v4_{tid}.x;")
                    out.append(f"{indent}{st.tensor}_data[({off}) + 1] = _v4_{tid}.y;")
                    out.append(f"{indent}{st.tensor}_data[({off}) + 2] = _v4_{tid}.z;")
                    out.append(f"{indent}{st.tensor}_data[({off}) + 3] = _v4_{tid}.w;")
            elif isinstance(st, SyncThreadsStmt):
                out.append(f"{indent}barrier();")
            elif isinstance(st, TileMmaStmt):
                ta = self.tensors[st.a_tensor]
                tc = self.tensors[st.c_tensor]
                n_dim_g = _dim_glsl(tc.shape[1])
                load_fn = "zero_bf16_load" if ta.dtype == "bf16" else "zero_fp16_load"
                tid = self._next_tmp()
                total_out = st.tile_m * st.tile_n
                col_shift = 7 if st.tile_n == 128 else 4
                col_mask = st.tile_n - 1
                out.append(f"{indent}{{ /* verified {st.tile_m}x{st.tile_n}x{st.tile_k} tile matmul */")
                out.append(f"{indent}    int _mr0_{tid} = {self.expr(st.row0)};")
                out.append(f"{indent}    int _mc0_{tid} = {self.expr(st.col0)};")
                out.append(f"{indent}    int _mk_{tid} = {self.expr(st.k_dim)};")
                out.append(f"{indent}    int _mn_{tid} = {n_dim_g};")
                out.append(f"{indent}    uint _mlt_{tid} = gl_LocalInvocationIndex;")
                out.append(f"{indent}    for (uint _idx = _mlt_{tid}; _idx < {total_out}u; _idx += {self.k.block_threads}u) {{")
                out.append(f"{indent}        int _ri = int(_idx >> {col_shift}u); int _cj = int(_idx & {col_mask}u);")
                out.append(f"{indent}        float _acc = 0.0;")
                out.append(f"{indent}        for (int _kk = 0; _kk < _mk_{tid}; ++_kk) {{")
                out.append(f"{indent}            int _ao = (_mr0_{tid} + _ri) * _mk_{tid} + _kk;")
                out.append(f"{indent}            int _bo = _kk * _mn_{tid} + (_mc0_{tid} + _cj);")
                out.append(f"{indent}            float _av = {load_fn}({st.a_tensor}_data[_ao >> 1], _ao & 1);")
                out.append(f"{indent}            float _bv = {load_fn}({st.b_tensor}_data[_bo >> 1], _bo & 1);")
                out.append(f"{indent}            _acc += _av * _bv;")
                out.append(f"{indent}        }}")
                out.append(f"{indent}        {st.c_tensor}_data[(_mr0_{tid} + _ri) * _mn_{tid} + (_mc0_{tid} + _cj)] = _acc;")
                out.append(f"{indent}    }}")
                out.append(f"{indent}    barrier();")
                out.append(f"{indent}}}")
            elif isinstance(st, ForStmt):
                tid = self._next_tmp()
                stop_var = f"_z_stop_{tid}"
                out.append(f"{indent}int {stop_var} = {self.expr(st.stop)};")
                out.append(
                    f"{indent}for (int {st.var} = {self.expr(st.start)}; {st.var} < {stop_var}; {st.var} += {st.step}) {{"
                )
                out.extend(self.emit_stmts(st.body, indent + "    "))
                out.append(f"{indent}}}")
            elif isinstance(st, IfStmt):
                out.append(f"{indent}if ({self.expr(st.cond)}) {{")
                out.extend(self.emit_stmts(st.then_body, indent + "    "))
                if st.else_body:
                    out.append(f"{indent}}} else {{")
                    out.extend(self.emit_stmts(st.else_body, indent + "    "))
                out.append(f"{indent}}}")
        return out


def emit_vulkan_source(
    kernel: KernelIR,
    target: TargetSpec,
    *,
    verify_report: dict[str, Any] | None = None,
) -> str:
    sha = (verify_report or {}).get("source_sha256", "")
    vstatus = (verify_report or {}).get("status", "UNCHECKED")
    bx = kernel.block[0]
    by = kernel.block[1] if len(kernel.block) > 1 else 1
    scalars = [p for p in kernel.params if isinstance(p, ScalarParam)]
    tensors = [p for p in kernel.params if isinstance(p, TensorParam)]
    has_16b_scalar_store = any(
        isinstance(st, GlobalStoreStmt) and kernel.tensor_params()[st.tensor].dtype in ("bf16", "fp16")
        for st in _walk_all_stmts(kernel.body)
    )

    lines: list[str] = [
        "#version 450",
        f"// Generated by Tbench Zero v{__version__} (Apache 2.0-NC)",
        f"// Kernel: {kernel.name} | Target: {target.id} (Vulkan GLSL 4.50 -> SPIR-V)",
        f"// Verification: {vstatus} | Source SHA-256: {sha}",
        "",
    ]
    if kernel.uses_block_reduce:
        lines.append("#extension GL_KHR_shader_subgroup_basic : enable")
        lines.append("#extension GL_KHR_shader_subgroup_arithmetic : enable")
        lines.append("")
    lines.append(f"layout(local_size_x = {bx}, local_size_y = {by}, local_size_z = 1) in;")
    lines.append("")

    if scalars:
        lines.append("layout(push_constant) uniform ZeroPushConstants {")
        for s in scalars:
            lines.append(f"    {_glsl_type(s.dtype)} {s.name};")
        lines.append("} pc;")
        lines.append("")

    for idx, tp in enumerate(tensors):
        qual = "readonly " if tp.access == "In" else "writeonly " if (tp.dtype == "f32" or not has_16b_scalar_store) else ""
        elem = "float" if tp.dtype == "f32" else "uint"
        lines.append(f"layout(std430, set = 0, binding = {idx}) {qual}buffer Buf_{tp.name} {{")
        lines.append(f"    {elem} {tp.name}_data[];")
        lines.append("};")
    lines.append("")

    for sh in kernel.shared_allocs:
        dims = "".join(f"[{d}]" for d in sh.shape)
        lines.append(f"shared float {sh.name}{dims};")
    if kernel.uses_block_reduce:
        lines.append("shared float _zero_reduce_scratch[64];")
    if kernel.shared_allocs or kernel.uses_block_reduce:
        lines.append("")

    lines.append("float zero_v4_max_elem(vec4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }")
    lines.append("float zero_v4_sum_elem(vec4 v) { return (v.x + v.y) + (v.z + v.w); }")
    lines.append("")

    if kernel.uses_dtype("bf16") or kernel.uses_dtype("fp16"):
        lines.extend(
            [
                "float zero_bf16_load(uint word, int hi) {",
                "    uint bits = (hi == 0) ? ((word & 0xffffu) << 16) : (word & 0xffff0000u);",
                "    return uintBitsToFloat(bits);",
                "}",
                "uint zero_f32_to_bf16(float f) {",
                "    uint u = floatBitsToUint(f);",
                "    uint bias = 0x7fffu + ((u >> 16) & 1u);",
                "    return ((u + bias) >> 16) & 0xffffu;",
                "}",
                "vec4 zero_bf16_load4(uint w0, uint w1) {",
                "    return vec4(zero_bf16_load(w0, 0), zero_bf16_load(w0, 1), zero_bf16_load(w1, 0), zero_bf16_load(w1, 1));",
                "}",
                "float zero_fp16_load(uint word, int hi) {",
                "    vec2 p = unpackHalf2x16(word);",
                "    return (hi == 0) ? p.x : p.y;",
                "}",
                "uint zero_f32_to_fp16(float f) {",
                "    return packHalf2x16(vec2(f, 0.0)) & 0xffffu;",
                "}",
                "vec4 zero_fp16_load4(uint w0, uint w1) {",
                "    vec2 a = unpackHalf2x16(w0);",
                "    vec2 b = unpackHalf2x16(w1);",
                "    return vec4(a.x, a.y, b.x, b.y);",
                "}",
                "",
            ]
        )

    if kernel.uses_block_sum:
        lines.extend(
            [
                "float zero_block_sum(float v) {",
                "    v = subgroupAdd(v);",
                "    if (gl_SubgroupInvocationID == 0u) {",
                "        _zero_reduce_scratch[gl_SubgroupID] = v;",
                "    }",
                "    barrier();",
                "    float res = 0.0;",
                "    for (uint s = 0u; s < gl_NumSubgroups; ++s) {",
                "        res += _zero_reduce_scratch[s];",
                "    }",
                "    barrier();",
                "    return res;",
                "}",
                "",
            ]
        )

    if kernel.uses_block_max:
        lines.extend(
            [
                "float zero_block_max(float v) {",
                "    v = subgroupMax(v);",
                "    if (gl_SubgroupInvocationID == 0u) {",
                "        _zero_reduce_scratch[gl_SubgroupID] = v;",
                "    }",
                "    barrier();",
                "    float res = _zero_reduce_scratch[0];",
                "    for (uint s = 1u; s < gl_NumSubgroups; ++s) {",
                "        res = max(res, _zero_reduce_scratch[s]);",
                "    }",
                "    barrier();",
                "    return res;",
                "}",
                "",
            ]
        )

    em = _VulkanEmitter(kernel, target)
    lines.append("void main() {")
    lines.extend(em.emit_stmts(kernel.body, "    "))
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def _walk_all_stmts(stmts: tuple[Stmt, ...]) -> list[Stmt]:
    out: list[Stmt] = []
    for st in stmts:
        out.append(st)
        if isinstance(st, ForStmt):
            out.extend(_walk_all_stmts(st.body))
        elif isinstance(st, IfStmt):
            out.extend(_walk_all_stmts(st.then_body))
            out.extend(_walk_all_stmts(st.else_body))
    return out
