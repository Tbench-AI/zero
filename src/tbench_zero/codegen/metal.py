"""Standalone Apple Silicon Metal Shading Language (MSL 3.1) code generator."""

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
    UnaryOp,
    VarRef,
)
from ..targets import TargetSpec


def _msl_type(ty: str) -> str:
    return {
        "dim": "uint64_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "f32": "float",
        "bool": "bool",
        "vec4_f32": "float4",
    }[ty]


def _tensor_msl_elem(dtype: str) -> str:
    return "float" if dtype == "f32" else "uint16_t"


def _dim_msl(d: DimRef) -> str:
    return str(d.const_val) if d.const_val is not None else f"(uint64_t)(_params.{d.name})"


def _linear_offset_msl(tp: TensorParam, idx_strs: list[str]) -> str:
    if tp.rank == 1:
        return f"(uint64_t)({idx_strs[0]})"
    cur = f"(uint64_t)({idx_strs[0]})"
    for ax in range(1, tp.rank):
        cur = f"({cur} * {_dim_msl(tp.shape[ax])} + (uint64_t)({idx_strs[ax]}))"
    return cur


class _MetalEmitter:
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
            return f"{e.value}LL"
        if isinstance(e, FloatLit):
            s = repr(float(e.value))
            if "." not in s and "e" not in s and "E" not in s:
                s += ".0"
            return f"{s}f"
        if isinstance(e, BoolLit):
            return "true" if e.value else "false"
        if isinstance(e, VarRef):
            ref = f"_params.{e.name}" if e.name in self.scalar_names else e.name
            if e.ty == "dim":
                return f"((int64_t)({ref}))"
            return ref
        if isinstance(e, BidExpr):
            return "((int64_t)_gid.x)" if e.axis == 0 else "((int64_t)_gid.y)"
        if isinstance(e, TidExpr):
            return "((int64_t)_tid.x)" if e.axis == 0 else "((int64_t)_tid.y)"
        if isinstance(e, CeilDivExpr):
            return f"((({self.expr(e.num)}) + ({self.expr(e.den)}) - 1LL) / ({self.expr(e.den)}))"
        if isinstance(e, CastF32):
            return f"((float)({self.expr(e.value)}))"
        if isinstance(e, SqrtExpr):
            return f"metal::sqrt({self.expr(e.value)})"
        if isinstance(e, ExpExpr):
            return f"metal::exp({self.expr(e.value)})"
        if isinstance(e, LogExpr):
            return f"metal::log({self.expr(e.value)})"
        if isinstance(e, SinExpr):
            return f"metal::sin({self.expr(e.value)})"
        if isinstance(e, CosExpr):
            return f"metal::cos({self.expr(e.value)})"
        if isinstance(e, AbsExpr):
            return f"metal::fabs({self.expr(e.value)})"
        if isinstance(e, MaxExpr):
            return f"metal::fmax({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, MinExpr):
            return f"metal::fmin({self.expr(e.left)}, {self.expr(e.right)})"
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
            off = _linear_offset_msl(tp, [self.expr(i) for i in e.indices])
            raw = f"{e.tensor}[{off}]"
            if tp.dtype == "bf16":
                return f"zero_bf16_to_f32({raw})"
            if tp.dtype == "fp16":
                return f"zero_fp16_to_f32({raw})"
            return raw
        if isinstance(e, SharedLoad):
            idx = "".join(f"[{self.expr(i)}]" for i in e.indices)
            return f"{e.array}{idx}"
        if isinstance(e, Load4Expr):
            tp = self.tensors[e.tensor]
            off = _linear_offset_msl(tp, [self.expr(i) for i in e.indices])
            if tp.dtype == "bf16":
                return f"zero_load4_bf16({e.tensor}, {off})"
            if tp.dtype == "fp16":
                return f"zero_load4_fp16({e.tensor}, {off})"
            return f"float4({e.tensor}[{off}], {e.tensor}[{off} + 1ULL], {e.tensor}[{off} + 2ULL], {e.tensor}[{off} + 3ULL])"
        if isinstance(e, Dot4Expr):
            return f"metal::dot({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, BlockSumExpr):
            return f"zero_block_sum<{self.k.block_threads}, 32>({self.expr(e.value)}, _zero_reduce_scratch, _lt)"
        if isinstance(e, BlockMaxExpr):
            return f"zero_block_max<{self.k.block_threads}, 32>({self.expr(e.value)}, _zero_reduce_scratch, _lt)"
        raise ValueError(f"Unsupported Metal expression: {e}")

    def emit_stmts(self, stmts: tuple[Stmt, ...], indent: str) -> list[str]:
        out: list[str] = []
        for st in stmts:
            if isinstance(st, AssignStmt):
                if st.is_decl:
                    local_ty = "int64_t" if st.value.ty == "dim" else _msl_type(st.value.ty)
                    out.append(f"{indent}{local_ty} {st.target} = {self.expr(st.value)};")
                else:
                    out.append(f"{indent}{st.target} = {self.expr(st.value)};")
            elif isinstance(st, SharedStoreStmt):
                idx = "".join(f"[{self.expr(i)}]" for i in st.indices)
                out.append(f"{indent}{st.array}{idx} = {self.expr(st.value)};")
            elif isinstance(st, GlobalStoreStmt):
                tp = self.tensors[st.tensor]
                off = _linear_offset_msl(tp, [self.expr(i) for i in st.indices])
                rhs = self.expr(st.value)
                if tp.dtype == "bf16":
                    rhs = f"zero_f32_to_bf16({rhs})"
                elif tp.dtype == "fp16":
                    rhs = f"zero_f32_to_fp16({rhs})"
                out.append(f"{indent}{st.tensor}[{off}] = {rhs};")
            elif isinstance(st, Store4Stmt):
                tp = self.tensors[st.tensor]
                off = _linear_offset_msl(tp, [self.expr(i) for i in st.indices])
                rhs = self.expr(st.value)
                if tp.dtype == "bf16":
                    out.append(f"{indent}zero_store4_bf16({st.tensor}, {off}, {rhs});")
                elif tp.dtype == "fp16":
                    out.append(f"{indent}zero_store4_fp16({st.tensor}, {off}, {rhs});")
                else:
                    tid = self._next_tmp()
                    out.append(f"{indent}const float4 _v4_{tid} = {rhs};")
                    out.append(f"{indent}{st.tensor}[{off}] = _v4_{tid}.x;")
                    out.append(f"{indent}{st.tensor}[{off} + 1ULL] = _v4_{tid}.y;")
                    out.append(f"{indent}{st.tensor}[{off} + 2ULL] = _v4_{tid}.z;")
                    out.append(f"{indent}{st.tensor}[{off} + 3ULL] = _v4_{tid}.w;")
            elif isinstance(st, SyncThreadsStmt):
                out.append(f"{indent}threadgroup_barrier(mem_flags::mem_threadgroup);")
            elif isinstance(st, ForStmt):
                tid = self._next_tmp()
                stop_var = f"_z_stop_{tid}"
                out.append(f"{indent}const int64_t {stop_var} = {self.expr(st.stop)};")
                out.append(
                    f"{indent}for (int64_t {st.var} = {self.expr(st.start)}; {st.var} < {stop_var}; {st.var} += {st.step}LL) {{"
                )
                out.extend(self.emit_stmts(st.body, indent + "    "))
                out.append(f"{indent}}}")
            elif isinstance(st, IfStmt):
                out.append(f"{indent}if (static_cast<bool>({self.expr(st.cond)})) {{")
                out.extend(self.emit_stmts(st.then_body, indent + "    "))
                if st.else_body:
                    out.append(f"{indent}}} else {{")
                    out.extend(self.emit_stmts(st.else_body, indent + "    "))
                out.append(f"{indent}}}")
        return out


def emit_metal_source(
    kernel: KernelIR,
    target: TargetSpec,
    *,
    verify_report: dict[str, Any] | None = None,
) -> str:
    sha = (verify_report or {}).get("source_sha256", "")
    vstatus = (verify_report or {}).get("status", "UNCHECKED")
    scalars = [p for p in kernel.params if isinstance(p, ScalarParam)]
    tensors = [p for p in kernel.params if isinstance(p, TensorParam)]

    lines: list[str] = [
        f"// Generated by Tbench Zero v{__version__} (Apache-2.0)",
        f"// Kernel: {kernel.name} | Target: {target.id} (Apple Silicon Metal Shading Language)",
        f"// Verification: {vstatus} | Source SHA-256: {sha}",
        "",
        "#include <metal_stdlib>",
        "using namespace metal;",
        "",
    ]

    if scalars:
        lines.append(f"struct ZeroParams_{kernel.name} {{")
        for s in scalars:
            lines.append(f"    {_msl_type(s.dtype)} {s.name};")
        lines.append("};")
        lines.append("")

    if kernel.uses_dtype("bf16") or kernel.uses_dtype("fp16"):
        lines.extend(
            [
                "inline float zero_bf16_to_f32(uint16_t h) {",
                "    return as_type<float>(static_cast<uint32_t>(h) << 16);",
                "}",
                "inline uint16_t zero_f32_to_bf16(float f) {",
                "    uint32_t u = as_type<uint32_t>(f);",
                "    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);",
                "    uint32_t bias = 0x7fffu + ((u >> 16) & 1u);",
                "    return static_cast<uint16_t>((u + bias) >> 16);",
                "}",
                "inline float zero_fp16_to_f32(uint16_t h) {",
                "    return static_cast<float>(as_type<half>(h));",
                "}",
                "inline uint16_t zero_f32_to_fp16(float f) {",
                "    return as_type<uint16_t>(static_cast<half>(f));",
                "}",
                "inline float4 zero_load4_bf16(device const uint16_t* p, uint64_t off) {",
                "    return float4(zero_bf16_to_f32(p[off]), zero_bf16_to_f32(p[off + 1ULL]), zero_bf16_to_f32(p[off + 2ULL]), zero_bf16_to_f32(p[off + 3ULL]));",
                "}",
                "inline void zero_store4_bf16(device uint16_t* p, uint64_t off, float4 v) {",
                "    p[off] = zero_f32_to_bf16(v.x);",
                "    p[off + 1ULL] = zero_f32_to_bf16(v.y);",
                "    p[off + 2ULL] = zero_f32_to_bf16(v.z);",
                "    p[off + 3ULL] = zero_f32_to_bf16(v.w);",
                "}",
                "inline float4 zero_load4_fp16(device const uint16_t* p, uint64_t off) {",
                "    return float4(zero_fp16_to_f32(p[off]), zero_fp16_to_f32(p[off + 1ULL]), zero_fp16_to_f32(p[off + 2ULL]), zero_fp16_to_f32(p[off + 3ULL]));",
                "}",
                "inline void zero_store4_fp16(device uint16_t* p, uint64_t off, float4 v) {",
                "    p[off] = zero_f32_to_fp16(v.x);",
                "    p[off + 1ULL] = zero_f32_to_fp16(v.y);",
                "    p[off + 2ULL] = zero_f32_to_fp16(v.z);",
                "    p[off + 3ULL] = zero_f32_to_fp16(v.w);",
                "}",
                "",
            ]
        )

    if kernel.uses_block_sum:
        lines.extend(
            [
                "template<int BLOCK, int W>",
                "inline float zero_block_sum(float v, threadgroup float* scratch, uint t) {",
                "    const uint lane = t % W;",
                "    const uint subgroup = t / W;",
                "    v = simd_sum(v);",
                "    if (lane == 0u) {",
                "        scratch[subgroup] = v;",
                "    }",
                "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                "    if (subgroup == 0u) {",
                "        float x = (lane < static_cast<uint>(BLOCK / W)) ? scratch[lane] : 0.0f;",
                "        x = simd_sum(x);",
                "        if (lane == 0u) {",
                "            scratch[0] = x;",
                "        }",
                "    }",
                "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                "    const float result = scratch[0];",
                "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                "    return result;",
                "}",
                "",
            ]
        )

    if kernel.uses_block_max:
        lines.extend(
            [
                "template<int BLOCK, int W>",
                "inline float zero_block_max(float v, threadgroup float* scratch, uint t) {",
                "    const uint lane = t % W;",
                "    const uint subgroup = t / W;",
                "    v = simd_max(v);",
                "    if (lane == 0u) {",
                "        scratch[subgroup] = v;",
                "    }",
                "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                "    if (subgroup == 0u) {",
                "        float x = (lane < static_cast<uint>(BLOCK / W)) ? scratch[lane] : -3.402823466e+38f;",
                "        x = simd_max(x);",
                "        if (lane == 0u) {",
                "            scratch[0] = x;",
                "        }",
                "    }",
                "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                "    const float result = scratch[0];",
                "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                "    return result;",
                "}",
                "",
            ]
        )

    args: list[str] = []
    buf_idx = 0
    if scalars:
        args.append(f"constant ZeroParams_{kernel.name}& _params [[buffer({buf_idx})]]")
        buf_idx += 1
    for tp in tensors:
        qual = "const " if tp.access == "In" else ""
        args.append(f"device {qual}{_tensor_msl_elem(tp.dtype)}* {tp.name} [[buffer({buf_idx})]]")
        buf_idx += 1
    args.append("uint3 _gid [[threadgroup_position_in_grid]]")
    args.append("uint3 _tid [[thread_position_in_threadgroup]]")
    args.append("uint _lt [[thread_index_in_threadgroup]]")

    em = _MetalEmitter(kernel, target)
    lines.append(f"kernel void zero_{kernel.name}(")
    for i, a in enumerate(args):
        comma = "," if i + 1 < len(args) else ""
        lines.append(f"    {a}{comma}")
    lines.append(") {")
    lines.append("    (void)_gid; (void)_tid; (void)_lt;")
    for sh in kernel.shared_allocs:
        dims = "".join(f"[{d}]" for d in sh.shape)
        lines.append(f"    threadgroup float {sh.name}{dims};")
    if kernel.uses_block_reduce:
        lines.append(f"    threadgroup float _zero_reduce_scratch[{kernel.block_threads // 32}];")
    lines.extend(em.emit_stmts(kernel.body, "    "))
    lines.append("}")
    lines.append("")
    return "\n".join(lines)
