"""Standalone zero-dependency CUDA C++17 and AMD ROCm HIP C++17 code generator."""

from __future__ import annotations

from typing import Any

from .. import ZERO_ABI_SCHEMA, __version__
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
    UnaryOp,
    VarRef,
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


class _GpuEmitter:
    def __init__(self, kernel: KernelIR, target: TargetSpec) -> None:
        self.k = kernel
        self.t = target
        self.tensors = kernel.tensor_params()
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
            if e.ty == "dim":
                return f"((int64_t)({e.name}))"
            return e.name
        if isinstance(e, BidExpr):
            return "((int64_t)blockIdx.x)" if e.axis == 0 else "((int64_t)blockIdx.y)"
        if isinstance(e, TidExpr):
            return "((int64_t)threadIdx.x)" if e.axis == 0 else "((int64_t)threadIdx.y)"
        if isinstance(e, CeilDivExpr):
            return f"((({self.expr(e.num)}) + ({self.expr(e.den)}) - 1LL) / ({self.expr(e.den)}))"
        if isinstance(e, CastF32):
            return f"((float)({self.expr(e.value)}))"
        if isinstance(e, SqrtExpr):
            return f"sqrtf({self.expr(e.value)})"
        if isinstance(e, ExpExpr):
            return f"expf({self.expr(e.value)})"
        if isinstance(e, LogExpr):
            return f"logf({self.expr(e.value)})"
        if isinstance(e, SinExpr):
            return f"sinf({self.expr(e.value)})"
        if isinstance(e, CosExpr):
            return f"cosf({self.expr(e.value)})"
        if isinstance(e, AbsExpr):
            return f"fabsf({self.expr(e.value)})"
        if isinstance(e, MaxExpr):
            return f"fmaxf({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, MinExpr):
            return f"fminf({self.expr(e.left)}, {self.expr(e.right)})"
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
            if e.ty == "vec4_f32":
                ls = self.expr(e.left)
                rs = self.expr(e.right)
                if e.left.ty == "vec4_f32" and e.right.ty == "vec4_f32":
                    fn = {"+": "zero_v4_add", "-": "zero_v4_sub", "*": "zero_v4_mul", "/": "zero_v4_div"}[e.op]
                    return f"{fn}({ls}, {rs})"
                if e.left.ty == "vec4_f32" and e.right.ty == "f32":
                    fn = {"+": "zero_v4_adds", "-": "zero_v4_subs", "*": "zero_v4_muls", "/": "zero_v4_divs"}[e.op]
                    return f"{fn}({ls}, {rs})"
                if e.left.ty == "f32" and e.right.ty == "vec4_f32":
                    fn = {"+": "zero_v4_adds", "*": "zero_v4_muls"}[e.op]
                    return f"{fn}({rs}, {ls})"
            return f"(({self.expr(e.left)}) {e.op} ({self.expr(e.right)}))"
        if isinstance(e, GlobalLoad):
            tp = self.tensors[e.tensor]
            off = _linear_offset_c(tp, [self.expr(i) for i in e.indices])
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
            off = _linear_offset_c(tp, [self.expr(i) for i in e.indices])
            if tp.dtype == "bf16":
                return f"zero_load4_bf16({e.tensor} + {off})"
            if tp.dtype == "fp16":
                return f"zero_load4_fp16({e.tensor} + {off})"
            return f"zero_load4({e.tensor} + {off})"
        if isinstance(e, Dot4Expr):
            return f"zero_dot4({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, BlockSumExpr):
            return f"zero_block_sum<{self.k.block_threads}, {self.t.subgroup_width}>({self.expr(e.value)}, _zero_reduce_scratch)"
        if isinstance(e, BlockMaxExpr):
            return f"zero_block_max<{self.k.block_threads}, {self.t.subgroup_width}>({self.expr(e.value)}, _zero_reduce_scratch)"
        raise ValueError(f"Unsupported GPU expression: {e}")

    def emit_stmts(self, stmts: tuple[Stmt, ...], indent: str) -> list[str]:
        out: list[str] = []
        for st in stmts:
            if isinstance(st, AssignStmt):
                if st.is_decl:
                    out.append(f"{indent}{_c_type(st.value.ty)} {st.target} = {self.expr(st.value)};")
                else:
                    out.append(f"{indent}{st.target} = {self.expr(st.value)};")
            elif isinstance(st, SharedStoreStmt):
                idx = "".join(f"[{self.expr(i)}]" for i in st.indices)
                out.append(f"{indent}{st.array}{idx} = {self.expr(st.value)};")
            elif isinstance(st, GlobalStoreStmt):
                tp = self.tensors[st.tensor]
                off = _linear_offset_c(tp, [self.expr(i) for i in st.indices])
                rhs = self.expr(st.value)
                if tp.dtype == "bf16":
                    rhs = f"zero_f32_to_bf16({rhs})"
                elif tp.dtype == "fp16":
                    rhs = f"zero_f32_to_fp16({rhs})"
                out.append(f"{indent}{st.tensor}[{off}] = {rhs};")
            elif isinstance(st, Store4Stmt):
                tp = self.tensors[st.tensor]
                off = _linear_offset_c(tp, [self.expr(i) for i in st.indices])
                rhs = self.expr(st.value)
                if tp.dtype == "bf16":
                    out.append(f"{indent}zero_store4_bf16({st.tensor} + {off}, {rhs});")
                elif tp.dtype == "fp16":
                    out.append(f"{indent}zero_store4_fp16({st.tensor} + {off}, {rhs});")
                else:
                    out.append(f"{indent}zero_store4({st.tensor} + {off}, {rhs});")
            elif isinstance(st, SyncThreadsStmt):
                out.append(f"{indent}__syncthreads();")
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


def _param_sig(k: KernelIR, *, with_restrict: bool = True) -> str:
    parts: list[str] = []
    for p in k.params:
        if isinstance(p, TensorParam):
            qual = "const " if p.access == "In" else ""
            restr = " __restrict__" if with_restrict else ""
            parts.append(f"{qual}{_tensor_c_elem(p.dtype)}*{restr} {p.name}")
        elif isinstance(p, ScalarParam):
            parts.append(f"{_c_type(p.dtype)} {p.name}")
    return ", ".join(parts)


_BF16_FP16_DEVICE_HELPERS: list[str] = [
    "__device__ __forceinline__ float zero_bf16_to_f32(uint16_t h) {",
    "    uint32_t u = static_cast<uint32_t>(h) << 16;",
    "    float f;",
    "    memcpy(&f, &u, sizeof(float));",
    "    return f;",
    "}",
    "__device__ __forceinline__ uint16_t zero_f32_to_bf16(float f) {",
    "    uint32_t u;",
    "    memcpy(&u, &f, sizeof(uint32_t));",
    "    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);",
    "    uint32_t bias = 0x7fffu + ((u >> 16) & 1u);",
    "    return static_cast<uint16_t>((u + bias) >> 16);",
    "}",
    "__device__ __forceinline__ float zero_fp16_to_f32(uint16_t h) {",
    "    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;",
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
    "__device__ __forceinline__ uint16_t zero_f32_to_fp16(float f) {",
    "    uint32_t u;",
    "    memcpy(&u, &f, sizeof(uint32_t));",
    "    uint32_t sign = (u >> 16) & 0x8000u;",
    "    uint32_t exp = (u >> 23) & 0xffu;",
    "    uint32_t mant = u & 0x007fffffu;",
    "    if (exp == 255u) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));",
    "    int32_t e = static_cast<int32_t>(exp) - 127 + 15;",
    "    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);",
    "    if (e <= 0) {",
    "        if (e < -10) return static_cast<uint16_t>(sign);",
    "        mant = (mant | 0x00800000u) >> (14 - e);",
    "        return static_cast<uint16_t>(sign | ((mant + 1u) >> 1));",
    "    }",
    "    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | ((mant + 0x1000u) >> 13));",
    "}",
    "__device__ __forceinline__ zero_f32x4 zero_load4_bf16(const uint16_t* p) {",
    "    uint16_t raw[4];",
    "    memcpy(raw, p, sizeof(raw));",
    "    return {zero_bf16_to_f32(raw[0]), zero_bf16_to_f32(raw[1]), zero_bf16_to_f32(raw[2]), zero_bf16_to_f32(raw[3])};",
    "}",
    "__device__ __forceinline__ void zero_store4_bf16(uint16_t* p, zero_f32x4 v) {",
    "    uint16_t raw[4] = {zero_f32_to_bf16(v.x), zero_f32_to_bf16(v.y), zero_f32_to_bf16(v.z), zero_f32_to_bf16(v.w)};",
    "    memcpy(p, raw, sizeof(raw));",
    "}",
    "__device__ __forceinline__ zero_f32x4 zero_load4_fp16(const uint16_t* p) {",
    "    uint16_t raw[4];",
    "    memcpy(raw, p, sizeof(raw));",
    "    return {zero_fp16_to_f32(raw[0]), zero_fp16_to_f32(raw[1]), zero_fp16_to_f32(raw[2]), zero_fp16_to_f32(raw[3])};",
    "}",
    "__device__ __forceinline__ void zero_store4_fp16(uint16_t* p, zero_f32x4 v) {",
    "    uint16_t raw[4] = {zero_f32_to_fp16(v.x), zero_f32_to_fp16(v.y), zero_f32_to_fp16(v.z), zero_f32_to_fp16(v.w)};",
    "    memcpy(p, raw, sizeof(raw));",
    "}",
    "",
]


def emit_gpu_source(
    kernel: KernelIR,
    target: TargetSpec,
    *,
    verify_report: dict[str, Any] | None = None,
) -> str:
    is_cuda = target.backend == "cuda"
    header_inc = "#include <cuda_runtime.h>" if is_cuda else "#include <hip/hip_runtime.h>"
    w = target.subgroup_width
    sha = (verify_report or {}).get("source_sha256", "")
    vstatus = (verify_report or {}).get("status", "UNCHECKED")

    lines: list[str] = [
        f"/* Generated by Tbench Zero v{__version__} (Apache-2.0) */",
        f"/* Kernel: {kernel.name} | Target: {target.id} ({target.architecture}) | Subgroup: {w} */",
        f"/* Verification: {vstatus} | Source SHA-256: {sha} */",
        "",
        header_inc,
        "#include <math.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <string.h>",
        "",
        "struct alignas(16) zero_f32x4 {",
        "    float x;",
        "    float y;",
        "    float z;",
        "    float w;",
        "};",
        "",
        "[[maybe_unused]] static inline bool zero_ptrs_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) {",
        "    if (a_bytes == 0ULL || b_bytes == 0ULL) return false;",
        "    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);",
        "    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);",
        "    if (pa == pb) return true;",
        "    if (pa < pb) return static_cast<uint64_t>(pb - pa) < a_bytes;",
        "    return static_cast<uint64_t>(pa - pb) < b_bytes;",
        "}",
        "",
        "__device__ __forceinline__ zero_f32x4 zero_load4(const float* p) {",
        "    zero_f32x4 v;",
        "    memcpy(&v, p, sizeof(zero_f32x4));",
        "    return v;",
        "}",
        "",
        "__device__ __forceinline__ void zero_store4(float* p, zero_f32x4 v) {",
        "    memcpy(p, &v, sizeof(zero_f32x4));",
        "}",
        "",
        "__device__ __forceinline__ zero_f32x4 zero_v4_add(zero_f32x4 a, zero_f32x4 b) {",
        "    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};",
        "}",
        "__device__ __forceinline__ zero_f32x4 zero_v4_sub(zero_f32x4 a, zero_f32x4 b) {",
        "    return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};",
        "}",
        "__device__ __forceinline__ zero_f32x4 zero_v4_mul(zero_f32x4 a, zero_f32x4 b) {",
        "    return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w};",
        "}",
        "__device__ __forceinline__ zero_f32x4 zero_v4_div(zero_f32x4 a, zero_f32x4 b) {",
        "    return {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w};",
        "}",
        "__device__ __forceinline__ zero_f32x4 zero_v4_adds(zero_f32x4 a, float s) {",
        "    return {a.x + s, a.y + s, a.z + s, a.w + s};",
        "}",
        "__device__ __forceinline__ zero_f32x4 zero_v4_subs(zero_f32x4 a, float s) {",
        "    return {a.x - s, a.y - s, a.z - s, a.w - s};",
        "}",
        "__device__ __forceinline__ zero_f32x4 zero_v4_muls(zero_f32x4 a, float s) {",
        "    return {a.x * s, a.y * s, a.z * s, a.w * s};",
        "}",
        "__device__ __forceinline__ zero_f32x4 zero_v4_divs(zero_f32x4 a, float s) {",
        "    return {a.x / s, a.y / s, a.z / s, a.w / s};",
        "}",
        "__device__ __forceinline__ float zero_dot4(zero_f32x4 a, zero_f32x4 b) {",
        "    return ((a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w));",
        "}",
        "",
    ]

    if kernel.uses_dtype("bf16") or kernel.uses_dtype("fp16"):
        lines.extend(_BF16_FP16_DEVICE_HELPERS)

    if kernel.uses_block_sum:
        if is_cuda:
            lines.extend(
                [
                    "__device__ __forceinline__ float zero_subgroup_sum(float v) {",
                    "    #pragma unroll",
                    "    for (int delta = 16; delta > 0; delta >>= 1) {",
                    "        v += __shfl_down_sync(0xffffffffu, v, delta, 32);",
                    "    }",
                    "    return v;",
                    "}",
                ]
            )
        else:
            lines.extend(
                [
                    "__device__ __forceinline__ float zero_subgroup_sum(float v) {",
                    "    #pragma unroll",
                    "    for (int delta = 32; delta > 0; delta >>= 1) {",
                    "        v += __shfl_down(v, delta, 64);",
                    "    }",
                    "    return v;",
                    "}",
                ]
            )
        lines.extend(
            [
                "",
                "template<int BLOCK, int W>",
                "__device__ __forceinline__ float zero_block_sum(float v, float* scratch) {",
                "    static_assert(BLOCK % W == 0, \"BLOCK must be a multiple of subgroup width W\");",
                "    static_assert(BLOCK / W <= W, \"BLOCK / W must fit in one subgroup\");",
                "    const int t = (int)(threadIdx.y * blockDim.x + threadIdx.x);",
                "    const int lane = t % W;",
                "    const int subgroup = t / W;",
                "    v = zero_subgroup_sum(v);",
                "    if (lane == 0) {",
                "        scratch[subgroup] = v;",
                "    }",
                "    __syncthreads();",
                "    if (subgroup == 0) {",
                "        float x = (lane < (BLOCK / W)) ? scratch[lane] : 0.0f;",
                "        x = zero_subgroup_sum(x);",
                "        if (lane == 0) {",
                "            scratch[0] = x;",
                "        }",
                "    }",
                "    __syncthreads();",
                "    const float result = scratch[0];",
                "    __syncthreads();",
                "    return result;",
                "}",
                "",
            ]
        )

    if kernel.uses_block_max:
        if is_cuda:
            lines.extend(
                [
                    "__device__ __forceinline__ float zero_subgroup_max(float v) {",
                    "    #pragma unroll",
                    "    for (int delta = 16; delta > 0; delta >>= 1) {",
                    "        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, delta, 32));",
                    "    }",
                    "    return v;",
                    "}",
                ]
            )
        else:
            lines.extend(
                [
                    "__device__ __forceinline__ float zero_subgroup_max(float v) {",
                    "    #pragma unroll",
                    "    for (int delta = 32; delta > 0; delta >>= 1) {",
                    "        v = fmaxf(v, __shfl_down(v, delta, 64));",
                    "    }",
                    "    return v;",
                    "}",
                ]
            )
        lines.extend(
            [
                "",
                "template<int BLOCK, int W>",
                "__device__ __forceinline__ float zero_block_max(float v, float* scratch) {",
                "    static_assert(BLOCK % W == 0, \"BLOCK must be a multiple of subgroup width W\");",
                "    static_assert(BLOCK / W <= W, \"BLOCK / W must fit in one subgroup\");",
                "    const int t = (int)(threadIdx.y * blockDim.x + threadIdx.x);",
                "    const int lane = t % W;",
                "    const int subgroup = t / W;",
                "    v = zero_subgroup_max(v);",
                "    if (lane == 0) {",
                "        scratch[subgroup] = v;",
                "    }",
                "    __syncthreads();",
                "    if (subgroup == 0) {",
                "        float x = (lane < (BLOCK / W)) ? scratch[lane] : -3.402823466e+38f;",
                "        x = zero_subgroup_max(x);",
                "        if (lane == 0) {",
                "            scratch[0] = x;",
                "        }",
                "    }",
                "    __syncthreads();",
                "    const float result = scratch[0];",
                "    __syncthreads();",
                "    return result;",
                "}",
                "",
            ]
        )

    em = _GpuEmitter(kernel, target)
    lines.append(f'extern "C" __global__ void zero_{kernel.name}({_param_sig(kernel, with_restrict=True)}) {{')
    for sh in kernel.shared_allocs:
        dims = "".join(f"[{d}]" for d in sh.shape)
        lines.append(f"    __shared__ float {sh.name}{dims};")
    if kernel.uses_block_reduce:
        lines.append(f"    __shared__ float _zero_reduce_scratch[{kernel.block_threads // w}];")
    lines.extend(em.emit_stmts(kernel.body, "    "))
    lines.append("}")
    lines.append("")

    # Host launch contract validator
    lines.append(f'extern "C" int zero_validate_{kernel.name}({_param_sig(kernel, with_restrict=False)}) {{')
    for p in kernel.params:
        if isinstance(p, ScalarParam) and p.dtype == "dim":
            lines.append(f"    if ({p.name} > 2147483647ULL) return 4;")
        if isinstance(p, ScalarParam) and p.dtype == "i64":
            lines.append(f"    if ({p.name} < -2147483648LL || {p.name} > 2147483647LL) return 4;")
        if isinstance(p, TensorParam):
            lines.append(f"    if ({p.name} == nullptr) return 1;")
            if (verify_report or {}).get("obligations", {}).get("alignment") == "PROVED_WITH_LAUNCH_GUARDS":
                mask = p.vec4_align_bytes - 1
                lines.append(f"    if ((((uintptr_t){p.name}) & {mask}u) != 0u) return 2;")
    for req in kernel.requires:
        for atom in _split_and(req):
            if isinstance(atom, BoundedExpr):
                continue
            if isinstance(atom, IsFiniteExpr):
                lines.append(f"    if (!isfinite({em.expr(atom.value)})) return 3;")
            else:
                lines.append(f"    if (!({em.expr(atom)})) return 4;")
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
    gx = em.expr(kernel.grid[0])
    gy = em.expr(kernel.grid[1]) if len(kernel.grid) > 1 else "1LL"
    lines.append(f"    const int64_t _grid_x = {gx};")
    lines.append(f"    const int64_t _grid_y = {gy};")
    lines.append("    if (_grid_x <= 0LL || _grid_y <= 0LL || _grid_x > 2147483647LL || _grid_y > 65535LL) return 4;")
    lines.append("    return 0;")
    lines.append("}")
    lines.append("")

    bx = kernel.block[0]
    by = kernel.block[1] if len(kernel.block) > 1 else 1
    stream_ty = "cudaStream_t" if is_cuda else "hipStream_t"
    call_args = ", ".join(p.name for p in kernel.params)
    lines.append(
        f'extern "C" int zero_launch_{kernel.name}({_param_sig(kernel, with_restrict=False)}, {stream_ty} stream) {{'
    )
    lines.append(f"    int rc = zero_validate_{kernel.name}({call_args});")
    lines.append("    if (rc != 0) return rc;")
    lines.append(f"    dim3 grid((unsigned int)({gx}), (unsigned int)({gy}), 1u);")
    lines.append(f"    dim3 block({bx}u, {by}u, 1u);")
    if is_cuda:
        lines.append(f"    zero_{kernel.name}<<<grid, block, 0, stream>>>({call_args});")
        lines.append("    return (cudaGetLastError() == cudaSuccess) ? 0 : 5;")
    else:
        lines.append(f"    hipLaunchKernelGGL(zero_{kernel.name}, grid, block, 0, stream, {call_args});")
        lines.append("    return (hipGetLastError() == hipSuccess) ? 0 : 5;")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def emit_abi_manifest(kernel: KernelIR, targets: list[TargetSpec]) -> dict[str, Any]:
    return {
        "schema": ZERO_ABI_SCHEMA,
        "compiler_version": __version__,
        "kernel": kernel.name,
        "entrypoint": f"zero_{kernel.name}",
        "cpu_entrypoint": f"zero_{kernel.name}_cpu",
        "block": list(kernel.block),
        "params": [
            (
                {
                    "name": p.name,
                    "kind": "tensor",
                    "access": p.access,
                    "dtype": p.dtype,
                    "elem_bytes": p.elem_bytes,
                    "shape": [d.format() for d in p.shape],
                }
                if isinstance(p, TensorParam)
                else {"name": p.name, "kind": "scalar", "dtype": p.dtype}
            )
            for p in kernel.params
        ],
        "targets": [t.to_dict() for t in targets],
    }
