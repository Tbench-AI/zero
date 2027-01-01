# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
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
            if e.ty == "vec4_f32":
                return f"zero_v4_exp({self.expr(e.value)})"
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
            if e.ty == "vec4_f32":
                if e.right.ty == "vec4_f32":
                    return f"zero_v4_max({self.expr(e.left)}, {self.expr(e.right)})"
                return f"zero_v4_maxs({self.expr(e.left)}, {self.expr(e.right)})"
            return f"fmaxf({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, MinExpr):
            if e.ty == "vec4_f32":
                if e.right.ty == "vec4_f32":
                    return f"zero_v4_min({self.expr(e.left)}, {self.expr(e.right)})"
                return f"zero_v4_mins({self.expr(e.left)}, {self.expr(e.right)})"
            return f"fminf({self.expr(e.left)}, {self.expr(e.right)})"
        if isinstance(e, UnaryOp):
            if e.op == "-" and e.ty == "vec4_f32":
                return f"zero_v4_neg({self.expr(e.operand)})"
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
                    if e.op == "+":
                        return f"zero_v4_adds({rs}, {ls})"
                    if e.op == "*":
                        return f"zero_v4_muls({rs}, {ls})"
                    if e.op == "-":
                        return f"zero_v4_ssub({ls}, {rs})"
                    if e.op == "/":
                        return f"zero_v4_sdiv({ls}, {rs})"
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
        if isinstance(e, Vec4MaxExpr):
            return f"zero_v4_max_elem({self.expr(e.value)})"
        if isinstance(e, Vec4SumExpr):
            return f"zero_v4_sum_elem({self.expr(e.value)})"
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
            elif isinstance(st, TileMmaStmt):
                ta = self.tensors[st.a_tensor]
                tc = self.tensors[st.c_tensor]
                n_dim_c = _dim_c(tc.shape[1])
                if st.tile_m == 64:
                    fn_mma = "zero_mma_tile64x128_bf16" if ta.dtype == "bf16" else "zero_mma_tile64x128_fp16"
                    extra = ", _zero_dyn_smem" if self.t.backend == "cuda" else ""
                    out.append(
                        f"{indent}{fn_mma}({st.c_tensor}, {st.a_tensor}, {st.b_tensor}, "
                        f"{self.expr(st.row0)}, {self.expr(st.col0)}, {self.expr(st.k_dim)}, {n_dim_c}{extra});"
                    )
                else:
                    fn_mma = "zero_mma_tile16_bf16" if ta.dtype == "bf16" else "zero_mma_tile16_fp16"
                    out.append(
                        f"{indent}{fn_mma}({st.c_tensor}, {st.a_tensor}, {st.b_tensor}, "
                        f"{self.expr(st.row0)}, {self.expr(st.col0)}, {self.expr(st.k_dim)}, {n_dim_c});"
                    )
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
    "    const uint64_t packed = *reinterpret_cast<const uint64_t*>(p);",
    "    return {",
    "        zero_bf16_to_f32(static_cast<uint16_t>(packed & 0xffffULL)),",
    "        zero_bf16_to_f32(static_cast<uint16_t>((packed >> 16) & 0xffffULL)),",
    "        zero_bf16_to_f32(static_cast<uint16_t>((packed >> 32) & 0xffffULL)),",
    "        zero_bf16_to_f32(static_cast<uint16_t>((packed >> 48) & 0xffffULL))",
    "    };",
    "}",
    "__device__ __forceinline__ void zero_store4_bf16(uint16_t* p, zero_f32x4 v) {",
    "    const uint64_t packed =",
    "        static_cast<uint64_t>(zero_f32_to_bf16(v.x)) |",
    "        (static_cast<uint64_t>(zero_f32_to_bf16(v.y)) << 16) |",
    "        (static_cast<uint64_t>(zero_f32_to_bf16(v.z)) << 32) |",
    "        (static_cast<uint64_t>(zero_f32_to_bf16(v.w)) << 48);",
    "    *reinterpret_cast<uint64_t*>(p) = packed;",
    "}",
    "__device__ __forceinline__ zero_f32x4 zero_load4_fp16(const uint16_t* p) {",
    "    const uint64_t packed = *reinterpret_cast<const uint64_t*>(p);",
    "    return {",
    "        zero_fp16_to_f32(static_cast<uint16_t>(packed & 0xffffULL)),",
    "        zero_fp16_to_f32(static_cast<uint16_t>((packed >> 16) & 0xffffULL)),",
    "        zero_fp16_to_f32(static_cast<uint16_t>((packed >> 32) & 0xffffULL)),",
    "        zero_fp16_to_f32(static_cast<uint16_t>((packed >> 48) & 0xffffULL))",
    "    };",
    "}",
    "__device__ __forceinline__ void zero_store4_fp16(uint16_t* p, zero_f32x4 v) {",
    "    const uint64_t packed =",
    "        static_cast<uint64_t>(zero_f32_to_fp16(v.x)) |",
    "        (static_cast<uint64_t>(zero_f32_to_fp16(v.y)) << 16) |",
    "        (static_cast<uint64_t>(zero_f32_to_fp16(v.z)) << 32) |",
    "        (static_cast<uint64_t>(zero_f32_to_fp16(v.w)) << 48);",
    "    *reinterpret_cast<uint64_t*>(p) = packed;",
    "}",
    "",
]


def _build_cuda_mma64x128_helpers() -> list[str]:
    reg_list = ", ".join(f"%{i}" for i in range(64))
    out_ops = ", ".join(f'"+f"(d[{i}])' for i in range(64))
    return [
        "__device__ __forceinline__ uint64_t zero_wgmma_desc_128b(uint32_t smem_addr, uint32_t lbo_div16, uint32_t sbo_div16) {",
        "    return (static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu))",
        "         | (static_cast<uint64_t>(lbo_div16 & 0x3FFFu) << 16)",
        "         | (static_cast<uint64_t>(sbo_div16 & 0x3FFFu) << 32)",
        "         | (1ULL << 62);",
        "}",
        "__device__ __forceinline__ void zero_cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {",
        '#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)',
        '    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(gmem_ptr));',
        "#else",
        "    (void)smem_addr; (void)gmem_ptr;",
        "#endif",
        "}",
        "__device__ __forceinline__ void zero_cp_async_stage_64x128(",
        "    uint32_t stage_smem_addr, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
        "    int64_t row0, int64_t col0, int64_t k_base, int64_t K, uint64_t N, int lt",
        ") {",
        "    const int c = lt & 7;",
        "    const int r0 = lt >> 3;",
        "    const uint32_t sA_base = stage_smem_addr;",
        "    const uint32_t sB_base = stage_smem_addr + 8192u;",
        "    #pragma unroll",
        "    for (int u = 0; u < 4; ++u) {",
        "        const int r = r0 + u * 16;",
        "        const int phys_c = c ^ (r & 7);",
        "        const uint32_t dst = sA_base + static_cast<uint32_t>(((r << 3) | phys_c) << 4);",
        "        const uint16_t* src = A + static_cast<uint64_t>(row0 + r) * static_cast<uint64_t>(K) + static_cast<uint64_t>(k_base + (c << 3));",
        "        zero_cp_async_cg_16(dst, src);",
        "    }",
        "    #pragma unroll",
        "    for (int p = 0; p < 2; ++p) {",
        "        #pragma unroll",
        "        for (int u = 0; u < 4; ++u) {",
        "            const int r = r0 + u * 16;",
        "            const int phys_c = c ^ (r & 7);",
        "            const uint32_t dst = sB_base + static_cast<uint32_t>(p * 8192) + static_cast<uint32_t>(((r << 3) | phys_c) << 4);",
        "            const uint16_t* src = B + static_cast<uint64_t>(k_base + r) * N + static_cast<uint64_t>(col0 + p * 64 + (c << 3));",
        "            zero_cp_async_cg_16(dst, src);",
        "        }",
        "    }",
        '#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)',
        '    asm volatile("cp.async.commit_group;\\n" ::);',
        "#endif",
        "}",
        "template<bool IS_BF16>",
        "__device__ __forceinline__ void zero_mma_tile64x128_cuda(",
        "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
        "    int64_t row0, int64_t col0, int64_t K, uint64_t N, uint8_t* dyn_smem",
        ") {",
        "    const int lt = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);",
        "    const uintptr_t aligned_ptr = (reinterpret_cast<uintptr_t>(dyn_smem) + 127u) & ~static_cast<uintptr_t>(127u);",
        "    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(reinterpret_cast<void*>(aligned_ptr)));",
        "    constexpr uint32_t STAGE_BYTES = 24576u;",
        "    const int64_t num_k_tiles = K / 64;",
        "    if (lt < 128) {",
        "        zero_cp_async_stage_64x128(smem_base, A, B, row0, col0, 0, K, N, lt);",
        "        if (num_k_tiles > 1) {",
        "            zero_cp_async_stage_64x128(smem_base + STAGE_BYTES, A, B, row0, col0, 64, K, N, lt);",
        "        }",
        "    }",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)",
        "    float d[64];",
        "    #pragma unroll",
        "    for (int i = 0; i < 64; ++i) d[i] = 0.0f;",
        "    for (int64_t kt = 0; kt < num_k_tiles; ++kt) {",
        "        const uint32_t cur_stage = static_cast<uint32_t>(kt % 3);",
        "        if (lt < 128) {",
        "            if (kt + 1 < num_k_tiles) {",
        '                asm volatile("cp.async.wait_group 1;\\n" ::);',
        "            } else {",
        '                asm volatile("cp.async.wait_group 0;\\n" ::);',
        "            }",
        "        }",
        "        __syncthreads();",
        "        if (lt < 128) {",
        "            const uint32_t sA_addr = smem_base + cur_stage * STAGE_BYTES;",
        "            const uint32_t sB_addr = sA_addr + 8192u;",
        '            asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");',
        "            #pragma unroll",
        "            for (int ks = 0; ks < 64; ks += 16) {",
        "                const uint64_t desc_a = zero_wgmma_desc_128b(sA_addr + static_cast<uint32_t>(ks * 2), 1u, 64u);",
        "                const uint64_t desc_b = zero_wgmma_desc_128b(sB_addr + static_cast<uint32_t>(ks * 128), 512u, 64u);",
        "                if constexpr (IS_BF16) {",
        "                    asm volatile(",
        f'                        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{reg_list}}}, %64, %65, 1, 1, 1, 0, 1;\\n"',
        f'                        : {out_ops}',
        '                        : "l"(desc_a), "l"(desc_b)',
        "                    );",
        "                } else {",
        "                    asm volatile(",
        f'                        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {{{reg_list}}}, %64, %65, 1, 1, 1, 0, 1;\\n"',
        f'                        : {out_ops}',
        '                        : "l"(desc_a), "l"(desc_b)',
        "                    );",
        "                }",
        "            }",
        '            asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");',
        '            asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");',
        "            if (kt + 2 < num_k_tiles) {",
        "                const uint32_t pf_stage = static_cast<uint32_t>((kt + 2) % 3);",
        "                zero_cp_async_stage_64x128(smem_base + pf_stage * STAGE_BYTES, A, B, row0, col0, (kt + 2) * 64, K, N, lt);",
        "            }",
        "        }",
        "    }",
        "    if (lt < 128) {",
        '        asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");',
        "    }",
        "    __syncthreads();",
        "    if (lt < 128) {",
        "        const int warp_id = lt >> 5;",
        "        const int lane = lt & 31;",
        "        const int g = lane >> 2;",
        "        const int l = lane & 3;",
        "        const int64_t r0 = row0 + warp_id * 16 + g;",
        "        const int64_t r1 = r0 + 8;",
        "        #pragma unroll",
        "        for (int j = 0; j < 16; ++j) {",
        "            const int64_t c0 = col0 + j * 8 + l * 2;",
        "            *reinterpret_cast<float2*>(C + static_cast<uint64_t>(r0) * N + static_cast<uint64_t>(c0)) = make_float2(d[4 * j + 0], d[4 * j + 1]);",
        "            *reinterpret_cast<float2*>(C + static_cast<uint64_t>(r1) * N + static_cast<uint64_t>(c0)) = make_float2(d[4 * j + 2], d[4 * j + 3]);",
        "        }",
        "    }",
        "#else",
        "    float acc[2][8][4];",
        "    #pragma unroll",
        "    for (int mi = 0; mi < 2; ++mi)",
        "        #pragma unroll",
        "        for (int nj = 0; nj < 8; ++nj)",
        "            #pragma unroll",
        "            for (int e = 0; e < 4; ++e) acc[mi][nj][e] = 0.0f;",
        "    const int warp_id = lt >> 5;",
        "    const int lane = lt & 31;",
        "    const int wm = warp_id >> 1;",
        "    const int wn = warp_id & 1;",
        "    for (int64_t kt = 0; kt < num_k_tiles; ++kt) {",
        "        const uint32_t cur_stage = static_cast<uint32_t>(kt % 3);",
        "        if (lt < 128) {",
        "            if (kt + 2 < num_k_tiles) {",
        "                const uint32_t pf_stage = static_cast<uint32_t>((kt + 2) % 3);",
        "                zero_cp_async_stage_64x128(smem_base + pf_stage * STAGE_BYTES, A, B, row0, col0, (kt + 2) * 64, K, N, lt);",
        '#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)',
        '                asm volatile("cp.async.wait_group 2;\\n" ::);',
        "#endif",
        "            } else if (kt + 1 < num_k_tiles) {",
        '#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)',
        '                asm volatile("cp.async.wait_group 1;\\n" ::);',
        "#endif",
        "            } else {",
        '#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)',
        '                asm volatile("cp.async.wait_group 0;\\n" ::);',
        "#endif",
        "            }",
        "        }",
        "        __syncthreads();",
        "        if (lt < 128) {",
        "            const uint32_t sA_addr = smem_base + cur_stage * STAGE_BYTES;",
        "            const uint32_t sB_addr = sA_addr + 8192u + static_cast<uint32_t>(wn * 8192);",
        "            #pragma unroll",
        "            for (int ks = 0; ks < 64; ks += 16) {",
        "                uint32_t a_reg[2][4];",
        "                #pragma unroll",
        "                for (int mi = 0; mi < 2; ++mi) {",
        "                    const int ra = wm * 32 + mi * 16 + (lane & 15);",
        "                    const int ca = (ks >> 3) + (lane >> 4);",
        "                    const int phys_ca = ca ^ (ra & 7);",
        "                    const uint32_t addr_a = sA_addr + static_cast<uint32_t>(((ra << 3) | phys_ca) << 4);",
        '#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)',
        '                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\\n"',
        '                        : "=r"(a_reg[mi][0]), "=r"(a_reg[mi][1]), "=r"(a_reg[mi][2]), "=r"(a_reg[mi][3])',
        '                        : "r"(addr_a));',
        "#else",
        "                    a_reg[mi][0] = a_reg[mi][1] = a_reg[mi][2] = a_reg[mi][3] = 0u; (void)addr_a;",
        "#endif",
        "                }",
        "                #pragma unroll",
        "                for (int np = 0; np < 4; ++np) {",
        "                    uint32_t b0_0, b1_0, b0_1, b1_1;",
        "                    const int rb = ks + (lane & 15);",
        "                    const int cb = np * 2 + (lane >> 4);",
        "                    const int phys_cb = cb ^ (rb & 7);",
        "                    const uint32_t addr_b = sB_addr + static_cast<uint32_t>(((rb << 3) | phys_cb) << 4);",
        '#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)',
        '                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\\n"',
        '                        : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1)',
        '                        : "r"(addr_b));',
        "#else",
        "                    b0_0 = b1_0 = b0_1 = b1_1 = 0u; (void)addr_b;",
        "#endif",
        "                    #pragma unroll",
        "                    for (int mi = 0; mi < 2; ++mi) {",
        "                        const int nj0 = np * 2;",
        "                        const int nj1 = nj0 + 1;",
        '#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)',
        "                        if constexpr (IS_BF16) {",
        '                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"',
        '                                : "+f"(acc[mi][nj0][0]), "+f"(acc[mi][nj0][1]), "+f"(acc[mi][nj0][2]), "+f"(acc[mi][nj0][3])',
        '                                : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]), "r"(b0_0), "r"(b1_0));',
        '                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"',
        '                                : "+f"(acc[mi][nj1][0]), "+f"(acc[mi][nj1][1]), "+f"(acc[mi][nj1][2]), "+f"(acc[mi][nj1][3])',
        '                                : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]), "r"(b0_1), "r"(b1_1));',
        "                        } else {",
        '                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"',
        '                                : "+f"(acc[mi][nj0][0]), "+f"(acc[mi][nj0][1]), "+f"(acc[mi][nj0][2]), "+f"(acc[mi][nj0][3])',
        '                                : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]), "r"(b0_0), "r"(b1_0));',
        '                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"',
        '                                : "+f"(acc[mi][nj1][0]), "+f"(acc[mi][nj1][1]), "+f"(acc[mi][nj1][2]), "+f"(acc[mi][nj1][3])',
        '                                : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]), "r"(b0_1), "r"(b1_1));',
        "                        }",
        "#endif",
        "                    }",
        "                }",
        "            }",
        "        }",
        "        __syncthreads();",
        "    }",
        "    if (lt < 128) {",
        "        const int g = lane >> 2;",
        "        const int l = lane & 3;",
        "        #pragma unroll",
        "        for (int mi = 0; mi < 2; ++mi) {",
        "            const int64_t r0 = row0 + wm * 32 + mi * 16 + g;",
        "            const int64_t r1 = r0 + 8;",
        "            #pragma unroll",
        "            for (int nj = 0; nj < 8; ++nj) {",
        "                const int64_t c0 = col0 + wn * 64 + nj * 8 + l * 2;",
        "                *reinterpret_cast<float2*>(C + static_cast<uint64_t>(r0) * N + static_cast<uint64_t>(c0)) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);",
        "                *reinterpret_cast<float2*>(C + static_cast<uint64_t>(r1) * N + static_cast<uint64_t>(c0)) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);",
        "            }",
        "        }",
        "    }",
        "#endif",
        "    __syncthreads();",
        "}",
        "__device__ __forceinline__ void zero_mma_tile64x128_bf16(",
        "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
        "    int64_t row0, int64_t col0, int64_t K, uint64_t N, uint8_t* dyn_smem",
        ") { zero_mma_tile64x128_cuda<true>(C, A, B, row0, col0, K, N, dyn_smem); }",
        "__device__ __forceinline__ void zero_mma_tile64x128_fp16(",
        "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
        "    int64_t row0, int64_t col0, int64_t K, uint64_t N, uint8_t* dyn_smem",
        ") { zero_mma_tile64x128_cuda<false>(C, A, B, row0, col0, K, N, dyn_smem); }",
        "",
    ]


_CUDA_MMA64X128_HELPERS: list[str] = _build_cuda_mma64x128_helpers()

_HIP_MMA64X128_HELPERS: list[str] = [
    "template<bool IS_BF16>",
    "__device__ __forceinline__ void zero_mma_tile64x128_hip(",
    "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
    "    int64_t row0, int64_t col0, int64_t K, uint64_t N",
    ") {",
    "    __shared__ uint16_t sA[2][64][32];",
    "    __shared__ uint16_t sB[2][32][128];",
    "    const int lt = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);",
    "    const int wave_id = lt >> 6;",
    "    const int lane = lt & 63;",
    "    const int i16 = lane & 15;",
    "    const int g4 = (lane >> 4) * 4;",
    "    zero_mfma_v4f acc[2][8];",
    "    #pragma unroll",
    "    for (int mi = 0; mi < 2; ++mi)",
    "        #pragma unroll",
    "        for (int nj = 0; nj < 8; ++nj)",
    "            acc[mi][nj] = {0.0f, 0.0f, 0.0f, 0.0f};",
    "    auto load_stage = [&](int st, int64_t kb) {",
    "        if (lt < 128) {",
    "            const int ac = (lt & 3) * 8;",
    "            const int ar0 = lt >> 2;",
    "            #pragma unroll",
    "            for (int u = 0; u < 2; ++u) {",
    "                const int r = ar0 + u * 32;",
    "                *reinterpret_cast<uint4*>(&sA[st][r][ac]) = *reinterpret_cast<const uint4*>(A + static_cast<uint64_t>(row0 + r) * static_cast<uint64_t>(K) + static_cast<uint64_t>(kb + ac));",
    "            }",
    "            const int bc = (lt & 15) * 8;",
    "            const int br0 = lt >> 4;",
    "            #pragma unroll",
    "            for (int u = 0; u < 4; ++u) {",
    "                const int r = br0 + u * 8;",
    "                *reinterpret_cast<uint4*>(&sB[st][r][bc]) = *reinterpret_cast<const uint4*>(B + static_cast<uint64_t>(kb + r) * N + static_cast<uint64_t>(col0 + bc));",
    "            }",
    "        }",
    "    };",
    "    const int64_t num_tiles = K / 32;",
    "    load_stage(0, 0);",
    "    __syncthreads();",
    "    for (int64_t kt = 0; kt < num_tiles; ++kt) {",
    "        const int cur = static_cast<int>(kt & 1);",
    "        const int nxt = cur ^ 1;",
    "        if (kt + 1 < num_tiles) load_stage(nxt, (kt + 1) * 32);",
    "        if (lt < 128) {",
    "            #pragma unroll",
    "            for (int ks = 0; ks < 32; ks += 16) {",
    "                if constexpr (IS_BF16) {",
    "                    zero_mfma_v4s av[2];",
    "                    #pragma unroll",
    "                    for (int mi = 0; mi < 2; ++mi) {",
    "                        const int r = wave_id * 32 + mi * 16 + i16;",
    "                        #pragma unroll",
    "                        for (int e = 0; e < 4; ++e) av[mi][e] = static_cast<short>(sA[cur][r][ks + g4 + e]);",
    "                    }",
    "                    #pragma unroll",
    "                    for (int nj = 0; nj < 8; ++nj) {",
    "                        zero_mfma_v4s bv;",
    "                        const int c = nj * 16 + i16;",
    "                        #pragma unroll",
    "                        for (int e = 0; e < 4; ++e) bv[e] = static_cast<short>(sB[cur][ks + g4 + e][c]);",
    "                        #pragma unroll",
    "                        for (int mi = 0; mi < 2; ++mi)",
    "                            acc[mi][nj] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(bv, av[mi], acc[mi][nj], 0, 0, 0);",
    "                    }",
    "                } else {",
    "                    zero_mfma_v4h av[2];",
    "                    #pragma unroll",
    "                    for (int mi = 0; mi < 2; ++mi) {",
    "                        const int r = wave_id * 32 + mi * 16 + i16;",
    "                        #pragma unroll",
    "                        for (int e = 0; e < 4; ++e) { uint16_t raw = sA[cur][r][ks + g4 + e]; _Float16 h; memcpy(&h, &raw, sizeof(_Float16)); av[mi][e] = h; }",
    "                    }",
    "                    #pragma unroll",
    "                    for (int nj = 0; nj < 8; ++nj) {",
    "                        zero_mfma_v4h bv;",
    "                        const int c = nj * 16 + i16;",
    "                        #pragma unroll",
    "                        for (int e = 0; e < 4; ++e) { uint16_t raw = sB[cur][ks + g4 + e][c]; _Float16 h; memcpy(&h, &raw, sizeof(_Float16)); bv[e] = h; }",
    "                        #pragma unroll",
    "                        for (int mi = 0; mi < 2; ++mi)",
    "                            acc[mi][nj] = __builtin_amdgcn_mfma_f32_16x16x16f16(bv, av[mi], acc[mi][nj], 0, 0, 0);",
    "                    }",
    "                }",
    "            }",
    "        }",
    "        __syncthreads();",
    "    }",
    "    if (lt < 128) {",
    "        #pragma unroll",
    "        for (int mi = 0; mi < 2; ++mi) {",
    "            #pragma unroll",
    "            for (int nj = 0; nj < 8; ++nj) {",
    "                #pragma unroll",
    "                for (int e = 0; e < 4; ++e) {",
    "                    C[static_cast<uint64_t>(row0 + wave_id * 32 + mi * 16 + g4 + e) * N + static_cast<uint64_t>(col0 + nj * 16 + i16)] = acc[mi][nj][e];",
    "                }",
    "            }",
    "        }",
    "    }",
    "    __syncthreads();",
    "}",
    "__device__ __forceinline__ void zero_mma_tile64x128_bf16(",
    "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
    "    int64_t row0, int64_t col0, int64_t K, uint64_t N",
    ") { zero_mma_tile64x128_hip<true>(C, A, B, row0, col0, K, N); }",
    "__device__ __forceinline__ void zero_mma_tile64x128_fp16(",
    "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
    "    int64_t row0, int64_t col0, int64_t K, uint64_t N",
    ") { zero_mma_tile64x128_hip<false>(C, A, B, row0, col0, K, N); }",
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
        f"/* Generated by Tbench Zero v{__version__} (Apache 2.0-NC) */",
        f"/* Kernel: {kernel.name} | Target: {target.id} ({target.architecture}) | Subgroup: {w} */",
        f"/* Verification: {vstatus} | Source SHA-256: {sha} */",
        "",
        header_inc,
        *(["#include <mma.h>", "#include <cuda_bf16.h>", "#include <cuda_fp16.h>"] if (is_cuda and kernel.uses_any_mma) else []),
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
        "    const float4 v = *reinterpret_cast<const float4*>(p);",
        "    return {v.x, v.y, v.z, v.w};",
        "}",
        "",
        "__device__ __forceinline__ void zero_store4(float* p, zero_f32x4 v) {",
        "    *reinterpret_cast<float4*>(p) = make_float4(v.x, v.y, v.z, v.w);",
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
        "__device__ __forceinline__ zero_f32x4 zero_v4_neg(zero_f32x4 a) { return {-a.x, -a.y, -a.z, -a.w}; }",
        "__device__ __forceinline__ zero_f32x4 zero_v4_ssub(float s, zero_f32x4 a) { return {s - a.x, s - a.y, s - a.z, s - a.w}; }",
        "__device__ __forceinline__ zero_f32x4 zero_v4_sdiv(float s, zero_f32x4 a) { return {s / a.x, s / a.y, s / a.z, s / a.w}; }",
        "__device__ __forceinline__ zero_f32x4 zero_v4_exp(zero_f32x4 a) { return {expf(a.x), expf(a.y), expf(a.z), expf(a.w)}; }",
        "__device__ __forceinline__ zero_f32x4 zero_v4_max(zero_f32x4 a, zero_f32x4 b) { return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)}; }",
        "__device__ __forceinline__ zero_f32x4 zero_v4_maxs(zero_f32x4 a, float s) { return {fmaxf(a.x, s), fmaxf(a.y, s), fmaxf(a.z, s), fmaxf(a.w, s)}; }",
        "__device__ __forceinline__ zero_f32x4 zero_v4_min(zero_f32x4 a, zero_f32x4 b) { return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)}; }",
        "__device__ __forceinline__ zero_f32x4 zero_v4_mins(zero_f32x4 a, float s) { return {fminf(a.x, s), fminf(a.y, s), fminf(a.z, s), fminf(a.w, s)}; }",
        "__device__ __forceinline__ float zero_v4_max_elem(zero_f32x4 a) { return fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)); }",
        "__device__ __forceinline__ float zero_v4_sum_elem(zero_f32x4 a) { return ((a.x + a.y) + (a.z + a.w)); }",
        "",
    ]

    if kernel.uses_dtype("bf16") or kernel.uses_dtype("fp16"):
        lines.extend(_BF16_FP16_DEVICE_HELPERS)

    if kernel.uses_tile_mma:
        if is_cuda:
            lines.extend(
                [
                    "__device__ __forceinline__ void zero_mma_tile16_bf16(",
                    "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
                    "    int64_t row0, int64_t col0, int64_t K, uint64_t N",
                    ") {",
                    "    const int lt = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);",
                    "    if (lt < 32) {",
                    "        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a_frag;",
                    "        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b_frag;",
                    "        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;",
                    "        nvcuda::wmma::fill_fragment(c_frag, 0.0f);",
                    "        const __nv_bfloat16* Ap = reinterpret_cast<const __nv_bfloat16*>(A);",
                    "        const __nv_bfloat16* Bp = reinterpret_cast<const __nv_bfloat16*>(B);",
                    "        for (int64_t k = 0; k < K; k += 16) {",
                    "            nvcuda::wmma::load_matrix_sync(a_frag, Ap + static_cast<uint64_t>(row0) * static_cast<uint64_t>(K) + static_cast<uint64_t>(k), static_cast<unsigned>(K));",
                    "            nvcuda::wmma::load_matrix_sync(b_frag, Bp + static_cast<uint64_t>(k) * N + static_cast<uint64_t>(col0), static_cast<unsigned>(N));",
                    "            nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);",
                    "        }",
                    "        nvcuda::wmma::store_matrix_sync(C + static_cast<uint64_t>(row0) * N + static_cast<uint64_t>(col0), c_frag, static_cast<unsigned>(N), nvcuda::wmma::mem_row_major);",
                    "    }",
                    "    __syncthreads();",
                    "}",
                    "__device__ __forceinline__ void zero_mma_tile16_fp16(",
                    "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
                    "    int64_t row0, int64_t col0, int64_t K, uint64_t N",
                    ") {",
                    "    const int lt = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);",
                    "    if (lt < 32) {",
                    "        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag;",
                    "        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b_frag;",
                    "        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;",
                    "        nvcuda::wmma::fill_fragment(c_frag, 0.0f);",
                    "        const __half* Ap = reinterpret_cast<const __half*>(A);",
                    "        const __half* Bp = reinterpret_cast<const __half*>(B);",
                    "        for (int64_t k = 0; k < K; k += 16) {",
                    "            nvcuda::wmma::load_matrix_sync(a_frag, Ap + static_cast<uint64_t>(row0) * static_cast<uint64_t>(K) + static_cast<uint64_t>(k), static_cast<unsigned>(K));",
                    "            nvcuda::wmma::load_matrix_sync(b_frag, Bp + static_cast<uint64_t>(k) * N + static_cast<uint64_t>(col0), static_cast<unsigned>(N));",
                    "            nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);",
                    "        }",
                    "        nvcuda::wmma::store_matrix_sync(C + static_cast<uint64_t>(row0) * N + static_cast<uint64_t>(col0), c_frag, static_cast<unsigned>(N), nvcuda::wmma::mem_row_major);",
                    "    }",
                    "    __syncthreads();",
                    "}",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "typedef short zero_mfma_v4s __attribute__((ext_vector_type(4)));",
                    "typedef _Float16 zero_mfma_v4h __attribute__((ext_vector_type(4)));",
                    "typedef float zero_mfma_v4f __attribute__((ext_vector_type(4)));",
                    "__device__ __forceinline__ void zero_mma_tile16_bf16(",
                    "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
                    "    int64_t row0, int64_t col0, int64_t K, uint64_t N",
                    ") {",
                    "    const int lt = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);",
                    "    if (lt < 64) {",
                    "        const int i16 = lt & 15;",
                    "        const int g4 = (lt >> 4) * 4;",
                    "        zero_mfma_v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};",
                    "        for (int64_t k = 0; k < K; k += 16) {",
                    "            zero_mfma_v4s a_v, b_v;",
                    "            #pragma unroll",
                    "            for (int e = 0; e < 4; ++e) {",
                    "                a_v[e] = static_cast<short>(A[static_cast<uint64_t>(row0 + i16) * static_cast<uint64_t>(K) + static_cast<uint64_t>(k + g4 + e)]);",
                    "                b_v[e] = static_cast<short>(B[static_cast<uint64_t>(k + g4 + e) * N + static_cast<uint64_t>(col0 + i16)]);",
                    "            }",
                    "            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(b_v, a_v, acc, 0, 0, 0);",
                    "        }",
                    "        #pragma unroll",
                    "        for (int e = 0; e < 4; ++e) {",
                    "            C[static_cast<uint64_t>(row0 + g4 + e) * N + static_cast<uint64_t>(col0 + i16)] = acc[e];",
                    "        }",
                    "    }",
                    "    __syncthreads();",
                    "}",
                    "__device__ __forceinline__ void zero_mma_tile16_fp16(",
                    "    float* __restrict__ C, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,",
                    "    int64_t row0, int64_t col0, int64_t K, uint64_t N",
                    ") {",
                    "    const int lt = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);",
                    "    if (lt < 64) {",
                    "        const int i16 = lt & 15;",
                    "        const int g4 = (lt >> 4) * 4;",
                    "        zero_mfma_v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};",
                    "        for (int64_t k = 0; k < K; k += 16) {",
                    "            zero_mfma_v4h a_v, b_v;",
                    "            #pragma unroll",
                    "            for (int e = 0; e < 4; ++e) {",
                    "                uint16_t ar = A[static_cast<uint64_t>(row0 + i16) * static_cast<uint64_t>(K) + static_cast<uint64_t>(k + g4 + e)];",
                    "                uint16_t br = B[static_cast<uint64_t>(k + g4 + e) * N + static_cast<uint64_t>(col0 + i16)];",
                    "                _Float16 af, bf;",
                    "                memcpy(&af, &ar, sizeof(_Float16));",
                    "                memcpy(&bf, &br, sizeof(_Float16));",
                    "                a_v[e] = af;",
                    "                b_v[e] = bf;",
                    "            }",
                    "            acc = __builtin_amdgcn_mfma_f32_16x16x16f16(b_v, a_v, acc, 0, 0, 0);",
                    "        }",
                    "        #pragma unroll",
                    "        for (int e = 0; e < 4; ++e) {",
                    "            C[static_cast<uint64_t>(row0 + g4 + e) * N + static_cast<uint64_t>(col0 + i16)] = acc[e];",
                    "        }",
                    "    }",
                    "    __syncthreads();",
                    "}",
                    "",
                ]
            )

    if kernel.uses_tile_mma64x128:
        if is_cuda:
            lines.extend(_CUDA_MMA64X128_HELPERS)
        else:
            if not kernel.uses_tile_mma:
                lines.extend(
                    [
                        "typedef short zero_mfma_v4s __attribute__((ext_vector_type(4)));",
                        "typedef _Float16 zero_mfma_v4h __attribute__((ext_vector_type(4)));",
                        "typedef float zero_mfma_v4f __attribute__((ext_vector_type(4)));",
                    ]
                )
            lines.extend(_HIP_MMA64X128_HELPERS)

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
    lb = " __launch_bounds__(128, 3)" if (is_cuda and kernel.uses_tile_mma64x128 and kernel.block_threads == 128) else ""
    lines.append(f'extern "C" __global__{lb} void zero_{kernel.name}({_param_sig(kernel, with_restrict=True)}) {{')
    if is_cuda and kernel.uses_tile_mma64x128:
        lines.append("    extern __shared__ uint8_t _zero_dyn_smem[];")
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
        if kernel.uses_tile_mma64x128:
            lines.append("    constexpr size_t _dyn_smem = 73856u;")
            lines.append("    cudaStreamCaptureStatus _cap_status = cudaStreamCaptureStatusNone;")
            lines.append("    if (cudaStreamIsCapturing(stream, &_cap_status) != cudaSuccess) return 5;")
            lines.append("    if (_cap_status == cudaStreamCaptureStatusNone) {")
            lines.append(
                f"        if (cudaFuncSetAttribute(zero_{kernel.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(_dyn_smem)) != cudaSuccess) return 5;"
            )
            lines.append("    }")
            lines.append(f"    zero_{kernel.name}<<<grid, block, _dyn_smem, stream>>>({call_args});")
        else:
            lines.append(f"    zero_{kernel.name}<<<grid, block, 0, stream>>>({call_args});")
        lines.append("    return (cudaGetLastError() == cudaSuccess) ? 0 : 5;")
    else:
        lines.append(f"    hipLaunchKernelGGL(zero_{kernel.name}, grid, block, 0, stream, {call_args});")
        lines.append("    return (hipGetLastError() == hipSuccess) ? 0 : 5;")
    lines.append("}")
    lines.append("")
    lines.append(
        f'extern "C" int {kernel.name}_launch_stream({_param_sig(kernel, with_restrict=False)}, {stream_ty} stream) {{'
    )
    lines.append(f"    return zero_launch_{kernel.name}({call_args}, stream);")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def emit_abi_manifest(kernel: KernelIR, targets: list[TargetSpec]) -> dict[str, Any]:
    return {
        "schema": ZERO_ABI_SCHEMA,
        "compiler_version": __version__,
        "kernel": kernel.name,
        "entrypoint": f"zero_{kernel.name}",
        "stream_entrypoint": f"{kernel.name}_launch_stream",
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
