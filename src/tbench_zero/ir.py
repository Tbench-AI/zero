# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Typed structured IR for Tbench Zero GPU kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .diagnostics import Span

ScalarType = Literal["dim", "i32", "i64", "f32", "bool"]
TensorDtype = Literal["f32", "bf16", "fp16"]
ValueType = Literal["dim", "i32", "i64", "f32", "bool", "vec4_f32"]

_TENSOR_DTYPE_BYTES: dict[str, int] = {
    "f32": 4,
    "bf16": 2,
    "fp16": 2,
}


@dataclass(frozen=True)
class DimRef:
    name: str | None = None
    const_val: int | None = None

    def format(self) -> str:
        if self.name is not None:
            return self.name
        return str(self.const_val)


@dataclass(frozen=True)
class TensorParam:
    name: str
    access: Literal["In", "Out"]
    dtype: TensorDtype
    shape: tuple[DimRef, ...]
    span: Span

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def elem_bytes(self) -> int:
        return _TENSOR_DTYPE_BYTES[self.dtype]

    @property
    def vec4_align_bytes(self) -> int:
        return 4 * self.elem_bytes

    def format_type(self) -> str:
        dims = ", ".join(d.format() for d in self.shape)
        return f"{self.access}[{self.dtype}, {dims}]"


@dataclass(frozen=True)
class ScalarParam:
    name: str
    dtype: ScalarType
    span: Span


Param = ScalarParam | TensorParam


@dataclass(frozen=True)
class SharedAlloc:
    name: str
    dtype: Literal["f32"]
    shape: tuple[int, ...]
    span: Span

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def num_elements(self) -> int:
        total = 1
        for d in self.shape:
            total *= d
        return total

    @property
    def total_bytes(self) -> int:
        return self.num_elements * 4


# --- Expressions ---

@dataclass(frozen=True)
class Expr:
    ty: ValueType
    span: Span


@dataclass(frozen=True)
class IntLit(Expr):
    value: int


@dataclass(frozen=True)
class FloatLit(Expr):
    value: float


@dataclass(frozen=True)
class BoolLit(Expr):
    value: bool


@dataclass(frozen=True)
class VarRef(Expr):
    name: str


@dataclass(frozen=True)
class BidExpr(Expr):
    axis: int  # 0 or 1


@dataclass(frozen=True)
class TidExpr(Expr):
    axis: int  # 0 or 1


@dataclass(frozen=True)
class BinOp(Expr):
    op: str  # +, -, *, /, //, %, ==, !=, <, <=, >, >=, and, or
    left: Expr
    right: Expr


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # -, not
    operand: Expr


@dataclass(frozen=True)
class SelectExpr(Expr):
    cond: Expr
    then_expr: Expr
    else_expr: Expr


@dataclass(frozen=True)
class CeilDivExpr(Expr):
    num: Expr
    den: Expr


@dataclass(frozen=True)
class CastF32(Expr):
    value: Expr


@dataclass(frozen=True)
class SqrtExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class ExpExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class LogExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class SinExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class CosExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class AbsExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class MaxExpr(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class MinExpr(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class IsFiniteExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class BoundedExpr(Expr):
    tensor: str
    limit: float


@dataclass(frozen=True)
class GlobalLoad(Expr):
    tensor: str
    indices: tuple[Expr, ...]


@dataclass(frozen=True)
class SharedLoad(Expr):
    array: str
    indices: tuple[Expr, ...]


@dataclass(frozen=True)
class Load4Expr(Expr):
    tensor: str
    indices: tuple[Expr, ...]


@dataclass(frozen=True)
class Dot4Expr(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Vec4MaxExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class Vec4SumExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class BlockSumExpr(Expr):
    value: Expr


@dataclass(frozen=True)
class BlockMaxExpr(Expr):
    value: Expr


# --- Statements ---

@dataclass(frozen=True)
class Stmt:
    span: Span


@dataclass(frozen=True)
class AssignStmt(Stmt):
    target: str
    value: Expr
    is_decl: bool


@dataclass(frozen=True)
class SharedStoreStmt(Stmt):
    array: str
    indices: tuple[Expr, ...]
    value: Expr


@dataclass(frozen=True)
class GlobalStoreStmt(Stmt):
    tensor: str
    indices: tuple[Expr, ...]
    value: Expr


@dataclass(frozen=True)
class Store4Stmt(Stmt):
    tensor: str
    indices: tuple[Expr, ...]
    value: Expr


@dataclass(frozen=True)
class SyncThreadsStmt(Stmt):
    pass


@dataclass(frozen=True)
class TileMmaStmt(Stmt):
    """Verified hardware Tensor/Matrix Core tile multiply-accumulate:
    C[row0:row0+tile_m, col0:col0+tile_n] = sum_{k=0..k_dim-1} A[row0:row0+tile_m, k] * B[k, col0:col0+tile_n]
    Supports `mma_tile16` (16x16x16) and `mma_tile64x128` (64x128x64 Hopper WGMMA / cp.async+mma / CDNA3 MFMA).
    """
    c_tensor: str
    a_tensor: str
    b_tensor: str
    row0: Expr
    col0: Expr
    k_dim: Expr
    tile_m: int = 16
    tile_n: int = 16
    tile_k: int = 16


@dataclass(frozen=True)
class ForStmt(Stmt):
    var: str
    start: Expr
    stop: Expr
    step: int
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class IfStmt(Stmt):
    cond: Expr
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...]


@dataclass(frozen=True)
class KernelIR:
    name: str
    grid: tuple[Expr, ...]
    block: tuple[int, ...]
    params: tuple[Param, ...]
    requires: tuple[Expr, ...]
    shared_allocs: tuple[SharedAlloc, ...]
    body: tuple[Stmt, ...]
    constants: dict[str, int]
    var_types: dict[str, ValueType]
    span: Span
    uses_block_sum: bool = False
    uses_block_max: bool = False
    uses_tile_mma: bool = False
    uses_tile_mma64x128: bool = False

    @property
    def uses_any_mma(self) -> bool:
        return self.uses_tile_mma or self.uses_tile_mma64x128

    @property
    def uses_block_reduce(self) -> bool:
        return self.uses_block_sum or self.uses_block_max

    @property
    def block_threads(self) -> int:
        total = 1
        for b in self.block:
            total *= b
        return total

    def tensor_params(self) -> dict[str, TensorParam]:
        return {p.name: p for p in self.params if isinstance(p, TensorParam)}

    def scalar_params(self) -> dict[str, ScalarParam]:
        return {p.name: p for p in self.params if isinstance(p, ScalarParam)}

    def shared_map(self) -> dict[str, SharedAlloc]:
        return {s.name: s for s in self.shared_allocs}

    def dim_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params if isinstance(p, ScalarParam) and p.dtype == "dim")

    def uses_dtype(self, dtype: str) -> bool:
        return any(isinstance(p, TensorParam) and p.dtype == dtype for p in self.params)


@dataclass(frozen=True)
class ModuleIR:
    source_path: str
    source_text: str
    constants: dict[str, int] = field(default_factory=dict)
    kernels: tuple[KernelIR, ...] = ()


def format_expr(e: Expr) -> str:
    if isinstance(e, IntLit):
        return str(e.value)
    if isinstance(e, FloatLit):
        return repr(e.value)
    if isinstance(e, BoolLit):
        return "true" if e.value else "false"
    if isinstance(e, VarRef):
        return e.name
    if isinstance(e, BidExpr):
        return f"bid({e.axis})"
    if isinstance(e, TidExpr):
        return f"tid({e.axis})"
    if isinstance(e, BinOp):
        return f"({format_expr(e.left)} {e.op} {format_expr(e.right)})"
    if isinstance(e, UnaryOp):
        return f"({e.op} {format_expr(e.operand)})"
    if isinstance(e, SelectExpr):
        return f"select({format_expr(e.cond)}, {format_expr(e.then_expr)}, {format_expr(e.else_expr)})"
    if isinstance(e, CeilDivExpr):
        return f"ceildiv({format_expr(e.num)}, {format_expr(e.den)})"
    if isinstance(e, CastF32):
        return f"f32({format_expr(e.value)})"
    if isinstance(e, SqrtExpr):
        return f"sqrt({format_expr(e.value)})"
    if isinstance(e, ExpExpr):
        return f"exp({format_expr(e.value)})"
    if isinstance(e, LogExpr):
        return f"log({format_expr(e.value)})"
    if isinstance(e, SinExpr):
        return f"sin({format_expr(e.value)})"
    if isinstance(e, CosExpr):
        return f"cos({format_expr(e.value)})"
    if isinstance(e, AbsExpr):
        return f"abs({format_expr(e.value)})"
    if isinstance(e, MaxExpr):
        return f"max({format_expr(e.left)}, {format_expr(e.right)})"
    if isinstance(e, MinExpr):
        return f"min({format_expr(e.left)}, {format_expr(e.right)})"
    if isinstance(e, IsFiniteExpr):
        return f"isfinite({format_expr(e.value)})"
    if isinstance(e, BoundedExpr):
        return f"bounded({e.tensor}, {e.limit})"
    if isinstance(e, GlobalLoad):
        idx = ", ".join(format_expr(i) for i in e.indices)
        return f"load.global {e.tensor}[{idx}]"
    if isinstance(e, SharedLoad):
        idx = ", ".join(format_expr(i) for i in e.indices)
        return f"load.shared {e.array}[{idx}]"
    if isinstance(e, Load4Expr):
        idx = ", ".join(format_expr(i) for i in e.indices)
        return f"load.vec4 {e.tensor}[{idx}]"
    if isinstance(e, Dot4Expr):
        return f"dot4({format_expr(e.left)}, {format_expr(e.right)})"
    if isinstance(e, Vec4MaxExpr):
        return f"v4_max({format_expr(e.value)})"
    if isinstance(e, Vec4SumExpr):
        return f"v4_sum({format_expr(e.value)})"
    if isinstance(e, BlockSumExpr):
        return f"reduce.workgroup.add({format_expr(e.value)})"
    if isinstance(e, BlockMaxExpr):
        return f"reduce.workgroup.max({format_expr(e.value)})"
    return repr(e)


def pretty_print_kernel(k: KernelIR) -> str:
    lines: list[str] = []
    grid_s = ", ".join(format_expr(g) for g in k.grid)
    block_s = ", ".join(str(b) for b in k.block)
    params_s = ", ".join(
        f"{p.name}: {p.format_type()}" if isinstance(p, TensorParam) else f"{p.name}: {p.dtype}"
        for p in k.params
    )
    lines.append(f"kernel @{k.name} grid=({grid_s}) block=({block_s}) ({params_s}) {{")
    for req in k.requires:
        lines.append(f"  requires {format_expr(req)}")
    for sh in k.shared_allocs:
        dims = "x".join(str(d) for d in sh.shape)
        lines.append(f"  shared %{sh.name}: {sh.dtype}[{dims}] ({sh.total_bytes} bytes)")

    def emit_stmts(stmts: tuple[Stmt, ...], indent: str) -> None:
        for st in stmts:
            if isinstance(st, AssignStmt):
                tag = "let" if st.is_decl else "set"
                lines.append(f"{indent}{tag} {st.target}: {st.value.ty} = {format_expr(st.value)}")
            elif isinstance(st, SharedStoreStmt):
                idx = ", ".join(format_expr(i) for i in st.indices)
                lines.append(f"{indent}store.shared {st.array}[{idx}] = {format_expr(st.value)}")
            elif isinstance(st, GlobalStoreStmt):
                idx = ", ".join(format_expr(i) for i in st.indices)
                lines.append(f"{indent}store.global {st.tensor}[{idx}] = {format_expr(st.value)}")
            elif isinstance(st, Store4Stmt):
                idx = ", ".join(format_expr(i) for i in st.indices)
                lines.append(f"{indent}store.vec4 {st.tensor}[{idx}] = {format_expr(st.value)}")
            elif isinstance(st, SyncThreadsStmt):
                lines.append(f"{indent}barrier.workgroup()")
            elif isinstance(st, TileMmaStmt):
                tag = "mma.tile64x128" if st.tile_m == 64 else "mma.tile16"
                lines.append(
                    f"{indent}{tag} {st.c_tensor} = {st.a_tensor} @ {st.b_tensor} "
                    f"(row0={format_expr(st.row0)}, col0={format_expr(st.col0)}, K={format_expr(st.k_dim)})"
                )
            elif isinstance(st, ForStmt):
                lines.append(
                    f"{indent}for {st.var} in range({format_expr(st.start)}, {format_expr(st.stop)}, {st.step}) {{"
                )
                emit_stmts(st.body, indent + "  ")
                lines.append(f"{indent}}}")
            elif isinstance(st, IfStmt):
                lines.append(f"{indent}if {format_expr(st.cond)} {{")
                emit_stmts(st.then_body, indent + "  ")
                if st.else_body:
                    lines.append(f"{indent}}} else {{")
                    emit_stmts(st.else_body, indent + "  ")
                lines.append(f"{indent}}}")

    emit_stmts(k.body, "  ")
    lines.append("}")
    return "\n".join(lines)
