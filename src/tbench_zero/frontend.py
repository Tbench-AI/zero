# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Whitelist AST parser, name/type checker, and IR lowering for Tbench Zero.

Zero `.zero` files are NEVER executed through Python's `eval`, `exec`, or module importer.
"""

from __future__ import annotations

import ast
from pathlib import Path

from .diagnostics import Diagnostic, Span, ZeroError
from .ir import (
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
    Param,
    ScalarParam,
    ScalarType,
    SelectExpr,
    SharedAlloc,
    SharedLoad,
    SharedStoreStmt,
    SinExpr,
    SqrtExpr,
    Stmt,
    Store4Stmt,
    SyncThreadsStmt,
    TensorDtype,
    TensorParam,
    TidExpr,
    TileMmaStmt,
    UnaryOp,
    ValueType,
    VarRef,
    Vec4MaxExpr,
    Vec4SumExpr,
)

_INT_TYPES: frozenset[ValueType] = frozenset({"dim", "i32", "i64"})
_SCALAR_TYPE_NAMES: dict[str, ScalarType] = {
    "dim": "dim",
    "i32": "i32",
    "i64": "i64",
    "f32": "f32",
    "bool": "bool",
}


def _span(node: ast.AST, filename: str) -> Span:
    return Span(
        file=filename,
        line=getattr(node, "lineno", 1),
        col=getattr(node, "col_offset", 0) + 1,
        end_line=getattr(node, "end_lineno", getattr(node, "lineno", 1)),
        end_col=(getattr(node, "end_col_offset", getattr(node, "col_offset", 0) + 1)) + 1,
    )


def _err(code: str, msg: str, node: ast.AST, filename: str, *, help_text: str | None = None) -> ZeroError:
    return ZeroError(
        Diagnostic(
            code=code,
            category="frontend",
            message=msg,
            span=_span(node, filename),
            help=help_text,
        ),
        exit_code=1,
    )


def _eval_const_int(node: ast.AST, consts: dict[str, int], filename: str) -> int:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id in consts:
            return consts[node.id]
        raise _err("Z0003", f"Unknown compile-time constant `{node.id}`.", node, filename)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_const_int(node.operand, consts, filename)
    if isinstance(node, ast.BinOp):
        left = _eval_const_int(node.left, consts, filename)
        right = _eval_const_int(node.right, consts, filename)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise _err("Z0004", "Division by zero in compile-time constant.", node, filename)
            return left // right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise _err("Z0004", "Modulo by zero in compile-time constant.", node, filename)
            return left % right
    raise _err("Z0003", "Unsupported compile-time integer constant expression.", node, filename)


def _is_int_ty(ty: ValueType) -> bool:
    return ty in _INT_TYPES


class _KernelLowerer:
    def __init__(self, filename: str, consts: dict[str, int]) -> None:
        self.filename = filename
        self.consts = dict(consts)
        self.env: dict[str, ValueType] = {}
        self.scalar_params: set[str] = set()
        self.tensors: dict[str, TensorParam] = {}
        self.shared: dict[str, SharedAlloc] = {}
        self.uses_block_sum: bool = False
        self.uses_block_max: bool = False
        self.uses_tile_mma: bool = False
        self.uses_tile_mma64x128: bool = False
        self.grid_rank: int = 1
        self.block_rank: int = 1

    def _sp(self, node: ast.AST) -> Span:
        return _span(node, self.filename)

    def _parse_param(self, arg: ast.arg, known_dims: set[str]) -> Param:
        if arg.annotation is None:
            raise _err("Z0010", f"Parameter `{arg.arg}` requires an explicit type annotation.", arg, self.filename)
        ann = arg.annotation
        if isinstance(ann, ast.Name) and ann.id in _SCALAR_TYPE_NAMES:
            sty = _SCALAR_TYPE_NAMES[ann.id]
            if sty == "dim":
                known_dims.add(arg.arg)
            self.env[arg.arg] = sty
            self.scalar_params.add(arg.arg)
            return ScalarParam(name=arg.arg, dtype=sty, span=self._sp(arg))

        if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name) and ann.value.id in ("In", "Out"):
            access = "In" if ann.value.id == "In" else "Out"
            sl = ann.slice
            elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
            if len(elts) < 2:
                raise _err(
                    "Z0011",
                    f"Tensor type `{access}[...]` requires element dtype and at least 1 dimension.",
                    ann,
                    self.filename,
                )
            dtype_node = elts[0]
            if not (isinstance(dtype_node, ast.Name) and dtype_node.id in ("f32", "bf16", "fp16")):
                raise _err(
                    "Z0012",
                    "Zero supports `f32`, `bf16`, and `fp16` tensor storage (`In[f32|bf16|fp16, ...]` / `Out[f32|bf16|fp16, ...]`).",
                    dtype_node,
                    self.filename,
                )
            tensor_dtype: TensorDtype = dtype_node.id  # type: ignore[assignment]
            shape_refs: list[DimRef] = []
            for d_node in elts[1:]:
                if isinstance(d_node, ast.Name):
                    if d_node.id in known_dims:
                        shape_refs.append(DimRef(name=d_node.id))
                    elif d_node.id in self.consts:
                        val = self.consts[d_node.id]
                        if val <= 0:
                            raise _err("Z0013", f"Tensor dimension `{d_node.id}` must be > 0.", d_node, self.filename)
                        shape_refs.append(DimRef(const_val=val))
                    else:
                        raise _err(
                            "Z0013",
                            f"Unknown dimension `{d_node.id}` in tensor `{arg.arg}` (declare `{d_node.id}: dim` before the tensor parameter).",
                            d_node,
                            self.filename,
                        )
                elif isinstance(d_node, ast.Constant) and type(d_node.value) is int:
                    if int(d_node.value) <= 0:
                        raise _err("Z0013", "Constant tensor dimension must be > 0.", d_node, self.filename)
                    shape_refs.append(DimRef(const_val=int(d_node.value)))
                else:
                    raise _err("Z0013", "Tensor dimension must be a `dim` parameter or positive constant.", d_node, self.filename)

            tp = TensorParam(
                name=arg.arg,
                access=access,
                dtype=tensor_dtype,
                shape=tuple(shape_refs),
                span=self._sp(arg),
            )
            self.tensors[arg.arg] = tp
            return tp

        raise _err("Z0011", f"Unsupported type annotation on parameter `{arg.arg}`.", ann, self.filename)

    def _lower_expr(self, node: ast.AST, *, in_requires: bool = False, allow_block_reduce: bool = False) -> Expr:
        sp = self._sp(node)

        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                return BoolLit(ty="bool", span=sp, value=bool(node.value))
            if type(node.value) is int:
                iv = int(node.value)
                if iv < -(1 << 63) + 1 or iv > (1 << 63) - 1:
                    raise _err("Z0020", f"Integer literal `{iv}` exceeds signed 64-bit ABI range.", node, self.filename)
                return IntLit(ty="i64", span=sp, value=iv)
            if type(node.value) is float:
                return FloatLit(ty="f32", span=sp, value=float(node.value))
            raise _err("Z0020", f"Unsupported literal of type {type(node.value).__name__}.", node, self.filename)

        if isinstance(node, ast.Name):
            if node.id in self.consts:
                return IntLit(ty="i64", span=sp, value=self.consts[node.id])
            if node.id in self.env:
                return VarRef(ty=self.env[node.id], span=sp, name=node.id)
            raise _err("Z0021", f"Undefined variable `{node.id}`.", node, self.filename)

        if isinstance(node, ast.UnaryOp):
            operand = self._lower_expr(node.operand, in_requires=in_requires)
            if isinstance(node.op, ast.USub):
                if operand.ty in ("f32", "vec4_f32") or _is_int_ty(operand.ty):
                    return UnaryOp(ty=operand.ty, span=sp, op="-", operand=operand)
                raise _err("Z0022", f"Cannot negate value of type `{operand.ty}`.", node, self.filename)
            if isinstance(node.op, ast.Not):
                if operand.ty != "bool":
                    raise _err("Z0022", f"`not` requires `bool`, got `{operand.ty}`.", node, self.filename)
                return UnaryOp(ty="bool", span=sp, op="not", operand=operand)
            raise _err("Z0022", f"Unsupported unary operator `{type(node.op).__name__}`.", node, self.filename)

        if isinstance(node, ast.BoolOp):
            op_str = "and" if isinstance(node.op, ast.And) else "or"
            vals = [self._lower_expr(v, in_requires=in_requires) for v in node.values]
            for v, raw in zip(vals, node.values, strict=True):
                if v.ty != "bool":
                    raise _err("Z0023", f"`{op_str}` operand must be `bool`, got `{v.ty}`.", raw, self.filename)
            cur = vals[0]
            for nxt in vals[1:]:
                cur = BinOp(ty="bool", span=sp, op=op_str, left=cur, right=nxt)
            return cur

        if isinstance(node, ast.Compare):
            left = self._lower_expr(node.left, in_requires=in_requires)
            parts: list[Expr] = []
            cur_left = left
            for op_node, comp_node in zip(node.ops, node.comparators, strict=True):
                right = self._lower_expr(comp_node, in_requires=in_requires)
                if isinstance(op_node, ast.Eq):
                    op_s = "=="
                elif isinstance(op_node, ast.NotEq):
                    op_s = "!="
                elif isinstance(op_node, ast.Lt):
                    op_s = "<"
                elif isinstance(op_node, ast.LtE):
                    op_s = "<="
                elif isinstance(op_node, ast.Gt):
                    op_s = ">"
                elif isinstance(op_node, ast.GtE):
                    op_s = ">="
                else:
                    raise _err("Z0024", f"Unsupported comparison `{type(op_node).__name__}`.", node, self.filename)

                if not ((_is_int_ty(cur_left.ty) and _is_int_ty(right.ty)) or (cur_left.ty == "f32" and right.ty == "f32")):
                    raise _err(
                        "Z0024",
                        f"Incompatible types for `{op_s}`: `{cur_left.ty}` and `{right.ty}`.",
                        comp_node,
                        self.filename,
                    )
                parts.append(BinOp(ty="bool", span=sp, op=op_s, left=cur_left, right=right))
                cur_left = right
            out = parts[0]
            for p in parts[1:]:
                out = BinOp(ty="bool", span=sp, op="and", left=out, right=p)
            return out

        if isinstance(node, ast.BinOp):
            left = self._lower_expr(node.left, in_requires=in_requires)
            right = self._lower_expr(node.right, in_requires=in_requires)
            if isinstance(node.op, ast.Add):
                op_s = "+"
            elif isinstance(node.op, ast.Sub):
                op_s = "-"
            elif isinstance(node.op, ast.Mult):
                op_s = "*"
            elif isinstance(node.op, ast.Div):
                op_s = "/"
            elif isinstance(node.op, ast.FloorDiv):
                op_s = "//"
            elif isinstance(node.op, ast.Mod):
                op_s = "%"
            else:
                raise _err("Z0025", f"Unsupported binary operator `{type(node.op).__name__}`.", node, self.filename)

            if _is_int_ty(left.ty) and _is_int_ty(right.ty):
                if op_s == "/":
                    raise _err("Z0025", "Use `//` for integer division or `f32(...)` for float division.", node, self.filename)
                return BinOp(ty="i64", span=sp, op=op_s, left=left, right=right)
            if left.ty == "f32" and right.ty == "f32" and op_s in ("+", "-", "*", "/"):
                return BinOp(ty="f32", span=sp, op=op_s, left=left, right=right)
            if left.ty == "vec4_f32" and right.ty == "vec4_f32" and op_s in ("+", "-", "*", "/"):
                return BinOp(ty="vec4_f32", span=sp, op=op_s, left=left, right=right)
            if left.ty == "vec4_f32" and right.ty == "f32" and op_s in ("+", "-", "*", "/"):
                return BinOp(ty="vec4_f32", span=sp, op=op_s, left=left, right=right)
            if left.ty == "f32" and right.ty == "vec4_f32" and op_s in ("+", "-", "*", "/"):
                return BinOp(ty="vec4_f32", span=sp, op=op_s, left=left, right=right)
            raise _err(
                "Z0025",
                f"Incompatible operand types for `{op_s}`: `{left.ty}` and `{right.ty}`.",
                node,
                self.filename,
            )

        if isinstance(node, ast.IfExp):
            cond = self._lower_expr(node.test, in_requires=in_requires)
            if cond.ty != "bool":
                raise _err("Z0026", f"Conditional expression guard must be `bool`, got `{cond.ty}`.", node.test, self.filename)
            t_e = self._lower_expr(node.body, in_requires=in_requires)
            e_e = self._lower_expr(node.orelse, in_requires=in_requires)
            if t_e.ty != e_e.ty:
                if _is_int_ty(t_e.ty) and _is_int_ty(e_e.ty):
                    return SelectExpr(ty="i64", span=sp, cond=cond, then_expr=t_e, else_expr=e_e)
                raise _err("Z0026", f"Conditional branches have mismatched types `{t_e.ty}` and `{e_e.ty}`.", node, self.filename)
            return SelectExpr(ty=t_e.ty, span=sp, cond=cond, then_expr=t_e, else_expr=e_e)

        if isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name):
                raise _err("Z0027", "Only direct tensor or shared array indexing is supported.", node, self.filename)
            name = node.value.id
            raw_idxs = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            idxs: list[Expr] = []
            for raw_i in raw_idxs:
                if isinstance(raw_i, ast.Slice):
                    raise _err("Z0027", "Python slicing is not permitted in Zero kernels.", raw_i, self.filename)
                ie = self._lower_expr(raw_i, in_requires=in_requires)
                if not _is_int_ty(ie.ty):
                    raise _err("Z0027", f"Index must be integer, got `{ie.ty}`.", raw_i, self.filename)
                idxs.append(ie)

            if name in self.tensors:
                tp = self.tensors[name]
                if tp.access != "In":
                    raise _err("Z0028", f"Cannot read from write-only tensor `{name}`.", node, self.filename)
                if len(idxs) != tp.rank:
                    raise _err("Z0028", f"Tensor `{name}` expects {tp.rank} index(es), got {len(idxs)}.", node, self.filename)
                return GlobalLoad(ty="f32", span=sp, tensor=name, indices=tuple(idxs))
            if name in self.shared:
                sh = self.shared[name]
                if len(idxs) != sh.rank:
                    raise _err("Z0028", f"Shared array `{name}` expects {sh.rank} index(es), got {len(idxs)}.", node, self.filename)
                return SharedLoad(ty="f32", span=sp, array=name, indices=tuple(idxs))
            raise _err("Z0021", f"Unknown indexable tensor or shared buffer `{name}`.", node, self.filename)

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise _err("Z0030", "Only built-in Zero intrinsics may be called.", node, self.filename)
            if node.keywords:
                raise _err("Z0030", f"Intrinsic `{node.func.id}` does not accept keyword arguments.", node, self.filename)
            fn = node.func.id
            args = node.args

            if fn in ("bid", "tid"):
                if len(args) != 1 or not (isinstance(args[0], ast.Constant) and type(args[0].value) is int):
                    raise _err("Z0031", f"`{fn}` requires a single integer literal axis (0 or 1).", node, self.filename)
                axis = int(args[0].value)
                max_rank = self.grid_rank if fn == "bid" else self.block_rank
                if axis < 0 or axis >= max_rank:
                    raise _err("Z0031", f"`{fn}({axis})` is out of range for rank-{max_rank} launch geometry.", node, self.filename)
                return BidExpr(ty="i64", span=sp, axis=axis) if fn == "bid" else TidExpr(ty="i64", span=sp, axis=axis)

            if fn == "ceildiv":
                if len(args) != 2:
                    raise _err("Z0031", "`ceildiv(a, b)` requires 2 integer arguments.", node, self.filename)
                a = self._lower_expr(args[0], in_requires=in_requires)
                den_val = _eval_const_int(args[1], self.consts, self.filename)
                if den_val <= 0:
                    raise _err("Z0031", "`ceildiv` denominator must be a positive compile-time constant.", args[1], self.filename)
                if not _is_int_ty(a.ty):
                    raise _err("Z0031", "`ceildiv` numerator must be integer.", args[0], self.filename)
                return CeilDivExpr(ty="i64", span=sp, num=a, den=IntLit(ty="i64", span=self._sp(args[1]), value=den_val))

            if fn == "f32":
                if len(args) != 1:
                    raise _err("Z0031", "`f32(x)` requires 1 argument.", node, self.filename)
                v = self._lower_expr(args[0], in_requires=in_requires)
                if not (_is_int_ty(v.ty) or v.ty == "f32"):
                    raise _err("Z0031", f"Cannot cast `{v.ty}` to `f32`.", node, self.filename)
                return CastF32(ty="f32", span=sp, value=v)

            if fn == "sqrt":
                if len(args) != 1:
                    raise _err("Z0031", "`sqrt(x)` requires 1 `f32` argument.", node, self.filename)
                v = self._lower_expr(args[0], in_requires=in_requires)
                if v.ty != "f32":
                    raise _err("Z0031", f"`sqrt` requires `f32`, got `{v.ty}`.", node, self.filename)
                return SqrtExpr(ty="f32", span=sp, value=v)

            if fn in ("exp", "log", "sin", "cos", "abs"):
                if len(args) != 1:
                    raise _err("Z0031", f"`{fn}(x)` requires 1 `f32` argument.", node, self.filename)
                v = self._lower_expr(args[0], in_requires=in_requires)
                if fn == "exp" and v.ty == "vec4_f32":
                    return ExpExpr(ty="vec4_f32", span=sp, value=v)
                if v.ty != "f32":
                    raise _err("Z0031", f"`{fn}` requires `f32`, got `{v.ty}`.", node, self.filename)
                cls = {"exp": ExpExpr, "log": LogExpr, "sin": SinExpr, "cos": CosExpr, "abs": AbsExpr}[fn]
                return cls(ty="f32", span=sp, value=v)

            if fn in ("max", "min"):
                if len(args) != 2:
                    raise _err("Z0031", f"`{fn}(a, b)` requires 2 `f32` arguments.", node, self.filename)
                a = self._lower_expr(args[0], in_requires=in_requires)
                b = self._lower_expr(args[1], in_requires=in_requires)
                if a.ty == "vec4_f32" and b.ty in ("f32", "vec4_f32"):
                    return MaxExpr(ty="vec4_f32", span=sp, left=a, right=b) if fn == "max" else MinExpr(ty="vec4_f32", span=sp, left=a, right=b)
                if a.ty != "f32" or b.ty != "f32":
                    raise _err("Z0031", f"`{fn}` requires two `f32` values, got `{a.ty}` and `{b.ty}`.", node, self.filename)
                return MaxExpr(ty="f32", span=sp, left=a, right=b) if fn == "max" else MinExpr(ty="f32", span=sp, left=a, right=b)

            if fn == "isfinite":
                if not in_requires or len(args) != 1:
                    raise _err("Z0031", "`isfinite(x)` is permitted inside `requires(...)` with 1 `f32` argument.", node, self.filename)
                v = self._lower_expr(args[0], in_requires=True)
                if v.ty != "f32":
                    raise _err("Z0031", f"`isfinite` requires `f32`, got `{v.ty}`.", node, self.filename)
                return IsFiniteExpr(ty="bool", span=sp, value=v)

            if fn == "bounded":
                if not in_requires or len(args) != 2:
                    raise _err("Z0031", "`bounded(tensor, limit)` is permitted inside `requires(...)`.", node, self.filename)
                if not isinstance(args[0], ast.Name) or args[0].id not in self.tensors:
                    raise _err("Z0031", "`bounded` first argument must be a tensor parameter name.", args[0], self.filename)
                if not (isinstance(args[1], ast.Constant) and isinstance(args[1].value, (int, float)) and type(args[1].value) is not bool):
                    raise _err("Z0031", "`bounded` limit must be a positive numeric literal.", args[1], self.filename)
                lim = float(args[1].value)
                if lim <= 0.0:
                    raise _err("Z0031", "`bounded` limit must be > 0.", args[1], self.filename)
                return BoundedExpr(ty="bool", span=sp, tensor=args[0].id, limit=lim)

            if fn == "load4":
                if len(args) < 2 or not isinstance(args[0], ast.Name) or args[0].id not in self.tensors:
                    raise _err("Z0032", "`load4(tensor, idx0, ...)` requires a read-only tensor and indices.", node, self.filename)
                tp = self.tensors[args[0].id]
                if tp.access != "In":
                    raise _err("Z0032", f"`load4` cannot read write-only tensor `{tp.name}`.", node, self.filename)
                idxs = [self._lower_expr(a) for a in args[1:]]
                if len(idxs) != tp.rank:
                    raise _err("Z0032", f"`load4` on `{tp.name}` expects {tp.rank} index(es), got {len(idxs)}.", node, self.filename)
                for ie, raw_a in zip(idxs, args[1:], strict=True):
                    if not _is_int_ty(ie.ty):
                        raise _err("Z0032", f"`load4` index must be integer, got `{ie.ty}`.", raw_a, self.filename)
                return Load4Expr(ty="vec4_f32", span=sp, tensor=tp.name, indices=tuple(idxs))

            if fn == "dot4":
                if len(args) != 2:
                    raise _err("Z0032", "`dot4(a, b)` requires 2 `vec4_f32` arguments.", node, self.filename)
                a = self._lower_expr(args[0])
                b = self._lower_expr(args[1])
                if a.ty != "vec4_f32" or b.ty != "vec4_f32":
                    raise _err("Z0032", f"`dot4` requires two `vec4_f32` values, got `{a.ty}` and `{b.ty}`.", node, self.filename)
                return Dot4Expr(ty="f32", span=sp, left=a, right=b)

            if fn in ("v4_max", "v4_sum"):
                if len(args) != 1:
                    raise _err("Z0032", f"`{fn}(v)` requires 1 `vec4_f32` argument.", node, self.filename)
                v = self._lower_expr(args[0])
                if v.ty != "vec4_f32":
                    raise _err("Z0032", f"`{fn}` requires `vec4_f32`, got `{v.ty}`.", node, self.filename)
                return Vec4MaxExpr(ty="f32", span=sp, value=v) if fn == "v4_max" else Vec4SumExpr(ty="f32", span=sp, value=v)

            if fn == "block_sum":
                if not allow_block_reduce:
                    raise _err(
                        "Z0032",
                        "`block_sum(...)` must be assigned directly to a local variable (e.g., `s = block_sum(v)`).",
                        node,
                        self.filename,
                        help_text="Assign `block_sum(v)` to a variable first instead of nesting it inside another expression.",
                    )
                if len(args) != 1:
                    raise _err("Z0032", "`block_sum(x)` requires 1 `f32` argument.", node, self.filename)
                v = self._lower_expr(args[0])
                if v.ty != "f32":
                    raise _err("Z0032", f"`block_sum` requires `f32`, got `{v.ty}`.", node, self.filename)
                self.uses_block_sum = True
                return BlockSumExpr(ty="f32", span=sp, value=v)

            if fn == "block_max":
                if not allow_block_reduce:
                    raise _err(
                        "Z0032",
                        "`block_max(...)` must be assigned directly to a local variable (e.g., `m = block_max(v)`).",
                        node,
                        self.filename,
                        help_text="Assign `block_max(v)` to a variable first instead of nesting it inside another expression.",
                    )
                if len(args) != 1:
                    raise _err("Z0032", "`block_max(x)` requires 1 `f32` argument.", node, self.filename)
                v = self._lower_expr(args[0])
                if v.ty != "f32":
                    raise _err("Z0032", f"`block_max` requires `f32`, got `{v.ty}`.", node, self.filename)
                self.uses_block_max = True
                return BlockMaxExpr(ty="f32", span=sp, value=v)

            raise _err("Z0030", f"Unknown Zero intrinsic `{fn}`.", node, self.filename)

        raise _err("Z0029", f"Unsupported syntax node `{type(node).__name__}` in expression.", node, self.filename)

    def _lower_stmts(self, nodes: list[ast.stmt], *, allow_shared: bool = False) -> tuple[list[Stmt], list[SharedAlloc]]:
        stmts: list[Stmt] = []
        shared_allocs: list[SharedAlloc] = []

        for node in nodes:
            sp = self._sp(node)
            if isinstance(node, ast.Assign):
                if len(node.targets) != 1:
                    raise _err("Z0040", "Chained assignment is not supported.", node, self.filename)
                tgt = node.targets[0]

                # shared(f32, ...)
                if (
                    isinstance(tgt, ast.Name)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "shared"
                ):
                    if not allow_shared:
                        raise _err("Z0041", "`shared(...)` declarations must appear at kernel top level.", node, self.filename)
                    if tgt.id in self.shared or tgt.id in self.env or tgt.id in self.tensors:
                        raise _err("Z0041", f"Duplicate symbol `{tgt.id}`.", tgt, self.filename)
                    cargs = node.value.args
                    if len(cargs) < 2 or not (isinstance(cargs[0], ast.Name) and cargs[0].id == "f32"):
                        raise _err("Z0041", "`shared(f32, d0, ...)` requires `f32` and constant positive dimensions.", node, self.filename)
                    dims: list[int] = []
                    for d_node in cargs[1:]:
                        dv = _eval_const_int(d_node, self.consts, self.filename)
                        if dv <= 0:
                            raise _err("Z0041", "Shared-memory dimension must be > 0.", d_node, self.filename)
                        dims.append(dv)
                    sa = SharedAlloc(name=tgt.id, dtype="f32", shape=tuple(dims), span=sp)
                    self.shared[tgt.id] = sa
                    shared_allocs.append(sa)
                    continue

                if isinstance(tgt, ast.Name):
                    if tgt.id in self.tensors or tgt.id in self.shared or tgt.id in self.consts or tgt.id in self.scalar_params:
                        raise _err("Z0042", f"Cannot assign to immutable parameter/buffer/constant `{tgt.id}`.", tgt, self.filename)
                    val = self._lower_expr(node.value, allow_block_reduce=True)
                    if tgt.id in self.env:
                        prev = self.env[tgt.id]
                        if prev != val.ty and not (_is_int_ty(prev) and _is_int_ty(val.ty)):
                            raise _err("Z0042", f"Variable `{tgt.id}` has type `{prev}`, cannot assign `{val.ty}`.", node, self.filename)
                        stmts.append(AssignStmt(span=sp, target=tgt.id, value=val, is_decl=False))
                    else:
                        self.env[tgt.id] = val.ty
                        stmts.append(AssignStmt(span=sp, target=tgt.id, value=val, is_decl=True))
                    continue

                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                    name = tgt.value.id
                    raw_idxs = list(tgt.slice.elts) if isinstance(tgt.slice, ast.Tuple) else [tgt.slice]
                    idxs = [self._lower_expr(r) for r in raw_idxs]
                    for ie, raw_i in zip(idxs, raw_idxs, strict=True):
                        if not _is_int_ty(ie.ty):
                            raise _err("Z0043", f"Store index must be integer, got `{ie.ty}`.", raw_i, self.filename)
                    val = self._lower_expr(node.value)
                    if val.ty != "f32":
                        raise _err("Z0043", f"Scalar store requires `f32`, got `{val.ty}`.", node.value, self.filename)
                    if name in self.shared:
                        sh = self.shared[name]
                        if len(idxs) != sh.rank:
                            raise _err("Z0043", f"Shared array `{name}` expects {sh.rank} index(es), got {len(idxs)}.", tgt, self.filename)
                        stmts.append(SharedStoreStmt(span=sp, array=name, indices=tuple(idxs), value=val))
                        continue
                    if name in self.tensors:
                        tp = self.tensors[name]
                        if tp.access != "Out":
                            raise _err("Z0043", f"Cannot store into read-only tensor `{name}`.", tgt, self.filename)
                        if len(idxs) != tp.rank:
                            raise _err("Z0043", f"Tensor `{name}` expects {tp.rank} index(es), got {len(idxs)}.", tgt, self.filename)
                        stmts.append(GlobalStoreStmt(span=sp, tensor=name, indices=tuple(idxs), value=val))
                        continue
                    raise _err("Z0021", f"Unknown writable buffer `{name}`.", tgt, self.filename)

                raise _err("Z0040", "Unsupported assignment target.", tgt, self.filename)

            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                fn = node.value.func.id
                cargs = node.value.args
                if fn == "sync_threads":
                    if cargs or node.value.keywords:
                        raise _err("Z0044", "`sync_threads()` takes no arguments.", node, self.filename)
                    stmts.append(SyncThreadsStmt(span=sp))
                    continue
                if fn == "store4":
                    if len(cargs) < 3 or not isinstance(cargs[0], ast.Name) or cargs[0].id not in self.tensors:
                        raise _err("Z0044", "`store4(tensor, idx0, ..., vec4)` requires a write-only tensor, indices, and a `vec4_f32` value.", node, self.filename)
                    tp = self.tensors[cargs[0].id]
                    if tp.access != "Out":
                        raise _err("Z0044", f"`store4` cannot write to read-only tensor `{tp.name}`.", node, self.filename)
                    idxs = [self._lower_expr(a) for a in cargs[1:-1]]
                    if len(idxs) != tp.rank:
                        raise _err("Z0044", f"`store4` on `{tp.name}` expects {tp.rank} index(es), got {len(idxs)}.", node, self.filename)
                    for ie, raw_a in zip(idxs, cargs[1:-1], strict=True):
                        if not _is_int_ty(ie.ty):
                            raise _err("Z0044", f"`store4` index must be integer, got `{ie.ty}`.", raw_a, self.filename)
                    val = self._lower_expr(cargs[-1])
                    if val.ty != "vec4_f32":
                        raise _err("Z0044", f"`store4` value must be `vec4_f32`, got `{val.ty}`.", cargs[-1], self.filename)
                    stmts.append(Store4Stmt(span=sp, tensor=tp.name, indices=tuple(idxs), value=val))
                    continue
                if fn in ("mma_tile16", "mma_tile64x128"):
                    tm, tn, tk = (64, 128, 64) if fn == "mma_tile64x128" else (16, 16, 16)
                    if len(cargs) != 6:
                        raise _err(
                            "Z0044",
                            f"`{fn}(C, A, B, row0, col0, K)` requires 6 arguments: output tensor C, input tensors A and B, row0, col0, and K.",
                            node,
                            self.filename,
                        )
                    for idx_a, label in ((0, "C"), (1, "A"), (2, "B")):
                        if not isinstance(cargs[idx_a], ast.Name) or cargs[idx_a].id not in self.tensors:
                            raise _err("Z0044", f"`{fn}` argument `{label}` must be a tensor parameter.", cargs[idx_a], self.filename)
                    tc = self.tensors[cargs[0].id]
                    ta = self.tensors[cargs[1].id]
                    tb = self.tensors[cargs[2].id]
                    if tc.access != "Out" or tc.dtype != "f32" or tc.rank != 2:
                        raise _err("Z0044", f"`{fn}` output `{tc.name}` must be `Out[f32, M, N]`.", cargs[0], self.filename)
                    if ta.access != "In" or ta.dtype not in ("bf16", "fp16") or ta.rank != 2:
                        raise _err("Z0044", f"`{fn}` input `{ta.name}` must be `In[bf16|fp16, M, K]`.", cargs[1], self.filename)
                    if tb.access != "In" or tb.dtype != ta.dtype or tb.rank != 2:
                        raise _err("Z0044", f"`{fn}` input `{tb.name}` must be `In[{ta.dtype}, K, N]`.", cargs[2], self.filename)
                    row0_e = self._lower_expr(cargs[3])
                    col0_e = self._lower_expr(cargs[4])
                    k_e = self._lower_expr(cargs[5])
                    for arg_e, raw_a, nm in ((row0_e, cargs[3], "row0"), (col0_e, cargs[4], "col0"), (k_e, cargs[5], "K")):
                        if not _is_int_ty(arg_e.ty):
                            raise _err("Z0044", f"`{fn}` `{nm}` must be integer, got `{arg_e.ty}`.", raw_a, self.filename)
                    if fn == "mma_tile64x128":
                        self.uses_tile_mma64x128 = True
                    else:
                        self.uses_tile_mma = True
                    stmts.append(
                        TileMmaStmt(
                            span=sp,
                            c_tensor=tc.name,
                            a_tensor=ta.name,
                            b_tensor=tb.name,
                            row0=row0_e,
                            col0=col0_e,
                            k_dim=k_e,
                            tile_m=tm,
                            tile_n=tn,
                            tile_k=tk,
                        )
                    )
                    continue
                if fn == "requires":
                    raise _err("Z0045", "`requires(...)` declarations must appear at the top of the kernel before executable statements.", node, self.filename)
                raise _err("Z0044", f"Unsupported statement call `{fn}`.", node, self.filename)

            if isinstance(node, ast.For):
                if node.orelse:
                    raise _err("Z0046", "`for ... else` is not supported in Zero.", node, self.filename)
                if not isinstance(node.target, ast.Name):
                    raise _err("Z0046", "Loop variable must be a simple identifier.", node.target, self.filename)
                if not (
                    isinstance(node.iter, ast.Call)
                    and isinstance(node.iter.func, ast.Name)
                    and node.iter.func.id == "range"
                    and len(node.iter.args) == 3
                ):
                    raise _err("Z0046", "Loops must use `range(start, stop, const_step)`.", node.iter, self.filename)
                start_e = self._lower_expr(node.iter.args[0])
                stop_e = self._lower_expr(node.iter.args[1])
                if not (_is_int_ty(start_e.ty) and _is_int_ty(stop_e.ty)):
                    raise _err("Z0046", "`range` bounds must be integers.", node.iter, self.filename)
                step_val = _eval_const_int(node.iter.args[2], self.consts, self.filename)
                if step_val <= 0:
                    raise _err("Z0046", "`range` step must be a positive compile-time constant.", node.iter.args[2], self.filename)
                loop_var = node.target.id
                if loop_var in self.env or loop_var in self.tensors or loop_var in self.shared or loop_var in self.consts:
                    raise _err("Z0046", f"Loop variable `{loop_var}` shadows an existing symbol.", node.target, self.filename)
                saved_env = dict(self.env)
                self.env[loop_var] = "i64"
                body_stmts, _ = self._lower_stmts(node.body, allow_shared=False)
                self.env = saved_env
                stmts.append(
                    ForStmt(
                        span=sp,
                        var=loop_var,
                        start=start_e,
                        stop=stop_e,
                        step=step_val,
                        body=tuple(body_stmts),
                    )
                )
                continue

            if isinstance(node, ast.If):
                cond = self._lower_expr(node.test)
                if cond.ty != "bool":
                    raise _err("Z0047", f"`if` condition must be `bool`, got `{cond.ty}`.", node.test, self.filename)
                saved_env = dict(self.env)
                then_s, _ = self._lower_stmts(node.body, allow_shared=False)
                self.env = dict(saved_env)
                else_s, _ = self._lower_stmts(node.orelse, allow_shared=False) if node.orelse else ([], [])
                self.env = saved_env
                stmts.append(IfStmt(span=sp, cond=cond, then_body=tuple(then_s), else_body=tuple(else_s)))
                continue

            raise _err("Z0049", f"Unsupported statement `{type(node).__name__}` in Zero v0.1.", node, self.filename)

        return stmts, shared_allocs

    def lower_kernel(self, fn_node: ast.FunctionDef) -> KernelIR:
        if len(fn_node.decorator_list) != 1:
            raise _err("Z0005", "Kernel function must have exactly one `@kernel(grid=..., block=...)` decorator.", fn_node, self.filename)
        dec = fn_node.decorator_list[0]
        if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "kernel"):
            raise _err("Z0005", "Expected `@kernel(grid=..., block=...)` decorator.", dec, self.filename)
        kw = {k.arg: k.value for k in dec.keywords if k.arg is not None}
        if "grid" not in kw or "block" not in kw or len(kw) != 2 or dec.args:
            raise _err("Z0005", "`@kernel` requires exact keyword arguments `grid=(...)` and `block=(...)`.", dec, self.filename)

        if fn_node.args.defaults or fn_node.args.kwonlyargs or fn_node.args.vararg or fn_node.args.kwarg:
            raise _err("Z0006", "Kernel parameters must be plain typed positional arguments.", fn_node, self.filename)

        known_dims: set[str] = set()
        params = tuple(self._parse_param(a, known_dims) for a in fn_node.args.args)

        # Parse grid and block tuples (grid may reference dim params and ceildiv; block must be const positive ints)
        grid_raw = kw["grid"]
        block_raw = kw["block"]
        if not isinstance(grid_raw, ast.Tuple) or not (1 <= len(grid_raw.elts) <= 2):
            raise _err("Z0007", "`grid` must be a 1-tuple or 2-tuple of integer expressions.", grid_raw, self.filename)
        if not isinstance(block_raw, ast.Tuple) or not (1 <= len(block_raw.elts) <= 2):
            raise _err("Z0007", "`block` must be a 1-tuple or 2-tuple of positive constant integers.", block_raw, self.filename)

        self.grid_rank = len(grid_raw.elts)
        self.block_rank = len(block_raw.elts)
        grid_exprs: list[Expr] = []
        for g_node in grid_raw.elts:
            ge = self._lower_expr(g_node)
            if not _is_int_ty(ge.ty):
                raise _err("Z0007", f"`grid` component must be integer, got `{ge.ty}`.", g_node, self.filename)
            grid_exprs.append(ge)

        block_dims: list[int] = []
        for b_node in block_raw.elts:
            bv = _eval_const_int(b_node, self.consts, self.filename)
            if bv <= 0:
                raise _err("Z0007", "`block` dimension must be a positive constant integer.", b_node, self.filename)
            block_dims.append(bv)

        # Split leading requires(...) from executable body
        requires: list[Expr] = []
        exec_nodes: list[ast.stmt] = []
        seen_exec = False
        for st in fn_node.body:
            if (
                not seen_exec
                and isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Name)
                and st.value.func.id == "requires"
            ):
                if len(st.value.args) != 1 or st.value.keywords:
                    raise _err("Z0008", "`requires(predicate)` takes exactly 1 boolean argument.", st, self.filename)
                pred = self._lower_expr(st.value.args[0], in_requires=True)
                if pred.ty != "bool":
                    raise _err("Z0008", f"`requires` predicate must be `bool`, got `{pred.ty}`.", st.value.args[0], self.filename)
                requires.append(pred)
            else:
                seen_exec = True
                exec_nodes.append(st)

        body_stmts, shared_allocs = self._lower_stmts(exec_nodes, allow_shared=True)
        return KernelIR(
            name=fn_node.name,
            grid=tuple(grid_exprs),
            block=tuple(block_dims),
            params=params,
            requires=tuple(requires),
            shared_allocs=tuple(shared_allocs),
            body=tuple(body_stmts),
            constants=dict(self.consts),
            var_types=dict(self.env),
            span=self._sp(fn_node),
            uses_block_sum=self.uses_block_sum,
            uses_block_max=self.uses_block_max,
            uses_tile_mma=self.uses_tile_mma,
            uses_tile_mma64x128=self.uses_tile_mma64x128,
        )


def parse_zero_source(source: str, *, filename: str = "<memory>") -> ModuleIR:
    try:
        tree = ast.parse(source, filename=filename, mode="exec", feature_version=(3, 11))
    except SyntaxError as exc:
        raise ZeroError(
            Diagnostic(
                code="Z0001",
                category="syntax",
                message=f"Syntax error: {exc.msg}",
                span=Span(file=filename, line=exc.lineno or 1, col=exc.offset or 1),
            ),
            exit_code=1,
        ) from exc

    consts: dict[str, int] = {}
    kernels: list[KernelIR] = []

    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and isinstance(node.annotation, ast.Name)
                and node.annotation.id == "const"
                and node.value is not None
            ):
                if node.target.id in consts:
                    raise _err("Z0002", f"Duplicate module constant `{node.target.id}`.", node, filename)
                consts[node.target.id] = _eval_const_int(node.value, consts, filename)
                continue
            raise _err("Z0002", "Top-level annotated statements must have the form `NAME: const = <int_expr>`.", node, filename)

        if isinstance(node, ast.FunctionDef):
            lowerer = _KernelLowerer(filename, consts)
            kernels.append(lowerer.lower_kernel(node))
            continue

        raise _err(
            "Z0002",
            f"Unsupported top-level construct `{type(node).__name__}` (only `NAME: const = ...` and `@kernel def ...` are allowed).",
            node,
            filename,
        )

    if not kernels:
        raise ZeroError(
            Diagnostic(
                code="Z0009",
                category="frontend",
                message="Zero module contains no `@kernel` definitions.",
                span=Span(file=filename, line=1, col=1),
            ),
            exit_code=1,
        )

    return ModuleIR(
        source_path=filename,
        source_text=source,
        constants=consts,
        kernels=tuple(kernels),
    )


def parse_zero_file(path: Path) -> ModuleIR:
    if not path.is_file():
        raise ZeroError(
            Diagnostic(
                code="Z0000",
                category="io",
                message=f"Zero source file not found: {path}",
            ),
            exit_code=2,
        )
    return parse_zero_source(path.read_text(encoding="utf-8"), filename=str(path))
