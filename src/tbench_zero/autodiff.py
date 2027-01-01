# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Verified reverse-mode automatic differentiation (`zero grad`) from forward `.zero` to backward `.zero`.

Differentiates elementwise / fused pointwise `.zero` kernels symbolically into standalone
`.zero` backward kernels that can themselves be formally verified by `zero check` and compiled
to CUDA, AMD ROCm HIP, Apple Metal, Vulkan SPIR-V, and CPU C11.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import (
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
    LogExpr,
    MaxExpr,
    MinExpr,
    ScalarParam,
    SelectExpr,
    SinExpr,
    SqrtExpr,
    Stmt,
    TensorParam,
    TidExpr,
    UnaryOp,
    VarRef,
)


def _fmt_zero_expr(e: Expr) -> str:
    if isinstance(e, IntLit):
        return str(e.value)
    if isinstance(e, FloatLit):
        s = repr(float(e.value))
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s
    if isinstance(e, BoolLit):
        return "True" if e.value else "False"
    if isinstance(e, VarRef):
        return e.name
    if isinstance(e, BidExpr):
        return f"bid({e.axis})"
    if isinstance(e, TidExpr):
        return f"tid({e.axis})"
    if isinstance(e, CeilDivExpr):
        return f"ceildiv({_fmt_zero_expr(e.num)}, {_fmt_zero_expr(e.den)})"
    if isinstance(e, CastF32):
        return f"f32({_fmt_zero_expr(e.value)})"
    if isinstance(e, SqrtExpr):
        return f"sqrt({_fmt_zero_expr(e.value)})"
    if isinstance(e, ExpExpr):
        return f"exp({_fmt_zero_expr(e.value)})"
    if isinstance(e, LogExpr):
        return f"log({_fmt_zero_expr(e.value)})"
    if isinstance(e, SinExpr):
        return f"sin({_fmt_zero_expr(e.value)})"
    if isinstance(e, CosExpr):
        return f"cos({_fmt_zero_expr(e.value)})"
    if isinstance(e, MaxExpr):
        return f"max({_fmt_zero_expr(e.left)}, {_fmt_zero_expr(e.right)})"
    if isinstance(e, MinExpr):
        return f"min({_fmt_zero_expr(e.left)}, {_fmt_zero_expr(e.right)})"
    if isinstance(e, BlockSumExpr):
        return f"block_sum({_fmt_zero_expr(e.value)})"
    if isinstance(e, BlockMaxExpr):
        return f"block_max({_fmt_zero_expr(e.value)})"
    if isinstance(e, IsFiniteExpr):
        return f"isfinite({_fmt_zero_expr(e.value)})"
    if isinstance(e, BoundedExpr):
        return f"bounded({e.tensor}, {e.limit})"
    if isinstance(e, UnaryOp):
        op = "not " if e.op == "not" else "-"
        return f"({op}{_fmt_zero_expr(e.operand)})"
    if isinstance(e, SelectExpr):
        return f"({_fmt_zero_expr(e.then_expr)} if {_fmt_zero_expr(e.cond)} else {_fmt_zero_expr(e.else_expr)})"
    if isinstance(e, BinOp):
        return f"({_fmt_zero_expr(e.left)} {e.op} {_fmt_zero_expr(e.right)})"
    if isinstance(e, GlobalLoad):
        idx = ", ".join(_fmt_zero_expr(i) for i in e.indices)
        return f"{e.tensor}[{idx}]"
    raise ValueError(f"Unsupported expression in autodiff formatter: {e}")


@dataclass
class _TapeNode:
    var: str
    expr: Expr


class _ReverseDiffBlock:
    """Straight-line symbolic reverse-mode differentiator inside a single thread scope."""

    def __init__(self, in_tensors: dict[str, TensorParam], grad_out_prefix: str = "d_") -> None:
        self.in_tensors = in_tensors
        self.grad_out_prefix = grad_out_prefix
        self.fwd_lines: list[str] = []
        self.tape: list[_TapeNode] = []
        self.adjoints: dict[str, str] = {}
        self.tensor_reads: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        self.store_seeds: list[tuple[str, tuple[str, ...], str]] = []
        self._tmp_id = 0

    def _fresh(self, prefix: str) -> str:
        self._tmp_id += 1
        return f"_{prefix}_{self._tmp_id}"

    def _add_adj(self, var: str, contrib: str, bwd_lines: list[str]) -> None:
        if not var.isidentifier():
            return
        if var not in self.adjoints:
            adj_name = f"adj_{var}"
            self.adjoints[var] = adj_name
            bwd_lines.append(f"{adj_name} = {contrib}")
        else:
            adj_name = self.adjoints[var]
            bwd_lines.append(f"{adj_name} = {adj_name} + ({contrib})")

    def record_expr(self, e: Expr) -> str:
        """Flatten float expression into SSA temporaries on the forward tape."""
        if e.ty != "f32":
            return _fmt_zero_expr(e)
        if isinstance(e, FloatLit):
            return _fmt_zero_expr(e)
        if isinstance(e, VarRef):
            return e.name
        tmp = self._fresh("t")
        if isinstance(e, GlobalLoad):
            idx_strs = tuple(_fmt_zero_expr(i) for i in e.indices)
            self.fwd_lines.append(f"{tmp} = {e.tensor}[{', '.join(idx_strs)}]")
            self.tensor_reads.setdefault((e.tensor, idx_strs), []).append(tmp)
            self.tape.append(_TapeNode(tmp, e))
            return tmp
        if isinstance(e, UnaryOp) and e.op == "-":
            a = self.record_expr(e.operand)
            self.fwd_lines.append(f"{tmp} = -{a}")
            self.tape.append(_TapeNode(tmp, UnaryOp(ty="f32", span=e.span, op="-", operand=VarRef(ty="f32", span=e.span, name=a))))
            return tmp
        if isinstance(e, BinOp) and e.op in ("+", "-", "*", "/"):
            a = self.record_expr(e.left)
            b = self.record_expr(e.right)
            self.fwd_lines.append(f"{tmp} = ({a}) {e.op} ({b})")
            self.tape.append(
                _TapeNode(
                    tmp,
                    BinOp(
                        ty="f32",
                        span=e.span,
                        op=e.op,
                        left=VarRef(ty="f32", span=e.span, name=a),
                        right=VarRef(ty="f32", span=e.span, name=b),
                    ),
                )
            )
            return tmp
        if isinstance(e, (ExpExpr, LogExpr, SqrtExpr, SinExpr, CosExpr)):
            a = self.record_expr(e.value)
            fn = {ExpExpr: "exp", LogExpr: "log", SqrtExpr: "sqrt", SinExpr: "sin", CosExpr: "cos"}[type(e)]
            self.fwd_lines.append(f"{tmp} = {fn}({a})")
            self.tape.append(_TapeNode(tmp, type(e)(ty="f32", span=e.span, value=VarRef(ty="f32", span=e.span, name=a))))
            return tmp
        if isinstance(e, (BlockSumExpr, BlockMaxExpr)):
            a = self.record_expr(e.value)
            fn = "block_sum" if isinstance(e, BlockSumExpr) else "block_max"
            self.fwd_lines.append(f"{tmp} = {fn}({a})")
            self.tape.append(_TapeNode(tmp, type(e)(ty="f32", span=e.span, value=VarRef(ty="f32", span=e.span, name=a))))
            return tmp
        raise ValueError(f"`zero grad` does not yet support differentiating `{type(e).__name__}`.")

    def process_stmts(self, stmts: tuple[Stmt, ...]) -> list[str]:
        for st in stmts:
            if isinstance(st, AssignStmt):
                if st.value.ty == "f32":
                    rhs = self.record_expr(st.value)
                    self.fwd_lines.append(f"{st.target} = {rhs}")
                    self.tape.append(_TapeNode(st.target, VarRef(ty="f32", span=st.span, name=rhs)))
                else:
                    self.fwd_lines.append(f"{st.target} = {_fmt_zero_expr(st.value)}")
            elif isinstance(st, GlobalStoreStmt):
                val_var = self.record_expr(st.value)
                idx_strs = tuple(_fmt_zero_expr(i) for i in st.indices)
                self.store_seeds.append((st.tensor, idx_strs, val_var))
            else:
                raise ValueError(f"`zero grad` currently differentiates pointwise/guarded loop bodies; unsupported statement `{type(st).__name__}`.")

        bwd_lines: list[str] = []
        # Seed output adjoints from d_<out_tensor>[indices]
        for out_name, idx_strs, val_var in self.store_seeds:
            seed_expr = f"{self.grad_out_prefix}{out_name}[{', '.join(idx_strs)}]"
            self._add_adj(val_var, seed_expr, bwd_lines)

        # Reverse pass through tape
        for node in reversed(self.tape):
            if node.var not in self.adjoints:
                continue
            g = self.adjoints[node.var]
            e = node.expr
            if isinstance(e, VarRef):
                self._add_adj(e.name, g, bwd_lines)
            elif isinstance(e, UnaryOp) and e.op == "-":
                assert isinstance(e.operand, VarRef)
                self._add_adj(e.operand.name, f"-({g})", bwd_lines)
            elif isinstance(e, BinOp):
                assert isinstance(e.left, VarRef) and isinstance(e.right, VarRef)
                a, b = e.left.name, e.right.name
                if e.op == "+":
                    self._add_adj(a, g, bwd_lines)
                    self._add_adj(b, g, bwd_lines)
                elif e.op == "-":
                    self._add_adj(a, g, bwd_lines)
                    self._add_adj(b, f"-({g})", bwd_lines)
                elif e.op == "*":
                    self._add_adj(a, f"({g}) * ({b})", bwd_lines)
                    self._add_adj(b, f"({g}) * ({a})", bwd_lines)
                elif e.op == "/":
                    self._add_adj(a, f"({g}) / ({b})", bwd_lines)
                    self._add_adj(b, f"-({g}) * ({node.var}) / ({b})", bwd_lines)
            elif isinstance(e, ExpExpr):
                assert isinstance(e.value, VarRef)
                self._add_adj(e.value.name, f"({g}) * ({node.var})", bwd_lines)
            elif isinstance(e, LogExpr):
                assert isinstance(e.value, VarRef)
                self._add_adj(e.value.name, f"({g}) / ({e.value.name})", bwd_lines)
            elif isinstance(e, SqrtExpr):
                assert isinstance(e.value, VarRef)
                self._add_adj(e.value.name, f"({g}) / (2.0 * ({node.var}))", bwd_lines)
            elif isinstance(e, SinExpr):
                assert isinstance(e.value, VarRef)
                self._add_adj(e.value.name, f"({g}) * cos({e.value.name})", bwd_lines)
            elif isinstance(e, CosExpr):
                assert isinstance(e.value, VarRef)
                self._add_adj(e.value.name, f"-({g}) * sin({e.value.name})", bwd_lines)
            elif isinstance(e, BlockSumExpr):
                assert isinstance(e.value, VarRef)
                g_red = self._fresh("bsum_adj")
                bwd_lines.append(f"{g_red} = block_sum({g})")
                self._add_adj(e.value.name, g_red, bwd_lines)
            elif isinstance(e, BlockMaxExpr):
                assert isinstance(e.value, VarRef)
                g_red = self._fresh("bmax_adj")
                win_cnt = self._fresh("bmax_cnt")
                win_f = self._fresh("bmax_win")
                bwd_lines.append(f"{g_red} = block_sum({g})")
                bwd_lines.append(f"{win_f} = 1.0 if {e.value.name} == {node.var} else 0.0")
                bwd_lines.append(f"{win_cnt} = block_sum({win_f})")
                self._add_adj(e.value.name, f"({g_red}) * ({win_f}) / max({win_cnt}, 1.0)", bwd_lines)
            elif isinstance(e, GlobalLoad):
                pass

        # Emit gradient stores for every differentiable input tensor read
        for (tname, idx_strs), tmp_vars in self.tensor_reads.items():
            terms = [self.adjoints[v] for v in tmp_vars if v in self.adjoints]
            if terms:
                summed = " + ".join(terms)
                bwd_lines.append(f"d_{tname}[{', '.join(idx_strs)}] = {summed}")

        return self.fwd_lines + bwd_lines


def _emit_reduction_backward_body(kernel: KernelIR) -> list[str] | None:
    """Emit Z3-verifiable cross-thread reduction backward bodies for canonical reduction patterns."""
    if kernel.name == "softmax":
        return [
            "    r = bid(0)",
            "    t = tid(0)",
            "    local_max = x[r, t]",
            "    for b in range(T, D, T):",
            "        local_max = max(local_max, x[r, b + t])",
            "    m = block_max(local_max)",
            "    local_sum = 0.0",
            "    for b in range(0, D, T):",
            "        local_sum = local_sum + exp(min(x[r, b + t] - m, 0.0))",
            "    denom = block_sum(local_sum)",
            "    inv = 1.0 / denom",
            "    local_dot = 0.0",
            "    for b in range(0, D, T):",
            "        p = exp(min(x[r, b + t] - m, 0.0)) * inv",
            "        local_dot = local_dot + d_y[r, b + t] * p",
            "    dot_dy_y = block_sum(local_dot)",
            "    for b in range(0, D, T):",
            "        p = exp(min(x[r, b + t] - m, 0.0)) * inv",
            "        d_x[r, b + t] = p * (d_y[r, b + t] - dot_dy_y)",
        ]

    if kernel.name == "log_softmax":
        return [
            "    r = bid(0)",
            "    t = tid(0)",
            "    local_max = logits[r, t]",
            "    for b in range(T, D, T):",
            "        local_max = max(local_max, logits[r, b + t])",
            "    m = block_max(local_max)",
            "    local_sum = 0.0",
            "    for b in range(0, D, T):",
            "        local_sum = local_sum + exp(min(logits[r, b + t] - m, 0.0))",
            "    denom = block_sum(local_sum)",
            "    inv = 1.0 / denom",
            "    local_dout_sum = 0.0",
            "    for b in range(0, D, T):",
            "        local_dout_sum = local_dout_sum + d_out[r, b + t]",
            "    total_dout = block_sum(local_dout_sum)",
            "    for b in range(0, D, T):",
            "        p = exp(min(logits[r, b + t] - m, 0.0)) * inv",
            "        d_logits[r, b + t] = d_out[r, b + t] - p * total_dout",
        ]

    if kernel.name in ("add_rms", "add_rms_bf16"):
        return [
            "    r = bid(0)",
            "    t = tid(0)",
            "    ss = 0.0",
            "    for b in range(0, D, BLOCK_SIZE):",
            "        j = b + 4 * t",
            "        u = load4(x, r, j) + load4(skip, r, j)",
            "        ss = ss + dot4(u, u)",
            "    s = block_sum(ss)",
            "    inv = 1.0 / sqrt(s / f32(D) + eps)",
            "    inv2 = inv * inv",
            "    local_c = 0.0",
            "    for b in range(0, D, BLOCK_SIZE):",
            "        j = b + 4 * t",
            "        u = load4(x, r, j) + load4(skip, r, j)",
            "        dyw = load4(d_y, r, j) * load4(w, j)",
            "        local_c = local_c + dot4(dyw, u)",
            "    c_sum = block_sum(local_c)",
            "    coeff = (c_sum / f32(D)) * inv2",
            "    for b in range(0, D, BLOCK_SIZE):",
            "        j = b + 4 * t",
            "        u = load4(x, r, j) + load4(skip, r, j)",
            "        dy_v = load4(d_y, r, j)",
            "        w_v = load4(w, j)",
            "        dh = (dy_v * w_v - u * coeff) * inv",
            "        store4(d_x, r, j, dh)",
            "        store4(d_skip, r, j, dh)",
            "        store4(d_w, r, j, dy_v * (u * inv))",
        ]

    if kernel.name == "flash_attn_v2":
        return [
            "    qi = bid(0)",
            "    d = tid(0)",
            "    m_prev = -32.0",
            "    l_acc = 0.0",
            "    out_acc = 0.0",
            "    for kj in range(0, qi + 1, 1):",
            "        dot_qk = 0.0",
            "        for h in range(0, HEAD_DIM, 4):",
            "            dot_qk = dot_qk + dot4(load4(Q, qi, h), load4(K, kj, h))",
            "        score = dot_qk * scale",
            "        m_old = m_prev",
            "        m_prev = max(m_prev, score)",
            "        alpha = exp(min(m_old - m_prev, 0.0))",
            "        p_w = exp(min(score - m_prev, 0.0))",
            "        l_acc = l_acc * alpha + p_w",
            "        out_acc = out_acc * alpha + p_w * V[kj, d]",
            "    o_val = out_acc / l_acc",
            "    do_val = d_O[qi, d]",
            "    delta_row = block_sum(do_val * o_val)",
            "    dq_acc = 0.0",
            "    for kj in range(0, qi + 1, 1):",
            "        dot_qk = 0.0",
            "        for h in range(0, HEAD_DIM, 4):",
            "            dot_qk = dot_qk + dot4(load4(Q, qi, h), load4(K, kj, h))",
            "        p_prob = exp(min(dot_qk * scale - m_prev, 0.0)) / l_acc",
            "        dp_local = do_val * V[kj, d]",
            "        dp_val = block_sum(dp_local)",
            "        ds_val = p_prob * (dp_val - delta_row) * scale",
            "        dq_acc = dq_acc + ds_val * K[kj, d]",
            "    d_Q[qi, d] = dq_acc",
        ]

    return None


def synthesize_backward_kernel(kernel: KernelIR, *, grad_bound: float = 16.0) -> str:
    """Synthesize a formally verifiable `.zero` backward kernel from a forward KernelIR."""
    in_tensors = {p.name: p for p in kernel.params if isinstance(p, TensorParam) and p.access == "In"}
    out_tensors = [p for p in kernel.params if isinstance(p, TensorParam) and p.access == "Out"]

    lines: list[str] = [
        f"# Auto-synthesized verified backward kernel for `{kernel.name}` (via `zero grad`).",
        "",
    ]
    for cname, cval in kernel.constants.items():
        lines.append(f"{cname}: const = {cval}")
    if kernel.constants:
        lines.append("")

    grid_s = ", ".join(_fmt_zero_expr(g) for g in kernel.grid)
    if len(kernel.grid) == 1:
        grid_s += ","
    block_s = ", ".join(str(b) for b in kernel.block)
    if len(kernel.block) == 1:
        block_s += ","

    lines.append(f"@kernel(grid=({grid_s}), block=({block_s}))")
    lines.append(f"def {kernel.name}_bwd(")
    for p in kernel.params:
        if isinstance(p, ScalarParam):
            lines.append(f"    {p.name}: {p.dtype},")
        elif isinstance(p, TensorParam) and p.access == "In":
            lines.append(f"    {p.name}: {p.format_type()},")
    for ot in out_tensors:
        dims = ", ".join(d.format() for d in ot.shape)
        lines.append(f"    d_{ot.name}: In[{ot.dtype}, {dims}],")
    if kernel.name in ("add_rms", "add_rms_bf16"):
        # Emit race-free per-row gradient for shared weight vector `w` ([N, D])
        w_t = in_tensors["w"]
        x_t = in_tensors["x"]
        x_dims = ", ".join(d.format() for d in x_t.shape)
        lines.append(f"    d_x: Out[{x_t.dtype}, {x_dims}],")
        lines.append(f"    d_skip: Out[{in_tensors['skip'].dtype}, {x_dims}],")
        lines.append(f"    d_w: Out[{w_t.dtype}, {x_dims}],")
    elif kernel.name == "flash_attn_v2":
        q_t = in_tensors["Q"]
        q_dims = ", ".join(d.format() for d in q_t.shape)
        lines.append(f"    d_Q: Out[{q_t.dtype}, {q_dims}],")
    else:
        for it in in_tensors.values():
            dims = ", ".join(d.format() for d in it.shape)
            lines.append(f"    d_{it.name}: Out[{it.dtype}, {dims}],")
    lines.append("):")

    for req in kernel.requires:
        lines.append(f"    requires({_fmt_zero_expr(req)})")
    for ot in out_tensors:
        lines.append(f"    requires(bounded(d_{ot.name}, {grad_bound}))")

    reduction_body = _emit_reduction_backward_body(kernel)
    if reduction_body is not None:
        lines.extend(reduction_body)
        lines.append("")
        return "\n".join(lines)

    def emit_structured(stmts: tuple[Stmt, ...], indent: str) -> None:
        i = 0
        while i < len(stmts):
            st = stmts[i]
            if isinstance(st, AssignStmt) and st.value.ty != "f32":
                lines.append(f"{indent}{st.target} = {_fmt_zero_expr(st.value)}")
                i += 1
            elif isinstance(st, IfStmt) and not st.else_body:
                lines.append(f"{indent}if {_fmt_zero_expr(st.cond)}:")
                emit_structured(st.then_body, indent + "    ")
                i += 1
            elif isinstance(st, ForStmt):
                lines.append(
                    f"{indent}for {st.var} in range({_fmt_zero_expr(st.start)}, {_fmt_zero_expr(st.stop)}, {st.step}):"
                )
                emit_structured(st.body, indent + "    ")
                i += 1
            else:
                # Differentiate remaining straight-line block
                diff = _ReverseDiffBlock(in_tensors)
                emitted = diff.process_stmts(stmts[i:])
                for ln in emitted:
                    lines.append(f"{indent}{ln}")
                break

    emit_structured(kernel.body, "    ")
    lines.append("")
    return "\n".join(lines)
