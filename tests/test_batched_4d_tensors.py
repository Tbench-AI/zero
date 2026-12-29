# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Tests for first-class 3D/4D batched tensor views ([B, H, S, D]), Z3 stride overflow proofs, and 6-target codegen."""

from __future__ import annotations

import math
import random
from pathlib import Path

from tbench_zero.codegen import emit_c11_source, emit_gpu_source, emit_metal_source, emit_vulkan_source
from tbench_zero.frontend import parse_zero_file, parse_zero_source
from tbench_zero.interpreter import simulate_kernel
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

ROOT = Path(__file__).resolve().parents[1]


def test_flash_attn_batched_4d_verifies_and_emits_all_six_targets() -> None:
    mod = parse_zero_file(ROOT / "examples" / "flash_attn_batched.zero")
    targets = resolve_targets("all")
    res = verify_module(mod, targets)
    assert res["passed"] is True, res
    assert len(res["reports"]) == 6

    k = mod.kernels[0]
    for rep, t in zip(res["reports"], targets, strict=True):
        if t.backend == "cpu":
            src = emit_c11_source(k, t, verify_report=rep)
        elif t.backend in ("cuda", "hip"):
            src = emit_gpu_source(k, t, verify_report=rep)
        elif t.backend == "metal":
            src = emit_metal_source(k, t, verify_report=rep)
        else:
            src = emit_vulkan_source(k, t, verify_report=rep)
        assert k.name in src


def test_flash_attn_batched_4d_differential_parity() -> None:
    mod = parse_zero_file(ROOT / "examples" / "flash_attn_batched.zero")
    k = mod.kernels[0]
    rng = random.Random(24)
    B, H, S, D = 2, 2, 4, 64
    scale = 1.0 / math.sqrt(D)
    n = B * H * S * D
    Q = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    K = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    V = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    O = [0.0] * n
    simulate_kernel(k, {"B": B, "H": H, "S": S, "scale": scale, "Q": Q, "K": K, "V": V, "O": O}, subgroup_width=32)

    ref = [0.0] * n
    for b in range(B):
        for h in range(H):
            base = (b * H + h) * S * D
            for qi in range(S):
                scores = [
                    sum(Q[base + qi * D + d] * K[base + kj * D + d] for d in range(D)) * scale
                    for kj in range(qi + 1)
                ]
                m = max(scores)
                ws = [math.exp(sc - m) for sc in scores]
                denom = sum(ws)
                for d in range(D):
                    ref[base + qi * D + d] = sum(ws[kj] * V[base + kj * D + d] for kj in range(qi + 1)) / denom
    err = max(abs(a - b) for a, b in zip(O, ref, strict=True))
    assert err < 1e-5, f"max_abs_err={err}"


def test_4d_unbounded_stride_triggers_z1002_overflow_and_bf16_bounded_passes() -> None:
    unsafe_src = """
T: const = 64

@kernel(grid=(B, S), block=(T,))
def unsafe_4d_stride(
    B: dim,
    H: dim,
    S: dim,
    X: In[f32, B, H, S, T],
    Y: Out[bf16, B, H, S, T],
):
    requires(B > 0 and H > 0 and S > 0)
    b = bid(0)
    s = bid(1)
    d = tid(0)
    Y[b, 0, s, d] = X[b, 0, s, d]
"""
    unsafe_mod = parse_zero_source(unsafe_src, filename="unsafe_4d_stride.zero")
    unsafe_res = verify_module(unsafe_mod, resolve_targets("cpu:c11"))
    assert unsafe_res["passed"] is False
    codes = {d["code"] for rep in unsafe_res["reports"] for d in rep.get("diagnostics", [])}
    assert "Z1002" in codes

    safe_src = unsafe_src.replace(
        "requires(B > 0 and H > 0 and S > 0)",
        "requires(B > 0 and B <= 128 and H > 0 and H <= 64 and S > 0 and S <= 4096)",
    )
    safe_mod = parse_zero_source(safe_src, filename="safe_4d_bf16.zero")
    safe_res = verify_module(safe_mod, resolve_targets("all"))
    assert safe_res["passed"] is True, safe_res
