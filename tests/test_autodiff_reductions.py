# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Z3 verification and finite-difference parity tests for reduction backward synthesis (`zero grad`)."""

from __future__ import annotations

import math
import random
from pathlib import Path

from tbench_zero.autodiff import synthesize_backward_kernel
from tbench_zero.frontend import parse_zero_file, parse_zero_source
from tbench_zero.interpreter import simulate_kernel
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

ROOT = Path(__file__).resolve().parents[1]


def test_reduction_backward_kernels_verify_across_all_six_targets() -> None:
    targets = resolve_targets("all")
    for fname in ("softmax.zero", "log_softmax.zero", "add_rms.zero", "flash_attn_v2.zero"):
        fwd = parse_zero_file(ROOT / "kernels" / fname)
        bwd_src = synthesize_backward_kernel(fwd.kernels[0], grad_bound=16.0)
        bwd_mod = parse_zero_source(bwd_src, filename=f"{fname}.bwd.zero")
        res = verify_module(bwd_mod, targets)
        assert res["passed"] is True, f"{fname} backward failed Z3 verification: {res}"
        assert len(res["reports"]) == 6


def test_softmax_and_log_softmax_backward_finite_difference_parity() -> None:
    rng = random.Random(8)
    N, D = 1, 256
    eps_fd = 1e-3

    for fname, in_name, out_name in (
        ("softmax.zero", "x", "y"),
        ("log_softmax.zero", "logits", "out"),
    ):
        fwd_mod = parse_zero_file(ROOT / "kernels" / fname)
        bwd_src = synthesize_backward_kernel(fwd_mod.kernels[0], grad_bound=16.0)
        bwd_mod = parse_zero_source(bwd_src, filename=f"{fname}.bwd.zero")

        x = [rng.uniform(-2.0, 2.0) for _ in range(N * D)]
        dy = [rng.uniform(-1.0, 1.0) for _ in range(N * D)]
        dx = [0.0] * (N * D)
        simulate_kernel(
            bwd_mod.kernels[0],
            {"N": N, "D": D, in_name: x, f"d_{out_name}": dy, f"d_{in_name}": dx},
            subgroup_width=32,
        )

        # Check central finite differences on 6 representative indices
        for idx in (0, 17, 63, 128, 200, 255):
            xp = list(x)
            xm = list(x)
            xp[idx] += eps_fd
            xm[idx] -= eps_fd
            yp, ym = [0.0] * D, [0.0] * D
            simulate_kernel(fwd_mod.kernels[0], {"N": N, "D": D, in_name: xp, out_name: yp}, subgroup_width=32)
            simulate_kernel(fwd_mod.kernels[0], {"N": N, "D": D, in_name: xm, out_name: ym}, subgroup_width=32)
            fd = sum(dy[j] * (yp[j] - ym[j]) for j in range(D)) / (2.0 * eps_fd)
            assert math.isclose(dx[idx], fd, rel_tol=2e-2, abs_tol=2e-3), f"{fname}[{idx}]: got={dx[idx]} fd={fd}"


def test_straight_line_block_sum_adjoint_verifies() -> None:
    src = """
T: const = 64

@kernel(grid=(N,), block=(T,))
def sum_scale(
    N: dim,
    x: In[f32, N, T],
    y: Out[f32, N, T],
):
    requires(N > 0 and N <= 1024)
    requires(bounded(x, 8.0))
    r = bid(0)
    t = tid(0)
    v = x[r, t]
    s = block_sum(v)
    y[r, t] = v + s * 0.1
"""
    fwd = parse_zero_source(src, filename="sum_scale.zero")
    bwd_src = synthesize_backward_kernel(fwd.kernels[0], grad_bound=8.0)
    bwd = parse_zero_source(bwd_src, filename="sum_scale_bwd.zero")
    res = verify_module(bwd, resolve_targets("all"))
    assert res["passed"] is True, res
