# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Z3 verification (all 6 targets) and differential accuracy tests for cross_entropy, layernorm, and geglu."""

from __future__ import annotations

import math
import random
from pathlib import Path

from tbench_zero.frontend import parse_zero_file
from tbench_zero.interpreter import simulate_kernel
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

KERNELS_DIR = Path(__file__).resolve().parent.parent / "kernels"


def test_cross_entropy_layernorm_geglu_verify_across_all_six_targets() -> None:
    targets = resolve_targets("all")
    assert len(targets) == 6
    for fname in ("cross_entropy.zero", "layernorm.zero", "geglu.zero"):
        mod = parse_zero_file(KERNELS_DIR / fname)
        res = verify_module(mod, targets)
        assert res["passed"], f"{fname} failed Z3 verification: {res}"
        assert len(res["reports"]) == 6


def test_differential_accuracy_cross_entropy_layernorm_geglu() -> None:
    rng = random.Random(17)
    for subgroup in (32, 64):
        # 1. GeGLU
        geglu_mod = parse_zero_file(KERNELS_DIR / "geglu.zero")
        N_g = 300
        gate = [rng.uniform(-4.0, 4.0) for _ in range(N_g)]
        up = [rng.uniform(-2.0, 2.0) for _ in range(N_g)]
        out = [0.0] * N_g
        simulate_kernel(geglu_mod.kernels[0], {"N": N_g, "gate": gate, "up": up, "out": out}, subgroup_width=subgroup)
        for i in range(N_g):
            ref = (gate[i] / (1.0 + math.exp(-1.702 * gate[i]))) * up[i]
            assert abs(out[i] - ref) < 1e-5

        # 2. LayerNorm
        ln_mod = parse_zero_file(KERNELS_DIR / "layernorm.zero")
        N_ln, D_ln, eps = 2, 256, 1e-5
        x = [rng.uniform(-2.0, 2.0) for _ in range(N_ln * D_ln)]
        w = [rng.uniform(0.5, 1.5) for _ in range(D_ln)]
        bias = [rng.uniform(-0.5, 0.5) for _ in range(D_ln)]
        y = [0.0] * (N_ln * D_ln)
        simulate_kernel(
            ln_mod.kernels[0],
            {"N": N_ln, "D": D_ln, "eps": eps, "x": x, "w": w, "bias": bias, "y": y},
            subgroup_width=subgroup,
        )
        for r in range(N_ln):
            row = x[r * D_ln : (r + 1) * D_ln]
            mu = sum(row) / D_ln
            var = sum((v - mu) ** 2 for v in row) / D_ln
            inv = 1.0 / math.sqrt(var + eps)
            for j in range(D_ln):
                ref = ((row[j] - mu) * inv) * w[j] + bias[j]
                assert abs(y[r * D_ln + j] - ref) < 1e-4

        # 3. Cross-Entropy
        ce_mod = parse_zero_file(KERNELS_DIR / "cross_entropy.zero")
        N_ce, D_ce = 2, 256
        logits = [rng.uniform(-3.0, 3.0) for _ in range(N_ce * D_ce)]
        targets = [0.0] * (N_ce * D_ce)
        targets[0 * D_ce + 7] = 1.0
        targets[1 * D_ce + 131] = 1.0
        loss = [0.0] * N_ce
        simulate_kernel(
            ce_mod.kernels[0],
            {"N": N_ce, "D": D_ce, "logits": logits, "targets": targets, "loss": loss},
            subgroup_width=subgroup,
        )
        for r, tgt_idx in ((0, 7), (1, 131)):
            row = logits[r * D_ce : (r + 1) * D_ce]
            m = max(row)
            lse = m + math.log(sum(math.exp(v - m) for v in row))
            ref_loss = -(row[tgt_idx] - lse)
            assert abs(loss[r] - ref_loss) < 1e-4
