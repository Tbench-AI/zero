# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Verifier-gated AOT tile configuration autotuner (analytical roofline ranking).

Generates candidate `(block_threads, tile_m, tile_n, tile_k, stages)` configs,
filters every candidate strictly against hardware shared-memory, thread-count,
and subgroup-width constraints, and ranks legal tiles by a transparent analytical
roofline proxy (no fabricated GPU timings).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .quant import QUANT_SPECS
from .targets import TargetSpec, resolve_targets

_DTYPE_BYTES_F: dict[str, float] = {
    "f32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    **{k: v.bits_per_weight / 8.0 for k, v in QUANT_SPECS.items()},
}

_DEFAULT_CANDIDATES: tuple[tuple[int, int, int, int, int], ...] = (
    (64, 32, 32, 32, 2),
    (128, 64, 64, 32, 2),
    (128, 64, 128, 32, 2),
    (128, 64, 128, 32, 3),
    (256, 128, 128, 32, 2),
    (256, 128, 128, 32, 3),
    (256, 128, 64, 64, 2),
    (512, 128, 256, 32, 2),
)


@dataclass(frozen=True)
class TileCandidate:
    block_threads: int
    tile_m: int
    tile_n: int
    tile_k: int
    stages: int
    smem_bytes: int
    arith_intensity_flops_per_byte: float
    wave_efficiency: float
    score: float
    legal: bool
    reject_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_threads": self.block_threads,
            "tile_m": self.tile_m,
            "tile_n": self.tile_n,
            "tile_k": self.tile_k,
            "stages": self.stages,
            "smem_bytes": self.smem_bytes,
            "arith_intensity_flops_per_byte": round(self.arith_intensity_flops_per_byte, 3),
            "wave_efficiency": round(self.wave_efficiency, 4),
            "score": round(self.score, 4),
            "legal": self.legal,
            "reject_reason": self.reject_reason,
        }


def autotune_tiles(
    target: str | TargetSpec,
    *,
    m: int,
    n: int,
    k: int,
    dtype: str = "bf16",
    candidates: tuple[tuple[int, int, int, int, int], ...] = _DEFAULT_CANDIDATES,
) -> dict[str, Any]:
    """Filter and rank candidate tiles using hardware budget checks and analytical intensity."""
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"GEMM dimensions must be > 0, got ({m}, {n}, {k}).")
    dt = dtype.strip().lower()
    if dt not in _DTYPE_BYTES_F:
        known = ", ".join(_DTYPE_BYTES_F.keys())
        raise ValueError(f"Unsupported dtype `{dtype}`. Supported: {known}.")
    tspec = target if isinstance(target, TargetSpec) else resolve_targets(target)[0]
    elem_bytes = _DTYPE_BYTES_F[dt]

    results: list[TileCandidate] = []
    for bt, tm, tn, tk, st in candidates:
        smem_bytes = int(round((tm * tk + tk * tn) * elem_bytes * st))
        if bt > tspec.max_threads_per_block:
            results.append(TileCandidate(bt, tm, tn, tk, st, smem_bytes, 0.0, 0.0, 0.0, False, "exceeds max_threads_per_block"))
            continue
        if bt % tspec.subgroup_width != 0:
            results.append(TileCandidate(bt, tm, tn, tk, st, smem_bytes, 0.0, 0.0, 0.0, False, "not divisible by subgroup_width"))
            continue
        if smem_bytes > tspec.static_shared_limit:
            results.append(TileCandidate(bt, tm, tn, tk, st, smem_bytes, 0.0, 0.0, 0.0, False, f"smem {smem_bytes}B > {tspec.static_shared_limit}B"))
            continue
        if k % tk != 0:
            results.append(TileCandidate(bt, tm, tn, tk, st, smem_bytes, 0.0, 0.0, 0.0, False, f"K={k} not divisible by tile_k={tk}"))
            continue

        # 2*tm*tn*tk FLOPs over (tm*tk + tk*tn)*elem_bytes bytes loaded
        bytes_tile = max(1.0, (tm * tk + tk * tn) * elem_bytes)
        ai = (2.0 * tm * tn * tk) / bytes_tile
        tiles_m = (m + tm - 1) // tm
        tiles_n = (n + tn - 1) // tn
        wave_eff = (m * n) / max(1.0, tiles_m * tm * tiles_n * tn)
        stage_bonus = 1.0 + 0.08 * (st - 2)
        score = ai * wave_eff * stage_bonus
        results.append(TileCandidate(bt, tm, tn, tk, st, smem_bytes, ai, wave_eff, score, True))

    legal = sorted((r for r in results if r.legal), key=lambda r: (-r.score, r.smem_bytes, r.block_threads))
    rejected = [r for r in results if not r.legal]
    return {
        "target": tspec.id,
        "dtype": dt,
        "shape": {"M": m, "N": n, "K": k},
        "ranking_method": "analytical_roofline_proxy",
        "best": legal[0].to_dict() if legal else None,
        "legal_candidates": [r.to_dict() for r in legal],
        "rejected_candidates": [r.to_dict() for r in rejected],
    }
