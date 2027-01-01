"""Static multi-target shared-memory (SMEM/LDS) and block occupancy planner for Zero kernels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .frontend import parse_zero_file
from .targets import resolve_targets
from .verify import verify_module


def plan_kernel_occupancy(
    path: Path,
    *,
    target_spec: str = "all",
    max_blocks_per_sm: int = 16,
    max_threads_per_sm: int = 2048,
) -> dict[str, Any]:
    """Compute per-target shared memory utilization and theoretical active-block occupancy."""
    mod = parse_zero_file(path)
    targets = resolve_targets(target_spec)
    res = verify_module(mod, targets)
    rows: list[dict[str, Any]] = []
    for rep in res["reports"]:
        sh = rep["resources"]
        blk_threads = max(1, int(sh["block_threads"]))
        smem_used = int(sh["total_shared_bytes"])
        smem_limit = max(1, int(sh["shared_limit_bytes"]))
        blocks_by_threads = max(1, max_threads_per_sm // blk_threads)
        blocks_by_smem = (smem_limit // smem_used) if smem_used > 0 else max_blocks_per_sm
        active_blocks = max(0, min(max_blocks_per_sm, blocks_by_threads, blocks_by_smem))
        occupancy = min(1.0, (active_blocks * blk_threads) / max_threads_per_sm)
        bottleneck = "shared_memory" if blocks_by_smem < blocks_by_threads else "thread_slots"
        rows.append({
            "kernel": rep["kernel"],
            "target": rep["target"],
            "verified": bool(rep.get("passed", rep.get("status") in {"PASS", "VERIFIED", "OK"})),
            "block_threads": blk_threads,
            "shared_bytes": smem_used,
            "shared_limit_bytes": smem_limit,
            "shared_utilization": round(smem_used / smem_limit, 4),
            "active_blocks_per_sm": active_blocks,
            "theoretical_occupancy": round(occupancy, 4),
            "bottleneck": bottleneck,
        })
    return {
        "source": str(path),
        "all_verified": bool(res["passed"]),
        "plans": rows,
    }
