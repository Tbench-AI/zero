# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Machine-verifiable Z3 proof certificate summary & multi-target SMEM reporter (`zero report`)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from . import __version__
from .frontend import parse_zero_file
from .targets import resolve_targets
from .verify import verify_module


def build_proof_certificate_report(
    source_path: Path,
    *,
    target_spec: str = "all",
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    """Verify a `.zero` file across targets and assemble a SHA-256 bound proof certificate summary."""
    raw_bytes = source_path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
    mod = parse_zero_file(source_path)
    targets = resolve_targets(target_spec)
    res = verify_module(mod, targets, timeout_ms=timeout_ms)

    rows: list[dict[str, Any]] = []
    for rep in res["reports"]:
        rows.append(
            {
                "kernel": rep["kernel"],
                "target": rep["target"],
                "status": rep["status"],
                "passed": bool(rep["passed"]),
                "block_threads": rep.get("block_threads"),
                "subgroup_width": rep.get("subgroup_width"),
                "smem_bytes": rep.get("smem_bytes", 0),
                "smem_limit_bytes": rep.get("smem_limit_bytes", 0),
                "obligations": rep.get("obligations", {}),
                "diagnostics_count": len(rep.get("diagnostics") or []),
            }
        )

    return {
        "schema": "zero.proof_report/1",
        "compiler_version": __version__,
        "source_file": source_path.name,
        "source_sha256": source_sha256,
        "passed": bool(res["passed"]),
        "targets_verified": len(rows),
        "reports": rows,
    }


def render_proof_report_markdown(report: dict[str, Any]) -> str:
    """Render a Z3 proof certificate summary as a GitHub-Flavored Markdown report."""
    verdict = "VERIFIED" if report["passed"] else "FAILED"
    lines = [
        f"### Tbench Zero Proof Certificate: `{report['source_file']}` (`{verdict}`)",
        "",
        f"- **Compiler**: `tbench-zero {report['compiler_version']}`",
        f"- **Source SHA-256**: `{report['source_sha256']}`",
        "",
        "| Kernel | Target | Status | Block / Subgroup | Static SMEM / Limit | Diagnostics |",
        "| :--- | :--- | :---: | :---: | ---: | ---: |",
    ]
    for r in report["reports"]:
        lines.append(
            f"| `{r['kernel']}` | `{r['target']}` | **{r['status']}** | "
            f"`{r['block_threads']}` / `{r['subgroup_width']}` | "
            f"{r['smem_bytes']} / {r['smem_limit_bytes']} B | {r['diagnostics_count']} |"
        )
    return "\n".join(lines) + "\n"
