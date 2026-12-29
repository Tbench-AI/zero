# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""CI performance gate: parse NVIDIA `ptxas -v` and AMD `hipcc`/AMDGPU kernel resource logs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

_PTXAS_ENTRY_RE = re.compile(
    r"ptxas info\s*:\s*Compiling entry function\s+'([^']+)'\s+for\s+'([^']+)'"
)
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_REGS_RE = re.compile(
    r"Used\s+(\d+)\s+registers(?:,\s*(\d+)\s+bytes\s+smem)?(?:,\s*(\d+)\s+bytes\s+cmem\[\d+\])?"
)

# AMDGPU assembly metadata (.amdhsa_kernel / YAML metadata or -Rpass-analysis=kernel-resource-usage)
_AMDGPU_YAML_NAME_RE = re.compile(r"^\s*-\s*\.name\s*:\s*['\"]?([^\s'\"]+)['\"]?")
_AMDGPU_YAML_VGPR_RE = re.compile(r"^\s*\.vgpr_count\s*:\s*(\d+)")
_AMDGPU_YAML_SGPR_RE = re.compile(r"^\s*\.sgpr_count\s*:\s*(\d+)")
_AMDGPU_YAML_LDS_RE = re.compile(r"^\s*\.group_segment_fixed_size\s*:\s*(\d+)")
_AMDGPU_YAML_SCRATCH_RE = re.compile(r"^\s*\.private_segment_fixed_size\s*:\s*(\d+)")
_AMDGPU_YAML_SPILL_VGPR_RE = re.compile(r"^\s*\.vgpr_spill_count\s*:\s*(\d+)")
_AMDGPU_YAML_SPILL_SGPR_RE = re.compile(r"^\s*\.sgpr_spill_count\s*:\s*(\d+)")
_AMDGPU_RPASS_RE = re.compile(
    r"kernel\s+'?([A-Za-z0-9_]+)'?.*?(?:vgpr|VGPR)s?\s*[:=]\s*(\d+).*?"
    r"(?:sgpr|SGPR)s?\s*[:=]\s*(\d+).*?(?:lds|LDS|smem)\s*[:=]\s*(\d+)"
    r"(?:.*?(?:scratch|spill)\s*[:=]\s*(\d+))?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class KernelResourceStats:
    backend: str  # "ptxas" | "amdgpu"
    kernel: str
    arch: str
    registers: int
    sgprs: int = 0
    smem_bytes: int = 0
    cmem_bytes: int = 0
    stack_frame_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0

    @property
    def total_spill_bytes(self) -> int:
        return self.spill_stores + self.spill_loads

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "total_spill_bytes": self.total_spill_bytes}


def parse_ptxas_verbose(log_text: str) -> list[KernelResourceStats]:
    """Parse `nvcc -Xptxas -v` / `ptxas --verbose` compiler output into per-kernel resource stats."""
    results: list[KernelResourceStats] = []
    cur_kernel = ""
    cur_arch = ""
    cur_stack = 0
    cur_spill_s = 0
    cur_spill_l = 0

    for line in log_text.splitlines():
        m_entry = _PTXAS_ENTRY_RE.search(line)
        if m_entry:
            cur_kernel = m_entry.group(1)
            cur_arch = m_entry.group(2)
            cur_stack = 0
            cur_spill_s = 0
            cur_spill_l = 0
            continue

        m_spill = _PTXAS_SPILL_RE.search(line)
        if m_spill and cur_kernel:
            cur_stack = int(m_spill.group(1))
            cur_spill_s = int(m_spill.group(2))
            cur_spill_l = int(m_spill.group(3))
            continue

        m_regs = _PTXAS_REGS_RE.search(line)
        if m_regs and cur_kernel:
            regs = int(m_regs.group(1))
            smem = int(m_regs.group(2) or 0)
            cmem = int(m_regs.group(3) or 0)
            results.append(
                KernelResourceStats(
                    backend="ptxas",
                    kernel=cur_kernel,
                    arch=cur_arch,
                    registers=regs,
                    smem_bytes=smem,
                    cmem_bytes=cmem,
                    stack_frame_bytes=cur_stack,
                    spill_stores=cur_spill_s,
                    spill_loads=cur_spill_l,
                )
            )
            cur_kernel = ""
    return results


def parse_amdgpu_stats(log_text: str, *, default_arch: str = "gfx942") -> list[KernelResourceStats]:
    """Parse AMDGPU `hipcc --save-temps` YAML metadata or `-Rpass-analysis` kernel resource logs."""
    results: list[KernelResourceStats] = []
    cur_name = ""
    vgprs = 0
    sgprs = 0
    lds = 0
    scratch = 0
    spill_total = 0

    def _flush() -> None:
        nonlocal cur_name, vgprs, sgprs, lds, scratch, spill_total
        if cur_name:
            results.append(
                KernelResourceStats(
                    backend="amdgpu",
                    kernel=cur_name,
                    arch=default_arch,
                    registers=vgprs,
                    sgprs=sgprs,
                    smem_bytes=lds,
                    stack_frame_bytes=scratch,
                    spill_stores=spill_total + scratch,
                    spill_loads=0,
                )
            )
            cur_name = ""
            vgprs = sgprs = lds = scratch = spill_total = 0

    for line in log_text.splitlines():
        m_name = _AMDGPU_YAML_NAME_RE.match(line)
        if m_name:
            _flush()
            cur_name = m_name.group(1)
            continue
        if cur_name:
            if (m := _AMDGPU_YAML_VGPR_RE.match(line)):
                vgprs = int(m.group(1))
                continue
            if (m := _AMDGPU_YAML_SGPR_RE.match(line)):
                sgprs = int(m.group(1))
                continue
            if (m := _AMDGPU_YAML_LDS_RE.match(line)):
                lds = int(m.group(1))
                continue
            if (m := _AMDGPU_YAML_SCRATCH_RE.match(line)):
                scratch = int(m.group(1))
                continue
            if (m := _AMDGPU_YAML_SPILL_VGPR_RE.match(line)):
                spill_total += int(m.group(1))
                continue
            if (m := _AMDGPU_YAML_SPILL_SGPR_RE.match(line)):
                spill_total += int(m.group(1))
                continue

        m_rp = _AMDGPU_RPASS_RE.search(line)
        if m_rp:
            results.append(
                KernelResourceStats(
                    backend="amdgpu",
                    kernel=m_rp.group(1),
                    arch=default_arch,
                    registers=int(m_rp.group(2)),
                    sgprs=int(m_rp.group(3)),
                    smem_bytes=int(m_rp.group(4)),
                    spill_stores=int(m_rp.group(5) or 0),
                )
            )

    _flush()
    return results


def parse_compiler_resource_log(log_text: str, *, backend: str = "auto") -> list[KernelResourceStats]:
    """Parse either NVIDIA `ptxas -v`, AMD AMDGPU stats, or both when `backend == 'auto'`."""
    if backend == "ptxas":
        return parse_ptxas_verbose(log_text)
    if backend == "amdgpu":
        return parse_amdgpu_stats(log_text)
    return parse_ptxas_verbose(log_text) + parse_amdgpu_stats(log_text)


def render_step_summary_markdown(
    stats: Sequence[KernelResourceStats],
    violations: Sequence[dict[str, Any]],
) -> str:
    """Render a concise Markdown table suitable for `$GITHUB_STEP_SUMMARY`."""
    lines = [
        "### Zero GPU Register & Shared-Memory Performance Gate",
        "",
        "| Kernel | Backend | Arch | Regs / VGPRs | SGPRs | Static SMEM / LDS (B) | Spill Stores (B) | Spill Loads (B) | Status |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    bad_kernels = {v["kernel"] for v in violations}
    for s in stats:
        status = "FAIL" if s.kernel in bad_kernels else "PASS"
        lines.append(
            f"| `{s.kernel}` | `{s.backend}` | `{s.arch}` | {s.registers} | {s.sgprs} | "
            f"{s.smem_bytes} | {s.spill_stores} | {s.spill_loads} | **{status}** |"
        )
    if violations:
        lines.append("")
        lines.append("#### Gate Violations")
        for v in violations:
            lines.append(f"- `{v['kernel']}` ({v['arch']}): {v['reason']}")
    return "\n".join(lines) + "\n"


def evaluate_perf_gate(
    stats: Sequence[KernelResourceStats],
    *,
    max_spill_bytes: int = 0,
    max_registers: int | None = None,
    max_smem_bytes: int | None = None,
) -> dict[str, Any]:
    """Evaluate zero-spill and optional register/SMEM budgets across parsed kernels."""
    violations: list[dict[str, Any]] = []
    for s in stats:
        if s.total_spill_bytes > max_spill_bytes:
            violations.append(
                {
                    "kernel": s.kernel,
                    "arch": s.arch,
                    "code": "REGISTER_SPILL",
                    "reason": (
                        f"Local-memory register spill detected: {s.spill_stores} B stores + "
                        f"{s.spill_loads} B loads > budget {max_spill_bytes} B."
                    ),
                }
            )
        if max_registers is not None and s.registers > max_registers:
            violations.append(
                {
                    "kernel": s.kernel,
                    "arch": s.arch,
                    "code": "REGISTER_LIMIT_EXCEEDED",
                    "reason": f"Register count {s.registers} exceeds budget {max_registers}.",
                }
            )
        if max_smem_bytes is not None and s.smem_bytes > max_smem_bytes:
            violations.append(
                {
                    "kernel": s.kernel,
                    "arch": s.arch,
                    "code": "SMEM_LIMIT_EXCEEDED",
                    "reason": f"Static shared memory {s.smem_bytes} B exceeds budget {max_smem_bytes} B.",
                }
            )

    md = render_step_summary_markdown(stats, violations)
    return {
        "passed": len(violations) == 0 and len(stats) > 0,
        "kernels_parsed": len(stats),
        "violations_count": len(violations),
        "violations": violations,
        "kernels": [s.to_dict() for s in stats],
        "markdown_summary": md,
    }
