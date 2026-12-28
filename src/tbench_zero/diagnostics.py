# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Structured diagnostics and source-span formatting for Tbench Zero."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Span:
    file: str
    line: int
    col: int
    end_line: int | None = None
    end_col: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "end_line": self.end_line if self.end_line is not None else self.line,
            "end_col": self.end_col if self.end_col is not None else self.col + 1,
        }


@dataclass(frozen=True)
class Diagnostic:
    code: str
    category: str
    message: str
    span: Span | None = None
    details: dict[str, Any] = field(default_factory=dict)
    counterexample: dict[str, Any] | None = None
    help: str | None = None
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
        }
        if self.span is not None:
            out["span"] = self.span.to_dict()
        if self.details:
            out["details"] = self.details
        if self.counterexample is not None:
            out["counterexample"] = self.counterexample
        if self.help:
            out["help"] = self.help
        return out


class ZeroError(Exception):
    """Base error carrying a structured Diagnostic."""

    def __init__(self, diagnostic: Diagnostic, exit_code: int = 1) -> None:
        super().__init__(f"{diagnostic.code}: {diagnostic.message}")
        self.diagnostic = diagnostic
        self.exit_code = exit_code


class MissingSolverError(ZeroError):
    """Raised when formal verification is requested without z3-solver installed."""


class InconclusiveProofError(ZeroError):
    """Raised when the SMT solver returns unknown or times out."""


def format_diagnostic(diag: Diagnostic, source_text: str | None = None) -> str:
    lines: list[str] = [f"{diag.severity}[{diag.code}]: {diag.message}"]
    if diag.span is not None:
        lines.append(f"  --> {diag.span.file}:{diag.span.line}:{diag.span.col}")
        if source_text is not None:
            src_lines = source_text.splitlines()
            if 1 <= diag.span.line <= len(src_lines):
                raw_line = src_lines[diag.span.line - 1]
                gutter = str(diag.span.line)
                pad = " " * len(gutter)
                lines.append(f"  {pad} |")
                lines.append(f"  {gutter} | {raw_line}")
                start_col = max(1, diag.span.col)
                end_col = diag.span.end_col if diag.span.end_col and diag.span.end_col > start_col else start_col + 1
                caret_len = max(1, end_col - start_col)
                lines.append(f"  {pad} | {' ' * (start_col - 1)}{'^' * caret_len}")
    if diag.details:
        lines.append("")
        for k, v in diag.details.items():
            lines.append(f"  {k}: {v}")
    if diag.counterexample:
        lines.append("")
        lines.append("  counterexample:")
        for k, v in diag.counterexample.items():
            lines.append(f"    {k} = {v}")
    if diag.help:
        lines.append("")
        lines.append(f"  help: {diag.help}")
    return "\n".join(lines)
