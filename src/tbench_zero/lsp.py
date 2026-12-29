# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Stdio JSON-RPC 2.0 Language Server Protocol (`zero lsp`) publishing live Z3 diagnostics, hover & quick-fixes."""

from __future__ import annotations

import json
import re
import sys
from typing import Any, BinaryIO

from .diagnostics import Diagnostic, ZeroError
from .frontend import parse_zero_source
from .targets import resolve_targets
from .verify import verify_module

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BOUNDED_RE = re.compile(r"\bbounded\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)")


def _diag_to_lsp(d: Diagnostic) -> dict[str, Any]:
    line = max(0, (d.span.line - 1) if d.span else 0)
    col = max(0, (d.span.col - 1) if d.span else 0)
    end_col = max(col + 1, (d.span.end_col - 1) if (d.span and d.span.end_col) else col + 1)
    msg = d.message
    if d.counterexample:
        ce = ", ".join(f"{k}={v}" for k, v in d.counterexample.items())
        msg += f" | counterexample: {ce}"
    if d.help:
        msg += f" | help: {d.help}"
    return {
        "range": {
            "start": {"line": line, "character": col},
            "end": {"line": line, "character": end_col},
        },
        "severity": 1,  # DiagnosticSeverity.Error
        "code": d.code,
        "source": "tbench-zero",
        "message": msg,
        "data": {
            "code": d.code,
            "counterexample": dict(d.counterexample or {}),
            "help": d.help or "",
        },
    }


def analyze_document_diagnostics(
    uri: str,
    text: str,
    *,
    target_spec: str = "cuda:sm90,hip:gfx942",
    timeout_ms: int = 1500,
) -> list[dict[str, Any]]:
    """Parse and Z3-verify an in-memory `.zero` document, returning LSP Diagnostic dicts."""
    try:
        mod = parse_zero_source(text, filename=uri)
    except ZeroError as exc:
        return [_diag_to_lsp(exc.diagnostic)]

    targets = resolve_targets(target_spec)
    res = verify_module(mod, targets, timeout_ms=timeout_ms)
    seen: set[tuple[str, int, str]] = set()
    out: list[dict[str, Any]] = []
    for rep in res["reports"]:
        for diag in rep.get("_diagnostic_objects", []):
            key = (diag.code, diag.span.line if diag.span else 0, diag.message)
            if key in seen:
                continue
            seen.add(key)
            out.append(_diag_to_lsp(diag))
    return out


def _word_at(text: str, line: int, character: int) -> str:
    lines = text.splitlines()
    if line < 0 or line >= len(lines):
        return ""
    row = lines[line]
    for m in _IDENT_RE.finditer(row):
        if m.start() <= character <= m.end():
            return m.group(0)
    return ""


def _collect_bounded_intervals(text: str) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for m in _BOUNDED_RE.finditer(text):
        lim = float(m.group(2))
        bounds[m.group(1)] = (-lim, lim)
    return bounds


def compute_hover_info(
    uri: str,
    text: str,
    line: int,
    character: int,
    *,
    target_spec: str = "cuda:sm90,hip:gfx942,metal:apple",
    timeout_ms: int = 1500,
) -> dict[str, Any] | None:
    """Return LSP Hover markdown with outward-rounded f32 interval bounds and static SMEM/LDS usage per target."""
    try:
        mod = parse_zero_source(text, filename=uri)
    except ZeroError:
        return None
    if not mod.kernels:
        return None

    word = _word_at(text, line, character)
    targets = resolve_targets(target_spec)
    res = verify_module(mod, targets, timeout_ms=timeout_ms)
    kernel = mod.kernels[0]
    intervals = _collect_bounded_intervals(text)

    # Gather static shared/LDS memory usage per target from verification reports
    smem_rows: list[str] = []
    for rep in res.get("reports", []):
        t_name = str(rep.get("target", ""))
        smem_b = int(rep.get("shared_memory_bytes", rep.get("static_shared_bytes", 0)) or 0)
        limit_b = int(rep.get("shared_memory_limit_bytes", 0) or 0)
        if limit_b > 0:
            smem_rows.append(f"`{t_name}`: `{smem_b} B` / `{limit_b} B`")
        else:
            smem_rows.append(f"`{t_name}`: `{smem_b} B`")

    md_lines: list[str] = [f"**Tbench Zero — `{kernel.name}`**"]
    if word and word in intervals:
        lo, hi = intervals[word]
        md_lines.append(f"- Symbol `{word}` outward-rounded `f32` interval: `[{lo:.6g}, {hi:.6g}]`")
    elif intervals:
        summary = ", ".join(f"`{k}` in `[{lo:.6g}, {hi:.6g}]`" for k, (lo, hi) in sorted(intervals.items()))
        md_lines.append(f"- Proven `f32` intervals: {summary}")

    if smem_rows:
        md_lines.append("- Static shared / LDS bytes: " + " · ".join(smem_rows))

    return {
        "contents": {
            "kind": "markdown",
            "value": "\n".join(md_lines),
        }
    }


def _find_kernel_body_insert_line(text: str) -> tuple[int, str]:
    lines = text.splitlines()
    for idx, row in enumerate(lines):
        if row.lstrip().startswith("def ") and row.rstrip().endswith(":"):
            indent = " " * (len(row) - len(row.lstrip(" ")) + 4)
            return idx + 1, indent
    return 0, "    "


def compute_code_actions(
    uri: str,
    text: str,
    diagnostics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate LSP quick-fix CodeActions for missing `requires(...)` guards and `sync_threads()` barriers."""
    actions: list[dict[str, Any]] = []
    lines = text.splitlines()
    body_line, body_indent = _find_kernel_body_insert_line(text)

    for diag in diagnostics:
        code = str(diag.get("code") or "")
        rng = diag.get("range") or {}
        start = rng.get("start") or {}
        diag_line = max(0, int(start.get("line", 0)))
        line_indent = (
            " " * (len(lines[diag_line]) - len(lines[diag_line].lstrip(" ")))
            if 0 <= diag_line < len(lines)
            else body_indent
        )

        if code in {"Z1001", "Z1301", "Z1302"}:
            if code == "Z1001":
                title = "Add requires(...) bounds guard"
                snippet = f"{body_indent}requires(N > 0)\n"
            elif code == "Z1301":
                title = "Add requires(eps > 0.0) nonzero-divisor guard"
                snippet = f"{body_indent}requires(eps > 0.0)\n"
            else:
                title = "Add requires(bounded(...)) numerical interval guard"
                snippet = f"{body_indent}requires(bounded(x, 8.0))\n"
            actions.append(
                {
                    "title": title,
                    "kind": "quickfix",
                    "diagnostics": [diag],
                    "edit": {
                        "changes": {
                            uri: [
                                {
                                    "range": {
                                        "start": {"line": body_line, "character": 0},
                                        "end": {"line": body_line, "character": 0},
                                    },
                                    "newText": snippet,
                                }
                            ]
                        }
                    },
                }
            )
        elif code == "Z1402":
            actions.append(
                {
                    "title": "Insert sync_threads() barrier before shared-memory read",
                    "kind": "quickfix",
                    "diagnostics": [diag],
                    "edit": {
                        "changes": {
                            uri: [
                                {
                                    "range": {
                                        "start": {"line": diag_line, "character": 0},
                                        "end": {"line": diag_line, "character": 0},
                                    },
                                    "newText": f"{line_indent}sync_threads()\n",
                                }
                            ]
                        }
                    },
                }
            )
        elif code == "Z1401":
            actions.append(
                {
                    "title": "Move sync_threads() out of thread-divergent branch",
                    "kind": "quickfix",
                    "diagnostics": [diag],
                    "edit": {
                        "changes": {
                            uri: [
                                {
                                    "range": {
                                        "start": {"line": diag_line, "character": 0},
                                        "end": {"line": diag_line, "character": 0},
                                    },
                                    "newText": f"{body_indent}# TODO(Z1401): hoist barrier to uniform control flow\n",
                                }
                            ]
                        }
                    },
                }
            )

    return actions


def _read_lsp_message(stream: BinaryIO) -> dict[str, Any] | None:
    headers: dict[str, str] = {}
    while True:
        line = stream.readline()
        if not line:
            return None
        decoded = line.decode("ascii", errors="replace").strip()
        if decoded == "":
            break
        if ":" in decoded:
            k, v = decoded.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    length = int(headers.get("content-length", "0"))
    if length <= 0:
        return None
    body = stream.read(length)
    return json.loads(body.decode("utf-8"))


def _write_lsp_message(stream: BinaryIO, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload).encode("utf-8")
    header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
    stream.write(header + raw)
    stream.flush()


def run_lsp_server(
    *,
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    target_spec: str = "cuda:sm90,hip:gfx942",
) -> int:
    """Run the JSON-RPC 2.0 LSP event loop over stdio."""
    inp = in_stream or sys.stdin.buffer
    outp = out_stream or sys.stdout.buffer
    documents: dict[str, str] = {}
    cached_diags: dict[str, list[dict[str, Any]]] = {}

    while True:
        msg = _read_lsp_message(inp)
        if msg is None:
            return 0
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            _write_lsp_message(
                outp,
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "capabilities": {
                            "textDocumentSync": 1,
                            "hoverProvider": True,
                            "codeActionProvider": True,
                        },
                        "serverInfo": {"name": "tbench-zero-lsp", "version": "0.6.0"},
                    },
                },
            )
        elif method == "shutdown":
            _write_lsp_message(outp, {"jsonrpc": "2.0", "id": msg_id, "result": None})
        elif method == "exit":
            return 0
        elif method in ("textDocument/didOpen", "textDocument/didChange", "textDocument/didSave"):
            td = params.get("textDocument") or {}
            uri = td.get("uri", "<memory>")
            if method == "textDocument/didOpen":
                text = td.get("text", "")
            elif method == "textDocument/didChange":
                changes = params.get("contentChanges") or []
                text = changes[-1].get("text", "") if changes else ""
            else:
                text = params.get("text", "")
            if text:
                documents[uri] = text
                diags = analyze_document_diagnostics(uri, text, target_spec=target_spec)
                cached_diags[uri] = diags
                _write_lsp_message(
                    outp,
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {"uri": uri, "diagnostics": diags},
                    },
                )
        elif method == "textDocument/hover":
            td = params.get("textDocument") or {}
            uri = td.get("uri", "<memory>")
            pos = params.get("position") or {}
            text = documents.get(uri, "")
            hover = (
                compute_hover_info(
                    uri,
                    text,
                    int(pos.get("line", 0)),
                    int(pos.get("character", 0)),
                    target_spec=f"{target_spec},metal:apple" if "metal:apple" not in target_spec else target_spec,
                )
                if text
                else None
            )
            _write_lsp_message(outp, {"jsonrpc": "2.0", "id": msg_id, "result": hover})
        elif method == "textDocument/codeAction":
            td = params.get("textDocument") or {}
            uri = td.get("uri", "<memory>")
            ctx = params.get("context") or {}
            req_diags = ctx.get("diagnostics") or cached_diags.get(uri, [])
            text = documents.get(uri, "")
            actions = compute_code_actions(uri, text, req_diags) if text else []
            _write_lsp_message(outp, {"jsonrpc": "2.0", "id": msg_id, "result": actions})
