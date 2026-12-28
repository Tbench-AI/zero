# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Stdio JSON-RPC 2.0 Language Server Protocol (`zero lsp`) publishing live Z3 diagnostics."""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO

from .diagnostics import Diagnostic, ZeroError
from .frontend import parse_zero_source
from .targets import resolve_targets
from .verify import verify_module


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
                        "capabilities": {"textDocumentSync": 1},
                        "serverInfo": {"name": "tbench-zero-lsp", "version": "0.2.0"},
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
                diags = analyze_document_diagnostics(uri, text, target_spec=target_spec)
                _write_lsp_message(
                    outp,
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {"uri": uri, "diagnostics": diags},
                    },
                )
