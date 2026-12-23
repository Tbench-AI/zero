"""Proof-carrying package bundle builder & verifier (`zero pkg pack` / `zero pkg verify`).

Packages a `.zero` kernel alongside its `zero.toml` manifest, SHA-256 digests, generated
multi-vendor sources, and replayable `.smt2` Z3 proof certificates. `zero pkg verify`
re-checks source integrity and replays every bundled `.smt2` proof directly in Z3 before
trusting a community kernel package.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import __version__
from .verify.solver import require_z3


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack_bundle(source_path: Path, build_dir: Path, out_manifest: Path | None = None) -> Path:
    """Create a proof-carrying `zero.pkg.json` manifest over a verified `zero build` output."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source file not found: {source_path}")
    proofs_dir = build_dir / "proofs"
    if not proofs_dir.is_dir():
        raise FileNotFoundError(f"No `proofs/` directory in `{build_dir}`. Run `zero build` first.")

    files: dict[str, str] = {}
    for f in sorted(build_dir.rglob("*")):
        if f.is_file() and f.name != "zero.pkg.json":
            rel = f.relative_to(build_dir).as_posix()
            files[rel] = _sha256_file(f)

    manifest: dict[str, Any] = {
        "schema": "zero.pkg/0.1",
        "compiler_version": __version__,
        "source_name": source_path.name,
        "source_sha256": _sha256_file(source_path),
        "artifact_count": len(files),
        "smt2_count": sum(1 for k in files if k.endswith(".smt2")),
        "files": files,
    }
    dest = out_manifest or (build_dir / "zero.pkg.json")
    dest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dest


def verify_bundle(bundle_dir: Path, *, timeout_ms: int = 3000) -> dict[str, Any]:
    """Verify SHA-256 hashes of all bundled artifacts and replay every `.smt2` certificate in Z3."""
    manifest_path = bundle_dir / "zero.pkg.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bundle manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    z3 = require_z3()

    hash_errors: list[str] = []
    for rel, expected_sha in manifest.get("files", {}).items():
        fp = bundle_dir / rel
        if not fp.is_file():
            hash_errors.append(f"Missing bundled artifact: {rel}")
            continue
        actual_sha = _sha256_file(fp)
        if actual_sha != expected_sha:
            hash_errors.append(f"SHA-256 mismatch on `{rel}`")

    proof_errors: list[str] = []
    replayed = 0
    for rel in sorted(manifest.get("files", {}).keys()):
        if not rel.endswith(".smt2"):
            continue
        fp = bundle_dir / rel
        if not fp.is_file():
            continue
        replayed += 1
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        solver.from_string(fp.read_text(encoding="utf-8"))
        st = solver.check()
        is_sat_check = rel.endswith("requires_satisfiable.smt2")
        expected_st = z3.sat if is_sat_check else z3.unsat
        if st != expected_st:
            proof_errors.append(f"Proof replay failed on `{rel}`: got `{st}`, expected `{expected_st}`")

    passed = (not hash_errors) and (not proof_errors) and (replayed > 0)
    return {
        "schema": "zero.pkg.verify/0.1",
        "bundle": str(bundle_dir),
        "passed": passed,
        "replayed_smt2": replayed,
        "hash_errors": hash_errors,
        "proof_errors": proof_errors,
    }
