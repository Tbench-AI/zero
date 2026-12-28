# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Proof-carrying package manager (`zero pkg init | pack | verify | install | list`).

Packages a `.zero` kernel alongside its `zero.toml` manifest, SHA-256 digests, generated
multi-vendor sources, and replayable `.smt2` Z3 proof certificates.
  - `zero pkg init` creates a `zero.toml` package manifest.
  - `zero pkg pack` creates a tamper-evident `zero.pkg.json` over build artifacts + `.smt2` proofs.
  - `zero pkg verify` re-checks SHA-256 hashes and replays every bundled `.smt2` proof in Z3.
  - `zero pkg install` refuses any package failing SHA-256 or live Z3 proof replay, installs into
    `.zero_packages/<name>/`, and updates deterministic `zero.lock.json`.
  - `zero pkg list` lists all installed proof-verified packages from `zero.lock.json`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from . import __version__
from .verify.solver import require_z3


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def init_package(name: str, directory: Path | None = None, *, entry: str = "kernels/main.zero") -> Path:
    """Scaffold a `zero.toml` package manifest for a proof-carrying Zero package."""
    clean = name.strip()
    if not clean:
        raise ValueError("Package name must be non-empty.")
    dest_dir = directory or Path.cwd()
    dest_dir.mkdir(parents=True, exist_ok=True)
    toml_path = dest_dir / "zero.toml"
    content = (
        "[package]\n"
        f'name = "{clean}"\n'
        'version = "0.1.0"\n'
        'license = "LicenseRef-Apache-2.0-NC"\n'
        f'zero_compiler = "{__version__}"\n'
        f'entry = "{entry}"\n'
        'targets = ["cuda:sm90", "cuda:sm100", "hip:gfx942", "metal:apple", "vulkan:spirv", "cpu:c11"]\n\n'
        "[dependencies]\n"
    )
    toml_path.write_text(content, encoding="utf-8")
    return toml_path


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
        "schema": "zero.pkg/0.2",
        "name": source_path.stem,
        "version": __version__,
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
        "schema": "zero.pkg.verify/0.2",
        "name": manifest.get("name", bundle_dir.name),
        "version": manifest.get("version", manifest.get("compiler_version", __version__)),
        "bundle": str(bundle_dir),
        "passed": passed,
        "replayed_smt2": replayed,
        "hash_errors": hash_errors,
        "proof_errors": proof_errors,
    }


def install_bundle(
    bundle_dir: Path,
    *,
    registry_dir: Path | None = None,
    lockfile_path: Path | None = None,
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    """Verify SHA-256 + live Z3 proofs, then install into `.zero_packages/<name>` and pin in `zero.lock.json`."""
    ver = verify_bundle(bundle_dir, timeout_ms=timeout_ms)
    if not ver["passed"]:
        raise RuntimeError(
            f"Refusing to install unverified Zero package `{bundle_dir}`: "
            f"hash_errors={ver['hash_errors']}, proof_errors={ver['proof_errors']}"
        )

    manifest_path = bundle_dir / "zero.pkg.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pkg_name = str(manifest.get("name") or Path(manifest["source_name"]).stem)
    pkg_version = str(manifest.get("version") or manifest.get("compiler_version") or __version__)
    manifest_sha = _sha256_file(manifest_path)

    reg = registry_dir or (Path.cwd() / ".zero_packages")
    reg.mkdir(parents=True, exist_ok=True)
    target_dir = reg / pkg_name
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(bundle_dir, target_dir)

    lock_path = lockfile_path or (reg.parent / "zero.lock.json")
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    else:
        lock = {"schema": "zero.lock/0.1", "packages": {}}

    lock.setdefault("packages", {})[pkg_name] = {
        "name": pkg_name,
        "version": pkg_version,
        "source_name": manifest.get("source_name", ""),
        "source_sha256": manifest.get("source_sha256", ""),
        "manifest_sha256": manifest_sha,
        "replayed_smt2": ver["replayed_smt2"],
        "install_dir": str(target_dir),
    }
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "schema": "zero.pkg.install/0.1",
        "installed": True,
        "name": pkg_name,
        "version": pkg_version,
        "replayed_smt2": ver["replayed_smt2"],
        "install_dir": str(target_dir),
        "lockfile": str(lock_path),
    }


def list_installed_packages(*, lockfile_path: Path | None = None) -> dict[str, Any]:
    """List installed proof-verified Zero packages recorded in `zero.lock.json`."""
    lock_path = lockfile_path or (Path.cwd() / "zero.lock.json")
    if not lock_path.is_file():
        return {"schema": "zero.pkg.list/0.1", "count": 0, "packages": []}
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    pkgs = [lock["packages"][k] for k in sorted(lock.get("packages", {}).keys())]
    return {"schema": "zero.pkg.list/0.1", "count": len(pkgs), "packages": pkgs}
