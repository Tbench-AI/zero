# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Tests for optional GPU-direct NCCL/RCCL collective transport probing and graceful C11 TCP fallback."""

from __future__ import annotations

import types
from pathlib import Path

from tbench_zero.dist import DeviceSpec, plan_heterogeneous_fleet, probe_collective_transport

ROOT = Path(__file__).resolve().parents[1]


def test_probe_collective_transport_graceful_tcp_fallback_when_libs_absent() -> None:
    def _missing(_name: str) -> object:
        raise OSError("library not found")

    res_auto = probe_collective_transport("auto", loader=_missing)
    assert res_auto["active"] == "tcp"
    assert res_auto["gpu_direct"] is False

    res_nccl = probe_collective_transport("nccl", loader=_missing)
    assert res_nccl["active"] == "tcp"
    assert res_nccl["fallback_used"] is True

    res_rccl = probe_collective_transport("rccl", loader=_missing)
    assert res_rccl["active"] == "tcp"
    assert res_rccl["fallback_used"] is True

    res_tcp = probe_collective_transport("tcp", loader=_missing)
    assert res_tcp["active"] == "tcp"
    assert res_tcp["fallback_used"] is False


def test_probe_collective_transport_detects_nccl_and_rccl_via_dlopen() -> None:
    def _fake_nccl(name: str) -> object:
        if name == "libnccl.so.2":
            return types.SimpleNamespace(ncclAllReduce=lambda *a: 0)
        raise OSError("not found")

    def _fake_rccl(name: str) -> object:
        if name == "librccl.so.1":
            return types.SimpleNamespace(ncclAllReduce=lambda *a: 0)
        raise OSError("not found")

    r_n = probe_collective_transport("auto", loader=_fake_nccl)
    assert r_n["active"] == "nccl"
    assert r_n["gpu_direct"] is True

    r_r = probe_collective_transport("rccl", loader=_fake_rccl)
    assert r_r["active"] == "rccl"
    assert r_r["gpu_direct"] is True


def test_plan_heterogeneous_fleet_includes_transport_and_header_exposes_api() -> None:
    plan = plan_heterogeneous_fleet(
        [
            DeviceSpec("h100", "nvidia", "cuda:sm90", 989.0, 80.0, count=2),
            DeviceSpec("mi300x", "amd", "hip:gfx942", 1307.0, 192.0, count=1),
        ],
        global_batch=64,
        total_layers=32,
        transport="tcp",
    )
    assert plan.sync_topology["transport"]["active"] == "tcp"
    hdr = (ROOT / "runtime" / "zero_dist.h").read_text(encoding="utf-8")
    assert "ZERO_TRANSPORT_NCCL" in hdr
    assert "ZERO_TRANSPORT_RCCL" in hdr
    assert "zero_dist_probe_transport" in hdr
