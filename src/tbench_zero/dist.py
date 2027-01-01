# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Heterogeneous multi-vendor distributed training planner & TCP/DiLoCo runtime (`zero-dist`).

Enables pooling heterogeneous GPUs across vendors (NVIDIA CUDA, AMD ROCm, Apple Metal,
Vulkan, CPU) via:
  1. Capacity-weighted micro-batch partitioning (proportionally balances mixed TFLOPS/VRAM).
  2. Asymmetric pipeline stage assignment (assigns more layers to higher-VRAM/TFLOPS nodes).
  3. Real multi-worker TCP All-Reduce + DiLoCo (Distributed Low-Communication) outer Nesterov
     synchronization so mixed clusters avoid NVLink-only Tensor Parallelism bottlenecks.
"""

from __future__ import annotations

import ctypes
import json
import math
import socket
import struct
import threading
from dataclasses import asdict, dataclass
from typing import Any

VALID_TRANSPORTS: tuple[str, ...] = ("auto", "tcp", "nccl", "rccl")


def probe_collective_transport(
    requested: str = "auto",
    *,
    loader: Any = None,
) -> dict[str, Any]:
    """Dynamically probe libnccl.so / librccl.so via ctypes/dlopen with graceful C11 TCP fallback."""
    req = (requested or "auto").strip().lower()
    if req not in VALID_TRANSPORTS:
        raise ValueError(f"Unsupported transport `{requested}`. Expected one of {VALID_TRANSPORTS}.")

    if req == "tcp":
        return {"requested": req, "active": "tcp", "gpu_direct": False, "library": None, "fallback_used": False}

    load_fn = loader if loader is not None else ctypes.CDLL

    def _try_load(candidates: tuple[str, ...]) -> str | None:
        for name in candidates:
            try:
                lib = load_fn(name)
                if getattr(lib, "ncclAllReduce", None) is not None:
                    return name
            except OSError:
                continue
        return None

    if req in ("auto", "nccl"):
        found = _try_load(("libnccl.so.2", "libnccl.so", "nccl64_2.dll"))
        if found is not None:
            return {"requested": req, "active": "nccl", "gpu_direct": True, "library": found, "fallback_used": False}
        if req == "nccl":
            return {"requested": req, "active": "tcp", "gpu_direct": False, "library": None, "fallback_used": True}

    if req in ("auto", "rccl"):
        found = _try_load(("librccl.so.1", "librccl.so"))
        if found is not None:
            return {"requested": req, "active": "rccl", "gpu_direct": True, "library": found, "fallback_used": False}
        if req == "rccl":
            return {"requested": req, "active": "tcp", "gpu_direct": False, "library": None, "fallback_used": True}

    return {"requested": req, "active": "tcp", "gpu_direct": False, "library": None, "fallback_used": req != "auto"}


@dataclass(frozen=True)
class DeviceSpec:
    name: str
    vendor: str  # "nvidia" | "amd" | "apple" | "intel" | "cpu"
    target: str  # "cuda:sm90" | "cuda:sm100" | "hip:gfx942" | "metal:apple" | "vulkan:spirv" | "cpu:c11"
    bf16_tflops: float
    vram_gb: float
    count: int = 1
    interconnect_gbps: float = 25.0  # Cross-node / cross-vendor link (RoCE/TCP)


@dataclass(frozen=True)
class FleetPlan:
    global_batch: int
    total_layers: int
    strategy: str
    batch_splits: list[dict[str, Any]]
    pipeline_stages: list[dict[str, Any]]
    sync_topology: dict[str, Any]
    diloco_inner_steps: int
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_heterogeneous_fleet(
    devices: list[DeviceSpec],
    *,
    global_batch: int,
    total_layers: int,
    layer_vram_gb: float = 1.5,
    diloco_inner_steps: int = 100,
    transport: str = "auto",
) -> FleetPlan:
    """Compute a physically grounded heterogeneous execution plan across mixed-vendor GPUs."""
    if not devices:
        raise ValueError("Fleet must contain at least one DeviceSpec.")
    if global_batch <= 0 or total_layers <= 0:
        raise ValueError("global_batch and total_layers must be > 0.")

    expanded: list[tuple[str, DeviceSpec]] = []
    for d in devices:
        if d.bf16_tflops <= 0 or d.vram_gb <= 0 or d.count <= 0:
            raise ValueError(f"Invalid positive capacity required for device `{d.name}`.")
        for idx in range(d.count):
            expanded.append((f"{d.name}[{idx}]", d))

    vendors = sorted({d.vendor for _, d in expanded})
    total_tflops = sum(d.bf16_tflops for _, d in expanded)
    min_link = min(d.interconnect_gbps for _, d in expanded)

    # 1. Capacity-weighted micro-batch split (Hamilton largest-remainder allocation)
    raw_shares = [(label, d, global_batch * (d.bf16_tflops / total_tflops)) for label, d in expanded]
    floors = [max(1, int(math.floor(s))) if global_batch >= len(expanded) else int(math.floor(s)) for _, _, s in raw_shares]
    diff = global_batch - sum(floors)
    order = sorted(range(len(raw_shares)), key=lambda i: (raw_shares[i][2] - floors[i]), reverse=(diff > 0))
    idx_ptr = 0
    while diff != 0 and order:
        i = order[idx_ptr % len(order)]
        if diff > 0:
            floors[i] += 1
            diff -= 1
        elif floors[i] > 0:
            floors[i] -= 1
            diff += 1
        idx_ptr += 1

    batch_splits = [
        {
            "worker": label,
            "vendor": d.vendor,
            "target": d.target,
            "micro_batch": floors[i],
            "tflops_share_pct": round(100.0 * d.bf16_tflops / total_tflops, 2),
        }
        for i, (label, d, _) in enumerate(raw_shares)
    ]

    # 2. Asymmetric pipeline stage assignment bounded by VRAM capacity
    usable_vram = [max(0.1, d.vram_gb * 0.75) for _, d in expanded]
    max_layers_per_dev = [max(1, int(v // layer_vram_gb)) for v in usable_vram]
    weights = [math.sqrt(d.bf16_tflops * v) for (_, d), v in zip(expanded, usable_vram, strict=True)]
    w_sum = sum(weights)
    stage_counts = [min(max_layers_per_dev[i], int(round(total_layers * weights[i] / w_sum))) for i in range(len(expanded))]
    # Adjust exact layer total within VRAM caps
    while sum(stage_counts) < total_layers:
        cands = [i for i in range(len(expanded)) if stage_counts[i] < max_layers_per_dev[i]]
        if not cands:
            break
        best = max(cands, key=lambda i: weights[i] / (stage_counts[i] + 1))
        stage_counts[best] += 1
    while sum(stage_counts) > total_layers:
        cands = [i for i in range(len(expanded)) if stage_counts[i] > 0]
        worst = min(cands, key=lambda i: weights[i] / max(1, stage_counts[i]))
        stage_counts[worst] -= 1

    pipeline_stages: list[dict[str, Any]] = []
    cursor = 0
    for i, (label, d) in enumerate(expanded):
        cnt = stage_counts[i]
        pipeline_stages.append(
            {
                "worker": label,
                "vendor": d.vendor,
                "target": d.target,
                "layer_start": cursor,
                "layer_end": cursor + cnt,
                "num_layers": cnt,
                "est_vram_gb": round(cnt * layer_vram_gb, 2),
                "vram_limit_gb": d.vram_gb,
            }
        )
        cursor += cnt

    warnings: list[str] = []
    if len(vendors) > 1:
        warnings.append(
            "Cross-vendor fleet detected: avoid dense Tensor Parallelism across vendors; use intra-vendor NCCL/RCCL islands plus DiLoCo or asymmetric pipeline stages over RDMA/TCP."
        )
    if cursor < total_layers:
        warnings.append(
            f"Total fleet VRAM only fits {cursor}/{total_layers} layers at {layer_vram_gb} GB/layer; enable activation checkpointing or quantization."
        )

    islands: dict[str, list[str]] = {}
    for label, d in expanded:
        islands.setdefault(d.vendor, []).append(label)
    island_backends = {
        v: ("NCCL" if v == "nvidia" else "RCCL" if v == "amd" else "Metal/MLX" if v == "apple" else "TCP/RDMA")
        for v in islands
    }

    transport_info = probe_collective_transport(transport)
    if transport_info["fallback_used"]:
        warnings.append(
            f"Requested GPU collective transport `{transport_info['requested']}` is unavailable at runtime; falling back cleanly to C11 TCP."
        )

    strategy = "heterogeneous_diloco_weighted_dp" if len(vendors) > 1 or min_link < 200.0 else "homogeneous_fsdp_pp"
    return FleetPlan(
        global_batch=global_batch,
        total_layers=total_layers,
        strategy=strategy,
        batch_splits=batch_splits,
        pipeline_stages=pipeline_stages,
        sync_topology={
            "vendors": vendors,
            "transport": transport_info,
            "intra_vendor_islands": {v: {"backend": island_backends[v], "workers": ws} for v, ws in islands.items()},
            "cross_vendor_bridge": "TCP/RDMA FP32/FP8 All-Reduce + DiLoCo Outer Nesterov" if len(vendors) > 1 else "native",
        },
        diloco_inner_steps=diloco_inner_steps,
        warnings=warnings,
    )


# --- Real Multi-Worker TCP All-Reduce & DiLoCo Outer Optimizer ---

def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Unexpected EOF during zero-dist tensor transfer.")
        buf.extend(chunk)
    return bytes(buf)


class ZeroAllReduceServer:
    """Zero-dependency vendor-neutral TCP parameter-averaging server for mixed-vendor workers."""

    def __init__(self, world_size: int, *, host: str = "127.0.0.1", port: int = 0) -> None:
        if world_size <= 0:
            raise ValueError("world_size must be > 0.")
        self.world_size = world_size
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(world_size * 2)
        self.host, self.port = self._sock.getsockname()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._round = 0
        self._arrived: list[tuple[float, list[float]]] = []
        self._avg_result: list[float] = []
        self._stop = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop:
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            hdr = _recv_exact(conn, 12)
            weight, count = struct.unpack("<fQ", hdr)
            payload = _recv_exact(conn, count * 4)
            vals = list(struct.unpack(f"<{count}f", payload))
            with self._cond:
                my_round = self._round
                self._arrived.append((weight, vals))
                if len(self._arrived) == self.world_size:
                    total_w = sum(w for w, _ in self._arrived)
                    if total_w <= 0.0:
                        total_w = float(self.world_size)
                        weights = [1.0] * self.world_size
                    else:
                        weights = [w for w, _ in self._arrived]
                    avg = [0.0] * count
                    for w_i, vec in zip(weights, (v for _, v in self._arrived), strict=True):
                        scale = w_i / total_w
                        for j in range(count):
                            avg[j] += vec[j] * scale
                    self._avg_result = avg
                    self._arrived = []
                    self._round += 1
                    self._cond.notify_all()
                else:
                    while self._round == my_round and not self._stop:
                        self._cond.wait(timeout=1.0)
                result = list(self._avg_result)
            out = struct.pack(f"<Q{len(result)}f", len(result), *result)
            conn.sendall(out)

    def close(self) -> None:
        self._stop = True
        with self._cond:
            self._cond.notify_all()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def tcp_weighted_all_reduce(host: str, port: int, values: list[float], *, weight: float = 1.0) -> list[float]:
    """Send a local gradient/delta vector over TCP and receive the capacity-weighted average."""
    with socket.create_connection((host, port), timeout=10.0) as s:
        hdr = struct.pack(f"<fQ{len(values)}f", float(weight), len(values), *values)
        s.sendall(hdr)
        (count,) = struct.unpack("<Q", _recv_exact(s, 8))
        raw = _recv_exact(s, count * 4)
        return list(struct.unpack(f"<{count}f", raw))


class DiLoCoOuterOptimizer:
    """DiLoCo outer Nesterov momentum optimizer for low-communication cross-vendor LLM training."""

    def __init__(self, params: list[float], *, outer_lr: float = 0.7, momentum: float = 0.9) -> None:
        self.params = list(params)
        self.velocity = [0.0] * len(params)
        self.outer_lr = outer_lr
        self.momentum = momentum

    def step(self, avg_pseudo_grad: list[float]) -> list[float]:
        if len(avg_pseudo_grad) != len(self.params):
            raise ValueError("Pseudo-gradient length mismatch.")
        for i, g in enumerate(avg_pseudo_grad):
            self.velocity[i] = self.momentum * self.velocity[i] + g
            nesterov = g + self.momentum * self.velocity[i]
            self.params[i] -= self.outer_lr * nesterov
        return list(self.params)


def format_fleet_plan_json(plan: FleetPlan) -> str:
    return json.dumps(plan.to_dict(), indent=2)
