"""One-command real NVIDIA H100 / B200 / L40S GPU benchmark runner via Modal.

Builds `native/zeroc` from source inside an official NVIDIA CUDA 12.8 container,
verifies & emits all CUDA kernels via `zeroc build --target cuda:sm90`, compiles
and executes `benchmarks/cuda_bench.cu` on real NVIDIA silicon, and compares
against PyTorch eager on the exact same GPU.

Usage (requires `pip install modal && modal token new`):
    modal run benchmarks/modal_gpu_bench.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

APP = modal.App("tbench-zero-real-gpu-bench")
REPO_ROOT = Path(__file__).resolve().parent.parent

CUDA_IMAGE = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("clang", "libz3-4", "libz3-dev")
    .pip_install("torch")
    .add_local_dir(str(REPO_ROOT / "native"), "/workspace/native")
    .add_local_dir(str(REPO_ROOT / "runtime"), "/workspace/runtime")
    .add_local_dir(str(REPO_ROOT / "kernels"), "/workspace/kernels")
    .add_local_dir(str(REPO_ROOT / "benchmarks"), "/workspace/benchmarks")
)


@APP.function(image=CUDA_IMAGE, gpu="H100", timeout=600)
def run_h100_benchmarks() -> dict:
    import torch

    # 1. Build standalone native zeroc (zero Python runtime)
    subprocess.run(
        [
            "clang",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "/workspace/native/zeroc.c",
            "/workspace/native/zero_lexer_parser.c",
            "/workspace/native/zero_verify_native.c",
            "/workspace/native/zero_codegen_native.c",
            "-o",
            "/workspace/native/zeroc",
            "-ldl",
            "-lm",
        ],
        check=True,
    )

    out_dir = Path("/tmp/bench_cuda")
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in ("swiglu", "swiglu_bf16", "add_rms", "softmax", "softmax_vec4", "gemm", "gemm_wmma", "flash_attn_v2"):
        subprocess.run(
            [
                "/workspace/native/zeroc",
                "build",
                f"/workspace/kernels/{k}.zero",
                "--target",
                "cuda:sm90",
                "--out",
                str(out_dir),
            ],
            check=True,
        )

    # 2. Compile real CUDA benchmark binary with nvcc -arch=sm_90
    subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-O3",
            "-arch=sm_90",
            "--ftz=false",
            "--prec-div=true",
            "--prec-sqrt=true",
            "--fmad=false",
            f"-I{out_dir}",
            "/workspace/benchmarks/cuda_bench.cu",
            str(out_dir / "swiglu.sm90.cu"),
            str(out_dir / "swiglu_bf16.sm90.cu"),
            str(out_dir / "add_rms.sm90.cu"),
            str(out_dir / "softmax.sm90.cu"),
            str(out_dir / "softmax_vec4.sm90.cu"),
            str(out_dir / "gemm.sm90.cu"),
            str(out_dir / "gemm_wmma.sm90.cu"),
            str(out_dir / "flash_attn_v2.sm90.cu"),
            "-o",
            str(out_dir / "cuda_bench"),
        ],
        check=True,
    )

    proc = subprocess.run([str(out_dir / "cuda_bench")], capture_output=True, text=True, check=True)
    zero_rows = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip().startswith("{")]

    # 3. Same-GPU PyTorch eager baseline for apples-to-apples comparison
    torch.cuda.synchronize()
    pt_results = {}
    g = torch.full((4194304,), 0.5, device="cuda", dtype=torch.float32)
    u = torch.full((4194304,), 1.25, device="cuda", dtype=torch.float32)
    for _ in range(10):
        _ = torch.nn.functional.silu(g) * u
    torch.cuda.synchronize()
    times = []
    for _ in range(50):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        _ = torch.nn.functional.silu(g) * u
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    pt_results["swiglu_pytorch_eager_ms"] = round(times[len(times) // 2], 4)

    return {"zero_cuda_sm90": zero_rows, "pytorch_same_gpu": pt_results}


@APP.local_entrypoint()
def main() -> None:
    res = run_h100_benchmarks.remote()
    out_file = REPO_ROOT / "benchmarks" / "results_h100.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
