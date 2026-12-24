"""One-command real NVIDIA H100 / B200 GPU benchmark + Linux Stage-3 bootstrap runner via Modal.

Provides two Modal functions:
  1. `verify_stage2_stage3_linux` (CPU-only): compiles Stage-2 native `zeroc` under Clang ASan/UBSan,
     runs Stage-3 fixed-point self-hosting (`Gen1 -> Gen2 -> Gen3`, 0-byte diff), verifies & builds
     `swiglu`, `adamw`, `gemm`, `gemm_wmma`, `gemm_wgmma_64x128` via self-hosted `zc_s3_gen2`, checks
     negative Z3 rejections (`Z1001`, `Z1401`, `Z1301`, `Z1302`, `Z1402`, `Z1502`), and compiles all
     CUDA targets with `nvcc -arch=sm_90`, `-arch=sm_90a` (Hopper WGMMA), and `-arch=sm_100`.
  2. `run_h100_benchmarks` (physical NVIDIA H100): verifies full-matrix numerical parity against
     PyTorch / cuBLAS (`torch.matmul`) for both `-arch=sm_90` and `-arch=sm_90a` native Hopper WGMMA,
     then times every Zero kernel and apples-to-apples PyTorch / cuBLAS baseline on the same H100.

Usage (requires `pip install modal && modal token new`):
    modal run benchmarks/modal_gpu_bench.py              # run full Linux verify + H100 benchmarks
    modal run benchmarks/modal_gpu_bench.py --verify-only  # cheap CPU-only Stage-2/3 + nvcc check
"""

from __future__ import annotations

import ctypes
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
    .add_local_dir(str(REPO_ROOT / "compiler"), "/workspace/compiler")
    .add_local_dir(str(REPO_ROOT / "kernels"), "/workspace/kernels")
    .add_local_dir(str(REPO_ROOT / "examples"), "/workspace/examples")
    .add_local_dir(str(REPO_ROOT / "tests"), "/workspace/tests")
    .add_local_dir(str(REPO_ROOT / "benchmarks"), "/workspace/benchmarks")
)

BENCH_KERNELS = (
    "swiglu",
    "swiglu_bf16",
    "add_rms",
    "softmax",
    "softmax_vec4",
    "gemm",
    "gemm_wmma",
    "gemm_wgmma_64x128",
    "flash_attn_v2",
)


def _run(cmd: list[str] | str, *, shell: bool = False, env: dict | None = None) -> str:
    p = subprocess.run(cmd, shell=shell, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={p.returncode}): {cmd}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p.stdout


@APP.function(image=CUDA_IMAGE, cpu=4, timeout=600)
def verify_stage2_stage3_linux() -> dict:
    """Cheap CPU-only Linux verification of Stage-2 zeroc, Stage-3 Gen2==Gen3, and nvcc sm_90/sm_90a/sm_100."""
    import os

    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "detect_leaks=0"

    script = r"""set -euo pipefail
cd /workspace

# 1. Build Stage-2 zeroc under Clang ASan/UBSan (-std=c11 -Wall -Wextra -Werror)
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
  native/zeroc.c native/zero_lexer_parser.c native/zero_verify_native.c native/zero_codegen_native.c \
  -o /tmp/zeroc -ldl -lm -lstdc++
/tmp/zeroc version

# 2. Build all 15 kernels with Stage-2 zeroc + Clang ASan/UBSan check on generated C11
mkdir -p /tmp/s2_dist
for k in kernels/*.zero; do
  /tmp/zeroc build "$k" --target all --out /tmp/s2_dist
done
for cfile in /tmp/s2_dist/*.c; do
  clang -std=c11 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined \
    -I/tmp/s2_dist -c "$cfile" -o "${cfile%.c}.o"
done

# 3. Stage-3 TRUE FIXED-POINT SELF-HOSTING BOOTSTRAP (Gen1 -> Gen2 -> Gen3, 0-byte diff)
/tmp/zeroc compile compiler/zero_stage3.zero -o /tmp/zc_s3_gen1 --cc clang --runtime runtime
/tmp/zc_s3_gen1
/tmp/zc_s3_gen1 compile compiler/zero_stage3.zero /tmp/stage3_gen2.c
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Iruntime \
  /tmp/stage3_gen2.c runtime/zero_tensor.c runtime/zero_std.c runtime/zero_dist.c \
  -o /tmp/zc_s3_gen2 -ldl -lpthread -lm -lstdc++
/tmp/zc_s3_gen2 compile compiler/zero_stage3.zero /tmp/stage3_gen3.c
diff -u /tmp/stage3_gen2.c /tmp/stage3_gen3.c
echo "GEN2_EQ_GEN3=OK"

# 4. Stage-3 Gen2 checks & builds 1D, 2D shared-mem, mma_tile16, and mma_tile64x128 kernels
s3_must_fail() {
  local code="$1"; shift
  local out
  if out=$("$@" 2>&1); then
    echo "ERROR: Stage-3 expected [$code] failure but succeeded: $*" >&2
    echo "$out" >&2
    exit 1
  fi
  if ! echo "$out" | grep -q "$code"; then
    echo "ERROR: Stage-3 expected [$code] from $*, got:" >&2
    echo "$out" >&2
    exit 1
  fi
}

cat <<'EOF' > /tmp/neg_race.zero
T: const = 16
@kernel(grid=(1,), block=(T,))
def race_test(x: In[f32, T], y: Out[f32, T]):
    requires(bounded(x, 1.0))
    s = shared(f32, T)
    t = tid(0)
    s[t] = x[t]
    y[t] = s[(t + 1) % T]
EOF

cat <<'EOF' > /tmp/neg_backedge.zero
T: const = 16
@kernel(grid=(1,), block=(T,))
def backedge_race(x: In[f32, T], y: Out[f32, T]):
    requires(bounded(x, 1.0))
    s = shared(f32, T)
    t = tid(0)
    for it in range(0, 4, 1):
        s[t] = x[t]
        sync_threads()
        y[t] = s[(t + 1) % T]
EOF

cat <<'EOF' > /tmp/neg_mma64.zero
TM: const = 64
TN: const = 128
@kernel(grid=(ceildiv(N, TN), ceildiv(M, TM)), block=(128,))
def bad_mma64(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 1024 and M % 64 == 0 and N % 128 == 0 and K % 32 == 0)
    requires(bounded(A, 4.0) and bounded(B, 4.0))
    mma_tile64x128(C, A, B, bid(1) * TM, bid(0) * TN, K)
EOF

/tmp/zc_s3_gen2 check kernels/swiglu.zero
/tmp/zc_s3_gen2 check kernels/adamw.zero
/tmp/zc_s3_gen2 check kernels/gemm.zero
/tmp/zc_s3_gen2 check kernels/gemm_wmma.zero
/tmp/zc_s3_gen2 check kernels/gemm_wgmma_64x128.zero
s3_must_fail Z1001 /tmp/zc_s3_gen2 check examples/unsafe_bounds.zero
s3_must_fail Z1401 /tmp/zc_s3_gen2 check examples/unsafe_barrier.zero
s3_must_fail Z1301 /tmp/zc_s3_gen2 check examples/unsafe_epsilon.zero
s3_must_fail Z1302 /tmp/zc_s3_gen2 check examples/unsafe_exp_overflow.zero
s3_must_fail Z1402 /tmp/zc_s3_gen2 check /tmp/neg_race.zero
s3_must_fail Z1402 /tmp/zc_s3_gen2 check /tmp/neg_backedge.zero
s3_must_fail Z1502 /tmp/zc_s3_gen2 check /tmp/neg_mma64.zero

mkdir -p /tmp/s3_dist
for k in swiglu adamw gemm gemm_wmma gemm_wgmma_64x128; do
  /tmp/zc_s3_gen2 build "kernels/${k}.zero" /tmp/s3_dist
done
for cfile in /tmp/s3_dist/*.c; do
  clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
    -I/tmp/s3_dist -c "$cfile" -o "${cfile%.c}.o"
done

# 5. nvcc compile checks across sm_90, sm_90a (Hopper WGMMA), and sm_100
for dir in /tmp/s2_dist /tmp/s3_dist; do
  for f in "$dir"/*.sm90.cu; do
    [ -f "$f" ] || continue
    nvcc -std=c++17 -O3 -arch=sm_90 --ftz=false --prec-div=true --prec-sqrt=true --fmad=false -c "$f" -o "${f%.cu}.o"
  done
  if [ -f "$dir/gemm_wgmma_64x128.sm90.cu" ]; then
    nvcc -std=c++17 -O3 -arch=sm_90a --ftz=false --prec-div=true --prec-sqrt=true --fmad=false \
      -c "$dir/gemm_wgmma_64x128.sm90.cu" -o "$dir/gemm_wgmma_64x128.sm90a.o"
  fi
  for f in "$dir"/*.sm100.cu; do
    [ -f "$f" ] || continue
    nvcc -std=c++17 -O3 -arch=sm_100 --ftz=false --prec-div=true --prec-sqrt=true --fmad=false -c "$f" -o "${f%.cu}.o"
  done
done
echo "ALL_LINUX_STAGE2_STAGE3_NVCC_CHECKS=PASS"
"""
    out = _run(["bash", "-c", script], env=env)
    return {"passed": True, "stdout_tail": out.splitlines()[-25:]}


@APP.function(image=CUDA_IMAGE, gpu="H100", timeout=600)
def run_h100_benchmarks() -> dict:
    """Run full-matrix parity tests + physical H100 timings for Zero vs PyTorch / cuBLAS."""
    import torch

    # 1. Build standalone native zeroc (zero Python runtime)
    _run(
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
            "/tmp/zeroc",
            "-ldl",
            "-lm",
            "-lstdc++",
        ]
    )

    out_dir = Path("/tmp/bench_cuda")
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in BENCH_KERNELS:
        _run(
            [
                "/tmp/zeroc",
                "build",
                f"/workspace/kernels/{k}.zero",
                "--target",
                "cuda:sm90",
                "--out",
                str(out_dir),
            ]
        )

    cu_files = [str(out_dir / f"{k}.sm90.cu") for k in BENCH_KERNELS]

    # 2. Build shared libraries for full-matrix PyTorch parity verification (both sm_90 and sm_90a WGMMA)
    parity_results: dict[str, dict] = {}
    parity_failures: list[str] = []
    for arch in ("sm_90", "sm_90a"):
        so_path = str(out_dir / f"libzero_{arch}.so")
        _run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                f"-arch={arch}",
                "--ftz=false",
                "--prec-div=true",
                "--prec-sqrt=true",
                "--fmad=false",
                "-Xcompiler",
                "-fPIC",
                "-shared",
                f"-I{out_dir}",
                *cu_files,
                "-o",
                so_path,
            ]
        )
        lib = ctypes.CDLL(so_path)
        fn_wgmma = lib.zero_launch_gemm_wgmma_64x128
        fn_wgmma.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        fn_wgmma.restype = ctypes.c_int

        torch.manual_seed(42)
        M, N, K = 512, 512, 512
        a = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        b = (torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        c_zero = torch.empty((M, N), device="cuda", dtype=torch.float32)
        rc = fn_wgmma(M, N, K, a.data_ptr(), b.data_ptr(), c_zero.data_ptr(), 0)
        torch.cuda.synchronize()
        c_ref = torch.matmul(a.float(), b.float())
        diff = (c_zero - c_ref).abs()
        max_err = float(diff.max().item())
        mean_err = float(diff.mean().item())
        passed = (rc == 0) and (max_err < 1e-2)
        entry: dict = {
            "shape": f"{M}x{N}x{K}",
            "rc": int(rc),
            "max_abs_err": round(max_err, 6),
            "mean_abs_err": round(mean_err, 6),
            "passed": passed,
        }
        if not passed:
            entry["c_zero_4x4"] = [[round(float(v), 5) for v in row] for row in c_zero[:4, :4].cpu().tolist()]
            entry["c_ref_4x4"] = [[round(float(v), 5) for v in row] for row in c_ref[:4, :4].cpu().tolist()]
            parity_failures.append(f"{arch}: rc={rc}, max_abs_err={max_err:.6f}")
        parity_results[f"gemm_wgmma_64x128_{arch}"] = entry

        # Also check gemm_wmma (mma_tile16) full-matrix parity on sm_90
        if arch == "sm_90":
            fn_wmma = lib.zero_launch_gemm_wmma
            fn_wmma.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn_wmma.restype = ctypes.c_int
            c_wmma = torch.empty((M, N), device="cuda", dtype=torch.float32)
            rc_w = fn_wmma(M, N, K, a.data_ptr(), b.data_ptr(), c_wmma.data_ptr(), 0)
            torch.cuda.synchronize()
            diff_w = (c_wmma - c_ref).abs()
            max_err_w = float(diff_w.max().item())
            mean_err_w = float(diff_w.mean().item())
            parity_results["gemm_wmma_sm_90"] = {
                "shape": f"{M}x{N}x{K}",
                "rc": int(rc_w),
                "max_abs_err": round(max_err_w, 6),
                "mean_abs_err": round(mean_err_w, 6),
                "passed": (rc_w == 0) and (max_err_w < 1e-2),
            }

    # 3. Compile & run cuda_bench under BOTH -arch=sm_90 (mma.sync) and -arch=sm_90a (Hopper WGMMA)
    bench_outputs: dict[str, list[dict]] = {}
    for arch in ("sm_90", "sm_90a"):
        bin_path = str(out_dir / f"cuda_bench_{arch}")
        _run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                f"-arch={arch}",
                "--ftz=false",
                "--prec-div=true",
                "--prec-sqrt=true",
                "--fmad=false",
                f"-I{out_dir}",
                "/workspace/benchmarks/cuda_bench.cu",
                *cu_files,
                "-o",
                bin_path,
            ]
        )
        out = _run([bin_path])
        bench_outputs[arch] = [
            json.loads(line) for line in out.strip().splitlines() if line.strip().startswith("{")
        ]

    # 4. Same-GPU PyTorch eager & cuBLAS baselines
    def time_cuda(fn, warmup: int = 10, iters: int = 40) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        times.sort()
        return times[len(times) // 2]

    pt_results: dict[str, dict] = {}

    g = torch.full((4194304,), 0.5, device="cuda", dtype=torch.float32)
    u = torch.full((4194304,), 1.25, device="cuda", dtype=torch.float32)
    ms = time_cuda(lambda: torch.nn.functional.silu(g) * u)
    pt_results["swiglu_f32_N4194304"] = {
        "median_ms": round(ms, 4),
        "gb_s": round((4194304 * 12.0 / (ms / 1e3)) / 1e9, 2),
    }

    gb = torch.full((4194304,), 0.5, device="cuda", dtype=torch.bfloat16)
    ub = torch.full((4194304,), 1.25, device="cuda", dtype=torch.bfloat16)
    ms = time_cuda(lambda: torch.nn.functional.silu(gb) * ub)
    pt_results["swiglu_bf16_N4194304"] = {
        "median_ms": round(ms, 4),
        "gb_s": round((4194304 * 6.0 / (ms / 1e3)) / 1e9, 2),
    }

    x = torch.full((4096, 4096), 0.25, device="cuda", dtype=torch.float32)
    ms = time_cuda(lambda: torch.softmax(x, dim=-1))
    pt_results["softmax_f32_4096x4096"] = {
        "median_ms": round(ms, 4),
        "gb_s": round((2 * 4096 * 4096 * 4.0 / (ms / 1e3)) / 1e9, 2),
    }

    for sz in (2048, 4096):
        a_bf = torch.randn((sz, sz), device="cuda", dtype=torch.bfloat16) * 0.25
        b_bf = torch.randn((sz, sz), device="cuda", dtype=torch.bfloat16) * 0.25
        ms = time_cuda(lambda: torch.matmul(a_bf, b_bf), warmup=10, iters=30)
        tflops = (2.0 * sz * sz * sz / (ms / 1e3)) / 1e12
        pt_results[f"cublas_bf16_gemm_{sz}"] = {
            "median_ms": round(ms, 4),
            "tflops": round(tflops, 2),
        }

    nvcc_ver = _run(["nvcc", "--version"]).strip().splitlines()[-1]
    payload = {
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "cuda_version": str(torch.version.cuda),
        "torch_version": str(torch.__version__),
        "nvcc_version": str(nvcc_ver),
        "parity_all_passed": len(parity_failures) == 0,
        "parity_failures": parity_failures,
        "parity": parity_results,
        "zero_cuda_sm90": bench_outputs["sm_90"],
        "zero_cuda_sm90a_wgmma": bench_outputs["sm_90a"],
        "pytorch_cublas_same_gpu": pt_results,
    }
    encoded = json.dumps(payload, indent=2)
    print(encoded, flush=True)
    return encoded


@APP.local_entrypoint()
def main(verify_only: bool = False, h100_only: bool = False) -> None:
    if not h100_only:
        v = verify_stage2_stage3_linux.remote()
        print("=== LINUX STAGE-2 / STAGE-3 / NVCC VERIFY ===")
        print(json.dumps(v, indent=2))
        if verify_only:
            return
    res_json = run_h100_benchmarks.remote()
    res = json.loads(res_json) if isinstance(res_json, str) else res_json
    out_file = REPO_ROOT / "benchmarks" / "results_h100.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("=== PHYSICAL H100 BENCHMARK RESULTS ===")
    print(json.dumps(res, indent=2))
    if not res.get("parity_all_passed", False):
        raise SystemExit(f"H100 parity check failed: {res.get('parity_failures')}")
