# Tbench Zero Real Hardware GPU Benchmarks

Zero publishes **only measured hardware numbers** — never synthetic estimates. This directory contains reproducible, zero-mock GPU benchmark harnesses that compile and time actual `zeroc`-emitted kernels across NVIDIA CUDA, AMD ROCm HIP, and Apple Silicon Metal, verifying full-matrix numerical parity before reporting timings.

---

## Measured Physical Silicon Results: NVIDIA H100 80GB HBM3 (`v0.6.1`)

Captured via `modal run benchmarks/modal_gpu_bench.py --h100-only` on a physical **NVIDIA H100 80GB HBM3** (`cc 9.0`, CUDA `12.8` `nvcc` / PyTorch `2.16.0+cu132`, strict `--ftz=false --prec-div=true --prec-sqrt=true --fmad=false`). Raw JSON output is committed at [`benchmarks/results_h100.json`](results_h100.json) and published live at [tbench.in/zero](https://tbench.in/zero) and [tbench.in/blog/tbench-zero-v06-physical-h100-benchmarks](https://tbench.in/blog/tbench-zero-v06-physical-h100-benchmarks).

### 1. Full-Matrix Numerical Parity vs PyTorch / cuBLAS (`torch.matmul`, `512x512x512` BF16 -> F32)

| Zero Kernel & Target | Shape | Return Code | Max Abs Error | Mean Abs Error | Status |
|---|---|---:|---:|---:|---|
| `gemm_wgmma_64x128` (`-arch=sm_90a`, native Hopper WGMMA) | `512x512x512` | `0` | `0.000019` | `0.000002` | **PASS** (`< 1e-2`) |
| `gemm_wgmma_64x128` (`-arch=sm_90`, `ldmatrix` + `mma.sync`) | `512x512x512` | `0` | `0.000019` | `0.000002` | **PASS** (`< 1e-2`) |
| `gemm_wmma` (`-arch=sm_90`, `mma_tile16`) | `512x512x512` | `0` | `0.000019` | `0.000002` | **PASS** (`< 1e-2`) |

### 2. Measured Throughput vs Same-GPU PyTorch Eager & cuBLAS

| Kernel (Shape) | Zero `-arch=sm_90a` | Zero `-arch=sm_90` | Same-GPU PyTorch / cuBLAS | Comparison (`sm_90a`) |
|---|---:|---:|---:|---|
| **`swiglu_bf16`** (`N=4,194,304`) | **2,306.25 GB/s** (`0.0109 ms`) | 2,196.74 GB/s (`0.0115 ms`) | 1,387.01 GB/s (`0.0181 ms`) | **1.66x faster** than PyTorch eager |
| **`swiglu` F32** (`N=4,194,304`) | **1,822.55 GB/s** (`0.0276 ms`) | 1,818.34 GB/s (`0.0277 ms`) | 1,499.39 GB/s (`0.0336 ms`) | **1.22x faster** than PyTorch eager |
| **`softmax_vec4` F32** (`4096x4096`) | **2,427.26 GB/s** (`0.0553 ms`) | 2,398.12 GB/s (`0.0560 ms`) | 2,085.68 GB/s (`0.0644 ms`) | **1.16x faster** than `torch.softmax` |
| **`add_rms` F32** (`4096x4096`) | **2,512.77 GB/s** (`0.0801 ms`) | 2,508.76 GB/s (`0.0803 ms`) | *(fused 1-pass residual+RMSNorm)* | ~75% of H100 3.35 TB/s HBM3 peak |
| **`gemm_wgmma_64x128`** (`2048^3` BF16->F32) | **293.21 TFLOPS** (`0.0586 ms`) | 272.66 TFLOPS (`0.0630 ms`) | 488.95 TFLOPS (`0.0351 ms`) | **60.0% of cuBLAS** (**11.0x** vs v0.5 `gemm_wmma`) |
| **`gemm_wgmma_64x128`** (`4096^3` BF16->F32) | **349.30 TFLOPS** (`0.3935 ms`) | 331.56 TFLOPS (`0.4145 ms`) | 743.20 TFLOPS (`0.1849 ms`) | **47.0% of cuBLAS** (single-warpgroup `64x128` tile) |
| **`gemm_wmma`** (`2048^3` BF16->F32) | 26.70 TFLOPS (`0.6436 ms`) | 26.71 TFLOPS (`0.6432 ms`) | 488.95 TFLOPS (`0.0351 ms`) | Baseline 16x16x16 tile |

> **Honest Roofline Note:** On `4096^3`, a single-warpgroup `64x128x64` CTA has arithmetic intensity `42.7 FLOPs/B` (vs H100's ~295 FLOPs/B ridge point), capping unswizzled `64x128` throughput near ~350 TFLOPS. Pushing toward 80–90%+ of cuBLAS requires 2-warpgroup `128x256` tiles + TMA (`cp.async.bulk.tensor`) + L2 CTA swizzling (planned for `v0.7.0`). AMD MI300X (`gfx942`), Apple M3/M4, and Blackwell B200 (`sm_100`) compile cleanly in CI and await physical silicon runs (tracked in [Issue #2](https://github.com/Tbench-AI/zero/issues/2)).

---

## Reproducing Benchmarks

### 1. NVIDIA H100 / B200 (One-Command Modal Run or Direct `nvcc`)

#### Via Modal (`benchmarks/modal_gpu_bench.py`)
```bash
pip install modal
modal token new
modal run benchmarks/modal_gpu_bench.py --h100-only
```

#### Direct on any NVIDIA GPU (`benchmarks/cuda_bench.cu`)
```bash
cc -std=c11 -O2 -Wall -Wextra -Werror \
  native/zeroc.c native/zero_lexer_parser.c native/zero_verify_native.c native/zero_codegen_native.c \
  -o native/zeroc -ldl -lm

for k in swiglu swiglu_bf16 add_rms softmax softmax_vec4 gemm gemm_wmma gemm_wgmma_64x128 flash_attn_v2; do
  ./native/zeroc build "kernels/${k}.zero" --target cuda:sm90 --out bench_cuda
done

nvcc -std=c++17 -O3 -arch=sm_90a --ftz=false --prec-div=true --prec-sqrt=true --fmad=false \
  -Ibench_cuda benchmarks/cuda_bench.cu bench_cuda/*.sm90.cu \
  -o bench_cuda/cuda_bench
./bench_cuda/cuda_bench
```

### 2. AMD Instinct MI300X (`benchmarks/hip_bench.hip`)
```bash
for k in swiglu swiglu_bf16 add_rms softmax softmax_vec4 gemm gemm_wmma gemm_wgmma_64x128 flash_attn_v2; do
  ./native/zeroc build "kernels/${k}.zero" --target hip:gfx942 --out bench_hip
done

/opt/rocm/bin/hipcc -std=c++17 -O3 --offload-arch=gfx942 -fno-fast-math -ffp-contract=off \
  -Ibench_hip benchmarks/hip_bench.hip bench_hip/*.gfx942.hip \
  -o bench_hip/hip_bench
./bench_hip/hip_bench
```

### 3. Apple Silicon M1 / M2 / M3 / M4 (`benchmarks/metal_bench.mm`)
```bash
./native/zeroc build kernels/swiglu.zero --target metal:apple --out bench_metal
xcrun -sdk macosx metal -std=metal3.1 -c bench_metal/swiglu.metal -o bench_metal/swiglu.air
xcrun -sdk macosx metallib bench_metal/swiglu.air -o bench_metal/swiglu.metallib
clang++ -std=c++17 -O3 -fobjc-arc benchmarks/metal_bench.mm -framework Metal -framework Foundation -o bench_metal/metal_bench
./bench_metal/metal_bench bench_metal/swiglu.metallib
```

### 4. Vulkan 1.2 / Intel Xe / AMD RDNA / MoltenVK (`benchmarks/vulkan_bench.c`)
```bash
for k in swiglu softmax_vec4 add_rms; do
  ./native/zeroc build "kernels/${k}.zero" --target vulkan:spirv --out bench_vk
  glslangValidator -V --target-env vulkan1.2 "bench_vk/${k}.comp" -o "bench_vk/${k}.spv"
  spirv-val "bench_vk/${k}.spv"
done

cc -std=c11 -O3 benchmarks/vulkan_bench.c -lvulkan -lm -o bench_vk/vulkan_bench
./bench_vk/vulkan_bench bench_vk/swiglu.spv 4194304
```
