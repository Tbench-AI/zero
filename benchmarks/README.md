# Tbench Zero Real Hardware GPU Benchmarks

Zero publishes **only measured hardware numbers** — never synthetic estimates. This directory contains reproducible, zero-mock GPU benchmark harnesses that compile and time actual `zeroc`-emitted kernels across NVIDIA CUDA, AMD ROCm HIP, and Apple Silicon Metal, verifying numerical accuracy before reporting timings.

## 1. NVIDIA H100 / B200 (One-Command Modal Run or Direct `nvcc`)

### Via Modal (`benchmarks/modal_gpu_bench.py`)
```bash
pip install modal
modal run benchmarks/modal_gpu_bench.py
```

### Direct on any NVIDIA GPU / Vast.ai Pod (`benchmarks/cuda_bench.cu`)
```bash
cc -std=c11 -O2 -Wall -Wextra -Werror \
  native/zeroc.c native/zero_lexer_parser.c native/zero_verify_native.c native/zero_codegen_native.c \
  -o native/zeroc -ldl -lm

for k in swiglu add_rms softmax gemm; do
  ./native/zeroc build "kernels/${k}.zero" --target cuda:sm90 --out bench_cuda
done

nvcc -std=c++17 -O3 -arch=sm_90 --ftz=false --prec-div=true --prec-sqrt=true --fmad=false \
  -Ibench_cuda benchmarks/cuda_bench.cu \
  bench_cuda/swiglu.sm90.cu bench_cuda/add_rms.sm90.cu bench_cuda/softmax.sm90.cu bench_cuda/gemm.sm90.cu \
  -o bench_cuda/cuda_bench
./bench_cuda/cuda_bench
```

## 2. AMD Instinct MI300X (`benchmarks/hip_bench.hip`)
```bash
for k in swiglu add_rms softmax gemm; do
  ./native/zeroc build "kernels/${k}.zero" --target hip:gfx942 --out bench_hip
done

/opt/rocm/bin/hipcc -std=c++17 -O3 --offload-arch=gfx942 -fno-fast-math -ffp-contract=off \
  -Ibench_hip benchmarks/hip_bench.hip \
  bench_hip/swiglu.gfx942.hip bench_hip/add_rms.gfx942.hip bench_hip/softmax.gfx942.hip bench_hip/gemm.gfx942.hip \
  -o bench_hip/hip_bench
./bench_hip/hip_bench
```

## 3. Apple Silicon M1 / M2 / M3 / M4 (`benchmarks/metal_bench.mm`)
```bash
./native/zeroc build kernels/swiglu.zero --target metal:apple --out bench_metal
xcrun -sdk macosx metal -std=metal3.1 -c bench_metal/swiglu.metal -o bench_metal/swiglu.air
xcrun -sdk macosx metallib bench_metal/swiglu.air -o bench_metal/swiglu.metallib
clang++ -std=c++17 -O3 -fobjc-arc benchmarks/metal_bench.mm -framework Metal -framework Foundation -o bench_metal/metal_bench
./bench_metal/metal_bench bench_metal/swiglu.metallib
```
