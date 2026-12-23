---
name: tbench-zero-kernel-authoring
description: Write, Z3-prove, compile to CUDA/ROCm/Metal/Vulkan/C11, and integrate GPU kernels with PyTorch (`torch.library.custom_op`) or Rust (`tbench-zero` crate) using Tbench Zero.
---

# Tbench Zero Kernel Authoring & Verification Skill

Follow this exact 5-step loop whenever authoring or modifying a GPU kernel in Tbench Zero:

## Step 1: Write the Contract Before the Body
Always declare explicit shape, alignment, divisibility, and numeric finiteness preconditions at the top of `@kernel`:
- Bound symbolic dimensions (`requires(N > 0 and D > 0 and D <= 16384)`).
- Bound input tensor magnitudes (`requires(bounded(x, 32.0))`) so Z3 can prove IEEE-754 binary32 overflow-freedom.
- For `load4`/`store4`, require trailing dim divisibility by `4 * block_x` (e.g., `requires(D % 1024 == 0)`).
- For `mma_tile16`, use `block=(64,)` (portable across 32-lane CUDA/Metal and 64-lane AMD CDNA3 wavefronts) and `requires(M % 16 == 0 and N % 16 == 0 and K % 16 == 0)`.

## Step 2: Run Z3 Formal Verification Across All 6 Targets
Run:
```bash
zero check kernels/<name>.zero --target all --json
```
Or, for sub-50ms native verification with zero Python startup overhead:
```bash
./native/zeroc check kernels/<name>.zero --target all --json
```
Inspect any `Z1001`–`Z1502` counterexample and fix the kernel or `requires(...)` until `"passed": true` on all 6 targets (`cuda:sm90`, `cuda:sm100`, `hip:gfx942`, `metal:apple`, `vulkan:spirv`, `cpu:c11`).

## Step 3: Differential Test Under Both Warp=32 and Wavefront=64
Run:
```bash
zero test kernels/<name>.zero --backend auto --cpu-subgroup 32
zero test kernels/<name>.zero --backend auto --cpu-subgroup 64
```

## Step 4: Drop Into PyTorch or Rust
- **PyTorch (eager + `torch.compile(fullgraph=True)`):**
  ```python
  from tbench_zero import load_torch_op
  op = load_torch_op("kernels/gemm_wmma.zero")  # Z3-verifies, compiles, registers torch.library.custom_op
  out = op(a_bf16, b_bf16)
  ```
- **Rust FFI:**
  ```bash
  zero build kernels/gemm_wmma.zero --target cpu:c11 --out dist_build
  TBENCH_ZERO_BUILD_DIR=$PWD/dist_build cargo test --manifest-path bindings/rust/tbench-zero/Cargo.toml
  ```

## Step 5: Benchmark Honestly on Target Hardware
Never fabricate GPU TFLOPs or bandwidth numbers. Use `benchmarks/cuda_bench.cu` (NVIDIA), `benchmarks/hip_bench.hip` (AMD ROCm), or `benchmarks/modal_gpu_bench.py` (cloud H100) to record real `cudaEventRecord` / `hipEventRecord` measurements after numerical verification passes.
