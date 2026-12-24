# Scope, Trusted Computing Base & Limitations (v0.6.1)

Zero v0.6.1 prioritizes mathematical soundness, multi-vendor portability, true self-hosting, prebuilt native binary distribution (`zeroc` for Linux x86_64, macOS arm64, Windows x86_64 with `SHA256SUMS.txt` and GitHub Build Provenance Attestations), and zero-dependency native output across NVIDIA CUDA (`sm_90` / `sm_90a` / `sm_100`), AMD ROCm HIP (`gfx942`), Apple Silicon Metal (MSL 3.1), Vulkan 1.2 SPIR-V, and portable CPU C11.

## Trusted Computing Base (TCB)
A passing `zero check`, `zeroc check`, or Stage-3 `zc_s3_gen2 check` report establishes that the modeled safety obligations are `UNSAT` under Zero's verification encoding. The TCB includes:
- Zero's AST frontend, typed IR lowering, SMT obligation generator, outward-rounded binary32 interval analyzer, and multi-vendor code emitters.
- The Z3 SMT solver (`z3-solver` / dynamic `libz3`).
- Downstream native vendor compilers (`nvcc`, `hipcc`, `xcrun metal`, `glslangValidator`, `gcc`/`clang`/`rustc`) and hardware drivers.

## Explicit v0.6.0 Scope & Limitations
- **Data types:** `f32`, `bf16`, and `fp16` tensor storage with strict `f32` register accumulation, plus aligned 128-bit `float4` and 64-bit packed `bf16`/`fp16` coalesced `load4`/`store4`. FP8 (`e4m3`/`e5m2`) and INT4/INT8 quantized storage remain planned for v0.7+.
- **Hardware Tensor & Matrix Cores (`mma_tile16` & `mma_tile64x128`):**
  - v0.6.0 ships Z3-verified `64x128x64` (`mma_tile64x128`) lowering across all 3 compiler stages: native Hopper `sm_90a` `wgmma.mma_async.sync.aligned.m64n128k16` with overlapped 3-stage `cp.async.cg.shared.global.L2::128B` + 128B swizzled dynamic SMEM, NVIDIA `sm_90`/`sm_100` `ldmatrix.x4` + `mma.sync.aligned.m16n8k16`, AMD CDNA3 `gfx942` double-buffered 24 KiB LDS + `uint4` loads + MFMA, Apple Silicon Metal 3.1 `simdgroup_float8x8`, Vulkan SPIR-V, and CPU C11.
  - On physical **NVIDIA H100 80GB HBM3** ([`benchmarks/results_h100.json`](benchmarks/results_h100.json)), `gemm_wgmma_64x128` passes full-matrix parity against `torch.matmul` (`max_abs_err = 1.9e-5`) and reaches **293.2 TFLOPS** (`2048^3`, **60.0% of cuBLAS**, **11.0x** vs v0.5 `gemm_wmma`) and **349.3 TFLOPS** (`4096^3`, **47.0% of cuBLAS**). Pushing toward 80–90%+ of cuBLAS on large matrices requires 2-warpgroup `128x256` tiles + TMA (`cp.async.bulk.tensor`) + L2 CTA swizzling (planned for v0.7.0).
- **Compiler Stages (All 3 Stages Feature-Aligned for Core & MMA Kernels):**
  - **Stage-0 (Python `zero`)** and **Stage-2 (Standalone C11 `native/zeroc` + `libz3`, zero Python):** Verify and emit all 15 LLM kernels across all 6 hardware targets, including `mma_tile16`, `mma_tile64x128`, 2D shared memory, cross-thread race freedom (`Z1402`), `block_sum`/`block_max`, and contractive-affine loop bounds (`flash_attn_v2`).
  - **Stage-3 (Self-Hosted `compiler/zero_stage3.zero`, written 100% in Zero):** Achieves true 0-byte-diff fixed-point self-hosting (`Gen2 == Gen3`) under Clang ASan/UBSan `-Wall -Wextra -Werror`, proves `Z1001`/`Z1102`–`Z1104`/`Z1301`/`Z1302`/`Z1401`/`Z1402` (both intra-phase and loop-backedge 2D shared-memory races)/`Z1502` via `libz3`, and compiles 1D, 2D shared-memory, `mma_tile16`, and `mma_tile64x128` kernels across all 5 vendor compilers (`nvcc sm_90/sm_90a/sm_100`, `hipcc gfx942`, Apple Metal 3.1, Vulkan SPIR-V, and C11).
- **Autodiff (`zero grad`):** Differentiates elementwise and guarded pointwise kernels automatically into verifiable `.zero` backward kernels; cross-thread reduction backward synthesis (`block_sum`/`block_max` adjoints) is planned next.
- **Conditional verification:** Data-dependent preconditions (`bounded(x, ...)`) and pointer alignment are recorded explicitly as `VERIFIED_CONDITIONAL` in `*.verify.json`. Generated host launchers enforce scalar preconditions, finiteness, alignment (`rc=2`), and non-aliasing (`rc=6`) before dispatch.
- **Measured Silicon vs. Vendor-Compiler Verification:**
  - **Physically benchmarked on silicon:** NVIDIA **H100 80GB HBM3** ([`benchmarks/results_h100.json`](benchmarks/results_h100.json)) and x86_64/Windows host CPUs.
  - **Vendor-compiler verified in CI (awaiting physical silicon timings):** NVIDIA **Blackwell B200 (`sm_100`)**, AMD **MI300X (`gfx942`)**, Apple Silicon **M1–M4 (`metal3.1`)**, and **Vulkan 1.2 SPIR-V** — tracked in [Issue #2](https://github.com/Tbench-AI/zero/issues/2). We never publish synthetic or extrapolated GPU numbers.
