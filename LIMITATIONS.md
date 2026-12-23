# Scope, Trusted Computing Base & Limitations (v0.5.0)

Zero v0.5.0 prioritizes mathematical soundness, multi-vendor portability, and zero-dependency native output across NVIDIA CUDA (`sm_90`/`sm_100`), AMD ROCm HIP (`gfx942`), Apple Silicon Metal (MSL 3.1), Vulkan 1.2 SPIR-V, and portable CPU C11.

## Trusted Computing Base (TCB)
A passing `zero check` or `zeroc check` report establishes that the modeled safety obligations are `UNSAT` under Zero's verification encoding. The TCB includes:
- Zero's AST frontend, typed IR lowering, SMT obligation generator, outward-rounded binary32 interval analyzer, and multi-vendor code emitters.
- The Z3 SMT solver (`z3-solver` / dynamic `libz3`).
- Downstream native vendor compilers (`nvcc`, `hipcc`, `xcrun metal`, `glslangValidator`, `gcc`/`clang`/`rustc`) and hardware drivers.

## Explicit v0.5.0 Scope & Limitations
- **Data types:** `f32`, `bf16`, and `fp16` tensor storage with strict `f32` register accumulation, plus aligned 128-bit `float4` and 64-bit packed `bf16`/`fp16` coalesced `load4`/`store4`. FP8 (`e4m3`/`e5m2`) and INT4/INT8 quantized storage remain planned for v0.6+.
- **Hardware Tensor & Matrix Cores (`mma_tile16`):** v0.5.0 ships Z3-verified 16x16x16 Tensor/Matrix Core tiles (`nvcuda::wmma` on NVIDIA CUDA, `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k` on AMD CDNA3, `metal::simdgroup_float8x8` on Apple Silicon, workgroup-cooperative matmul on Vulkan/CPU). Reaching peak Hopper/Blackwell roofline (90%+ of cuBLAS/CUTLASS) additionally requires async TMA/WGMMA multi-stage software pipelining, larger tile shapes (`64x128x64`), and warp-specialized epilogues — planned for v0.6+.
- **Compiler Stages (Honest Distinction):**
  - **Stage-0 (Python `zero`)** and **Stage-2 (Standalone C11 `native/zeroc` + `libz3`, zero Python):** Both verify and emit the full 14-kernel suite across all 6 targets, including `mma_tile16`, 2D shared memory, cross-thread race freedom (`Z1402`), `block_sum`/`block_max`, and contractive-affine loop bounds (`flash_attn_v2`).
  - **Stage-3 (Self-Hosted `compiler/zero_stage3.zero`, written 100% in Zero):** Achieves true 0-byte-diff fixed-point self-hosting (`Gen2 == Gen3`) for the Tier-1 host language, proves `Z1001`/`Z1301`/`Z1302`/`Z1401`/`Z1102`–`Z1104` via `libz3`, and AST-compiles 1D elementwise/loop `@kernel`s (verified on both `swiglu.zero` and `adamw.zero` across all 5 vendor compilers). Full parity with Stage-2's 2D shared-memory race checker and `mma_tile16` inside `zero_stage3.zero` is ongoing.
- **Autodiff (`zero grad`):** Differentiates elementwise and guarded pointwise kernels automatically into verifiable `.zero` backward kernels; cross-thread reduction backward synthesis (`block_sum`/`block_max` adjoints) is planned next.
- **Conditional verification:** Data-dependent preconditions (`bounded(x, ...)`) and pointer alignment are recorded explicitly as `VERIFIED_CONDITIONAL` in `*.verify.json`. Generated host launchers enforce scalar preconditions, finiteness, alignment (`rc=2`), and non-aliasing (`rc=6`) before dispatch.
- **CI compilation vs. live GPU silicon benchmarks:** Compiling all 14 kernels under real `nvcc 12.8`, `hipcc` ROCm 6.4.3, `xcrun metal -std=metal3.1`, `glslangValidator --target-env vulkan1.2`, Clang ASan/UBSan, PyTorch `torch.compile(fullgraph=True)`, and Rust `cargo test` proves real vendor-compiler compatibility and CPU numerical parity. Live H100/B200/MI300X/M3 runtime latency and TFLOPS/GB/s numbers must be measured on physical GPU silicon (runnable via `benchmarks/modal_gpu_bench.py`, `benchmarks/cuda_bench.cu`, `benchmarks/hip_bench.hip`; tracked in Issue #2). We do not publish synthetic or unmeasured GPU speedups.
