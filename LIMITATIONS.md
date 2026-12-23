# Scope, Trusted Computing Base & Limitations (v0.2)

Zero v0.2 prioritizes mathematical soundness, multi-vendor portability, and zero-dependency native output across NVIDIA CUDA, AMD ROCm HIP, Apple Silicon Metal, Vulkan SPIR-V, and CPU C11.

## Trusted Computing Base (TCB)
A passing `zero check` report establishes that the modeled safety obligations are `UNSAT` under Zero's verification encoding. The TCB includes:
- Zero's AST frontend, typed IR lowering, SMT obligation generator, outward-rounded interval analyzer, and multi-vendor code emitters.
- The Z3 SMT solver (`z3-solver`).
- Downstream native vendor compilers (`nvcc`, `hipcc`, `xcrun metal`, `glslangValidator`, `gcc`/`clang`/`zig cc`/`cl`) and hardware drivers.

## Explicit v0.2 Scope & Limitations
- **Data types:** `f32`, `bf16`, and `fp16` tensor storage with `f32` register accumulation. FP8 (`e4m3`/`e5m2`) and INT4/INT8 quantized storage are planned for v0.3+.
- **Matrix engines:** Current GEMM and attention kernels compile to portable scalar/vector SIMT loops across all 6 backends. Reaching peak Tensor Core (`mma`/`wgmma`), AMD CDNA MFMA, and Apple `simdgroup_matrix` throughput requires verified `mma_tile` lowering (planned for v0.3+).
- **Autodiff (`zero grad`):** Currently differentiates elementwise and guarded pointwise kernels automatically into verifiable `.zero` backward kernels; cross-thread reduction backward synthesis (`block_sum`/`block_max` adjoints) is planned next.
- **Stage-0 compiler host:** The `.zero` kernels execute as pure native GPU/CPU code with zero Python runtime dependency (`runtime/zero_tensor.c` + emitted `.cu`/`.hip`/`.metal`/`.comp`/`.c`). The Stage-0 compiler CLI itself currently runs on Python + `z3-solver`; Stage-1 native Zero Host Language and native compiler binary (`zero-native`) are actively under development.
- **Conditional verification:** Data-dependent preconditions (`bounded(x, ...)`) and pointer alignment are recorded explicitly as `VERIFIED_CONDITIONAL` in `*.verify.json`. Generated host launchers enforce scalar preconditions, finiteness, alignment, and non-aliasing before dispatch.
- **CI compilation vs. live GPU benchmarks:** Compiling all 10 kernels under real `nvcc`, `hipcc`, `xcrun metal`, `glslangValidator`, and Clang ASan/UBSan proves real vendor-compiler compatibility; live H100/B200/MI300X runtime latency and roofline numbers must always be measured on physical hardware (tracked in Issue #2).
