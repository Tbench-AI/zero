# Scope, Trusted Computing Base & Limitations (v0.1)

Zero v0.1 is deliberately scoped for soundness, readability, and cross-vendor correctness before expanding into tensor-core/MFMA code generation.

## Trusted Computing Base (TCB)
A passing `zero check` report establishes that the modeled safety obligations are `UNSAT` under Zero's verification encoding. The TCB includes:
- Zero's AST frontend, typed IR lowering, SMT obligation generator, and code emitters.
- The Z3 SMT solver (`z3-solver`).
- Downstream native compilers (`nvcc`, `hipcc`, `gcc`/`clang`/`cl`) and GPU drivers.

## Explicit v0.1 Limitations
- **Data types:** `f32` storage and accumulation only in v0.1 (`bf16`/`fp16` storage with `f32` accumulation planned for v0.2).
- **Kernels:** Initial reference kernels are FP32 fused residual RMSNorm (`add_rms.zero`) and scalar-tiled FP32 GEMM (`gemm.zero`). Reaching Tensor Core / AMD MFMA peak throughput requires dedicated matrix-instruction lowering (planned for v0.4+).
- **Conditional verification:** Data-dependent preconditions (`bounded(x, 1024.0)`) and pointer 16-byte alignment are recorded explicitly as `VERIFIED_CONDITIONAL` in `*.verify.json`. Generated host launchers validate scalar preconditions and pointer alignment before kernel dispatch.
- **Container CI vs. hardware execution:** Compiling `.cu` and `.hip` inside NVIDIA CUDA and AMD ROCm Docker images proves cross-vendor syntax and target compilation compatibility; runtime GPU numerical and roofline throughput numbers must always be measured and published separately on real H100/B200 and MI300X hardware.
