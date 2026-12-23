# Use Cases & Roadmap

## 1. Where Tbench Zero Delivers Immediate Value

### A. Machine-Checkable Proof Oracle for AI-Generated GPU Kernels
Frontier coding agents and RLVR training pipelines increasingly synthesize custom CUDA/HIP kernels. Standard unit tests routinely miss bugs that only trigger on odd tail dimensions (`M=1, K=1`), unaligned offsets, `eps=0` inputs, or divergent barriers under specific block coordinates.

Zero closes that loop:
1. An agent (or engineer) writes or edits a `.zero` kernel.
2. `zero check kernel.zero --target all --format json` returns a deterministic pass/fail verdict plus a minimal Z3 counterexample (`M=1, threadIdx.x=1, p=0`) in milliseconds.
3. Only after Z3 discharges every safety obligation does `zero build` emit deployable `.cu`, `.hip`, and `.c` code plus replayable `.smt2` proof artifacts.

### B. Single-Source NVIDIA (H100/B200) + AMD (MI300X) Portability
Porting production CUDA kernels to AMD ROCm fails on recurring architectural differences:
- Hardcoded 32-lane NVIDIA warp masks (`0xffffffffu`) dropping lanes `32..63` on AMD CDNA3 64-lane wavefronts.
- Shared-memory tile budgets that fit 64 KiB AMD LDS but exceed NVIDIA's 48 KiB static shared-memory limit (or vice versa when reduction scratch is counted).
- Divergent `__syncthreads()` assumptions masked on one vendor's warp scheduler and deadlocking on another.

Zero verifies a single `.zero` file simultaneously against `cuda:sm90`, `cuda:sm100`, `hip:gfx942`, and `cpu:c11`, and lets engineers run offline differential checks with `--cpu-subgroup 64` before touching an AMD cluster.

### C. Zero-Dependency Inference & Serving Runtimes
Compiled Zero outputs are plain C++17 (`.cu`/`.hip`) and C11 (`.c`/`.h`) files with `extern "C"` validators (`zero_validate_<kernel>`) and launchers (`zero_launch_<kernel>`). Teams building C++, Rust, Go, or PyTorch inference runtimes can vendor verified kernels directly into CMake, Cargo, or `torch.utils.cpp_extension` with zero Python or Z3 runtime dependencies.

---

## 2. Six-Layer AI/ML Ecosystem Roadmap

Zero starts as a drop-in verified kernel layer inside existing Python/PyTorch, C++, Rust, and Go stacks and expands cleanly into a full vendor-neutral AI compute stack:

| Layer / Version | Focus | Status |
|---|---|---|
| **`zero-core` (v0.1.0)** | Whitelist AST, typed IR, 6-pass Z3 + outward-rounded `f32` verifier, CUDA (`sm_90`/`sm_100`), AMD HIP (`gfx942`), phase-based CPU C11, `add_rms.zero`, `gemm.zero`, real `nvcc`/`hipcc`/Clang ASan CI | **Shipped** |
| **`zero-kernels` + `zero-torch` (v0.2)** | `bf16`/`fp16` tensor storage with `f32` accumulation ([Issue #3](https://github.com/Tbench-AI/zero/issues/3)), verified LLM ops (`softmax`, `rope`, `swiglu`, fused `cross_entropy`), and `torch.library` wrapper generation from `*.abi.json` | In progress |
| **Benchmarks & Multi-Vendor Backends (v0.3)** | Live H100 / B200 / MI300X runtime benchmark harness ([Issue #2](https://github.com/Tbench-AI/zero/issues/2)), Apple Metal (`simdgroup_matrix`), and Vulkan/SPIR-V Cooperative Matrix backends | Planned |
| **Verified Matrix Engines & Autodiff (v0.4+)** | Portable `mma_tile` lowering to NVIDIA Tensor Cores (`mma`/`wgmma`), AMD CDNA MFMA, and Apple/Vulkan matrix units; `zero-grad` verified backward kernel synthesis | Planned |
| **`zero-dist` Heterogeneous Pooling (v0.5+)** | Vendor-neutral training runtime bridging NCCL (NVIDIA), RCCL (AMD), and RDMA/TCP across mixed GPU fleets via capacity-weighted micro-batching, asymmetric pipeline parallelism, and low-communication DiLoCo/Local-SGD | Planned |
| **Developer Tooling (`zero-lsp`, `zero bench`, `zero-hub`)** | Inline Z3 counterexample diagnostics in VS Code/Cursor, roofline autotuning, and proof-carrying community kernel packages | Planned |
