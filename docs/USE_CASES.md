# Use Cases & Roadmap

## 1. Where Tbench Zero Delivers Immediate Value

### A. Machine-Checkable Proof Oracle for AI-Generated GPU Kernels (`zero eval`)
Frontier coding agents and RLVR training pipelines increasingly synthesize custom GPU kernels. Unit tests routinely miss bugs that only trigger on odd tail dimensions (`M=1, K=1`), unaligned offsets, `eps=0` inputs, `exp(>88)` overflows, or divergent barriers.

Zero closes that loop:
1. An agent (or engineer) writes or edits a `.zero` kernel.
2. `zero eval kernel.zero --target all` (or `zero check --format json`) returns a deterministic pass/fail score (`reward=1.0` only when all obligations pass) plus a minimal Z3 counterexample in milliseconds.
3. Only after Z3 discharges every safety obligation does `zero build` emit deployable `.cu`, `.hip`, `.metal`, `.comp`, and `.c` code plus replayable `.smt2` proof bundles (`zero pkg`).

### B. Single-Source Multi-Vendor Portability (NVIDIA + AMD + Apple + Vulkan + CPU)
Porting production kernels across vendors fails on recurring architectural differences:
- 32-lane NVIDIA warps / Apple simdgroups vs. 64-lane AMD CDNA3 wavefronts.
- Shared-memory tile budgets: 32 KiB (Apple Metal / Vulkan portable) vs. 48 KiB (NVIDIA static) vs. 64 KiB (AMD MI300X LDS).
- Divergent workgroup barriers masked on one scheduler and deadlocking on another.

Zero verifies a single `.zero` file simultaneously against all 6 targets (`cuda:sm90`, `cuda:sm100`, `hip:gfx942`, `metal:apple`, `vulkan:spirv`, `cpu:c11`) and tests both `warp=32` and `wave=64` semantics offline on any laptop.

### C. Heterogeneous Multi-Vendor GPU Pooling (`zero-dist` / `zero plan`)
Mixing NVIDIA H100/B200, AMD MI300X, Apple Silicon, and Vulkan GPUs breaks dense NVLink-only Tensor Parallelism. `zero-dist` plans and executes heterogeneous clusters honestly using:
- **Intra-vendor high-speed islands** (NCCL on NVIDIA, RCCL on AMD, Metal/MLX on Apple),
- **Capacity-weighted micro-batching** (Hamilton largest-remainder proportional to BF16 TFLOPS),
- **VRAM-bounded asymmetric pipeline partitioning**, and
- **Vendor-neutral TCP/RDMA weighted All-Reduce + DiLoCo outer Nesterov momentum** (syncing every `H` inner steps over standard Ethernet/RoCE).

---

## 2. Six-Layer AI/ML Ecosystem Status & Roadmap

| Layer / Version | Focus | Status |
|---|---|---|
| **Layer 1: `zero-core` (v0.2.0)** | 6 backends (`cuda:sm90`, `cuda:sm100`, `hip:gfx942`, `metal:apple`, `vulkan:spirv`, `cpu:c11`), `f32`/`bf16`/`fp16` storage, `exp`/`log`/`sin`/`cos`/`abs`/`max`/`min`/`block_max`, 5-compiler CI | **Shipped** |
| **Layer 2: `zero-kernels` (v0.2.0)** | 10 verified LLM kernels (`add_rms`, `add_rms_bf16`, `gemm`, `gemm_bf16`, `softmax`, `log_softmax`, `swiglu`, `rope`, `flash_attn`, `adamw`) | **Shipped** |
| **Layer 3: `zero bind` (v0.2.0)** | Auto-generated PyTorch CUDA/ROCm extensions, Rust FFI, and Go `cgo` wrappers | **Shipped** |
| **Layer 4: `zero grad` + C11 Runtime (v0.2.0)** | Symbolic reverse-mode autodiff emitting Z3-verifiable `.zero` backward kernels + GIL-free 16-byte aligned C11 tensor runtime (`runtime/zero_tensor.{h,c}`) | **Shipped** |
| **Layer 5: `zero-dist` (v0.2.0)** | Heterogeneous multi-vendor fleet planner (`zero plan`), TCP weighted All-Reduce server, and DiLoCo outer Nesterov optimizer | **Shipped** |
| **Layer 6: Tooling & Proofs (v0.2.0)** | VS Code LSP server (`zero lsp`), benchmark harness (`zero bench`), RLVR oracle (`zero eval`), and Z3 proof-carrying bundles (`zero pkg`) | **Shipped** |
| **Stage-1 Native Zero (v0.3.0)** | Tier-1 general-purpose Zero Host Language (`fn`, structs, tensors, native binary AOT via C11/Zig) + standalone native `zero` compiler binary (zero Python runtime) | **In Progress** |
| **Verified Matrix Engines (v0.4+)** | Portable `mma_tile` lowering to NVIDIA Tensor Cores (`mma`/`wgmma`), AMD MFMA, and Apple `simdgroup_matrix` + live H100/B200/MI300X benchmarks ([Issue #2](https://github.com/Tbench-AI/zero/issues/2)) | Planned |
