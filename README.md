# Tbench Zero

**Write an AI/GPU kernel once. Prove memory bounds, alignment, integer safety, numerical preconditions, barrier uniformity, and shared-memory race freedom before launch. Compile cleanly to zero-dependency NVIDIA CUDA, AMD ROCm HIP, Apple Silicon Metal, Vulkan SPIR-V, and portable CPU C11.**

Zero (`tbench-zero` v0.6.1) is a source-available Apache 2.0-NC (`LicenseRef-Apache-2.0-NC`) two-tier native AI/GPU language, standalone C11 + `libz3` AOT compiler (`native/zeroc`), and 6-layer open-source compute ecosystem targeting **NVIDIA** (`sm_90`/`sm_90a` H100, `sm_100` B200), **AMD** (`gfx942` MI300X), **Apple Silicon** (`metal:apple`), **Vulkan GPUs** (`vulkan:spirv` 1.2 subgroups), and **CPUs** (`cpu:c11`) without single-vendor lock-in.

> **Live Benchmarks & Releases:** [tbench.in/zero](https://tbench.in/zero) · [H100 Benchmark Deep-Dive](https://tbench.in/blog/tbench-zero-v06-physical-h100-benchmarks) · [v0.6.1 Prebuilt Binaries (Linux / macOS / Windows)](https://github.com/Tbench-AI/zero/releases/tag/v0.6.1) · [Raw H100 JSON](benchmarks/results_h100.json)

---

## Measured Physical NVIDIA H100 80GB HBM3 Benchmarks (`v0.6.1`)

Captured directly on a physical **NVIDIA H100 80GB HBM3** (`cc 9.0`, CUDA `12.8` `nvcc` / PyTorch `2.16.0+cu132`, strict `--ftz=false --prec-div=true --prec-sqrt=true --fmad=false`; raw JSON at [`benchmarks/results_h100.json`](benchmarks/results_h100.json), reproducible via `modal run benchmarks/modal_gpu_bench.py --h100-only`).

- **Full-Matrix Numerical Parity (`512x512x512` BF16 -> F32 vs `torch.matmul` cuBLAS):** `gemm_wgmma_64x128` (`-arch=sm_90a` native Hopper WGMMA), `gemm_wgmma_64x128` (`-arch=sm_90` `mma.sync`), and `gemm_wmma` (`-arch=sm_90`) all **PASS** with **`max_abs_err = 0.000019` (`1.9e-5`), `mean_abs_err = 0.000002` (`2e-6`)**, `rc = 0`.

| Kernel (Shape) | Zero (`-arch=sm_90a`) | Same-GPU PyTorch / cuBLAS | Comparison |
|---|---:|---:|---|
| **`swiglu_bf16`** (`N=4,194,304`) | **2,306.25 GB/s** (`0.0109 ms`) | 1,387.01 GB/s (`0.0181 ms`) | **1.66x faster** than PyTorch eager |
| **`swiglu` F32** (`N=4,194,304`) | **1,822.55 GB/s** (`0.0276 ms`) | 1,499.39 GB/s (`0.0336 ms`) | **1.22x faster** than PyTorch eager |
| **`softmax_vec4` F32** (`4096x4096`) | **2,427.26 GB/s** (`0.0553 ms`) | 2,085.68 GB/s (`0.0644 ms`) | **1.16x faster** than `torch.softmax` |
| **`add_rms` F32** (`4096x4096`) | **2,512.77 GB/s** (`0.0801 ms`) | *(fused 1-pass residual+RMSNorm)* | ~75% of H100 3.35 TB/s HBM3 peak |
| **`gemm_wgmma_64x128`** (`2048^3` BF16->F32) | **293.21 TFLOPS** (`0.0586 ms`) | 488.95 TFLOPS (`0.0351 ms`) | **60.0% of cuBLAS** (**11.0x** vs v0.5 `gemm_wmma`) |
| **`gemm_wgmma_64x128`** (`4096^3` BF16->F32) | **349.30 TFLOPS** (`0.3935 ms`) | 743.20 TFLOPS (`0.1849 ms`) | **47.0% of cuBLAS** (single-warpgroup `64x128` tile) |

> **Honesty Note:** NVIDIA H100 numbers above are physically measured on silicon. AMD MI300X (`gfx942`), Apple M1–M4 (`metal3.1`), Vulkan 1.2 SPIR-V, and Blackwell B200 (`sm_100`) are verified under real vendor compilers in CI and await physical silicon runs (tracked in [Issue #2](https://github.com/Tbench-AI/zero/issues/2) and [benchmarks/README.md](benchmarks/README.md)). Pushing `gemm_wgmma` from ~47–60% to 80–90%+ of cuBLAS needs 2-warpgroup `128x256` tiles + TMA + L2 CTA swizzling (planned for v0.7.0).

---

## Where Zero Sits: Python vs. Go vs. Rust vs. CUDA/Triton vs. Zero

Zero compiles the **verified GPU/CPU kernel and tensor runtime layer** that Python (PyTorch/JAX), C++, Rust, and Go call through a standard, zero-dependency C ABI (`extern "C"`):

| Language / Tool | Primary Role | Execution Target | Core Strength | What It Does Not Prove |
|---|---|---|---|---|
| **Python** | ML orchestration & glue | CPU (interpreted) | Massive ecosystem (PyTorch, vLLM, SGLang, Hugging Face) | Cannot run natively on GPU threads; delegates compute to compiled kernels |
| **Go** | Cloud & serving planes | CPU (compiled + GC) | Fast builds, goroutines, distributed infra | No GPU kernel backend; GC prevents bare-metal GPU execution |
| **Rust** | Memory-safe systems code | CPU (compiled, no GC) | Ownership/borrow checker eliminates CPU races & UAF | Not built for GPU SIMT semantics (32- vs 64-lane subgroups, LDS budgets, divergent barriers, `NaN`/`exp` overflow proofs) |
| **CUDA C++ / HIP** | Hand-written GPU kernels | Single vendor (NVIDIA or AMD) | Full hardware control & peak throughput | Unchecked bounds, silent warp-size portability bugs, divergent `__syncthreads()` deadlocks |
| **OpenAI Triton** | High-level Python GPU DSL | GPU (JIT via LLVM) | Fast authoring & strong auto-scheduling | No static symbolic proof across all shapes, no replayable `.smt2` certificates |
| **Tbench Zero (`.zero`)** | **Verified multi-vendor AI kernel AOT compiler** | **CUDA (`.cu`), AMD HIP (`.hip`), Apple Metal (`.metal`), Vulkan SPIR-V (`.comp`), CPU C11 (`.c`/`.h`)** | **Z3 SMT + outward-rounded `f32` proofs across all symbolic shapes; `float4`/64-bit BF16 `load4`/`store4`; Z3-proved `mma_tile16` & `mma_tile64x128` (Hopper `sm_90a` WGMMA + 3-stage `cp.async` / CDNA3 `mfma` / Metal `simdgroup_matrix`); full Stage-3 fixed-point self-hosting (`Gen2 == Gen3`); PyTorch `torch.compile(fullgraph=True)` & Rust FFI; zero-dependency output** | Physical H100 numbers published in [benchmarks/results_h100.json](benchmarks/results_h100.json); 2-warpgroup `128x256` TMA GEMM tuning & MI300X/B200/M3 physical silicon timings tracked in [LIMITATIONS.md](LIMITATIONS.md) & [Issue #2](https://github.com/Tbench-AI/zero/issues/2) |

Because every compiled Zero kernel emits standalone `.cu`, `.hip`, `.metal`, `.comp`, `.c`, and `.h` files with **zero Python or Z3 runtime dependencies**, you keep 100% of the **PyTorch, vLLM, Rust, Go, and C++ ecosystems** and plug verified Zero kernels directly underneath them via `zero bind` (see [docs/INTEROP.md](docs/INTEROP.md)).

---

## Six-Layer Multi-Vendor AI/ML Ecosystem (v0.6.1)

| Layer | CLI / Module | What It Delivers |
|---|---|---|
| **1. `zero-core` Multi-Vendor Compiler** | `zero check --json`, `zero build`, `zero test`, `native/zeroc`, `compiler/zero_stage3.zero` | 6 hardware backends (`cuda:sm90`/`sm_90a`, `cuda:sm100`, `hip:gfx942`, `metal:apple`, `vulkan:spirv`, `cpu:c11`), aligned `float4` / 64-bit `bf16`/`fp16` coalesced `load4`/`store4`, Vulkan 1.2 `GL_KHR_shader_subgroup_arithmetic`, Z3-proved `mma_tile16` & `mma_tile64x128` (Hopper `wgmma.mma_async.m64n128k16` + 3-stage `cp.async.L2::128B` / AMD CDNA3 `mfma` / Metal `simdgroup_float8x8`), full Stage-3 fixed-point self-hosting (`Gen2 == Gen3`), and sub-second `--json` + `verify_ms` diagnostics |
| **2. `zero-kernels` Verified LLM Library** | `kernels/*.zero` (38 kernels) | GEMM/Tensor Cores (`gemm`, `gemm_bf16`, `gemm_wmma`, `gemm_wgmma_64x128`), Attention & KV-Cache (`flash_attn`, `flash_attn_v2`, `flash_attn_gqa`, `paged_kv_append`, `paged_kv_append_bf16`), Norms & RoPE (`add_rms`, `add_rms_bf16`, `rms_norm`, `rms_norm_bf16`, `layernorm`, `qk_norm`, `l2_norm`, `rope`, `rope_bf16`), Softmax & Losses (`softmax`, `softmax_vec4`, `log_softmax`, `cross_entropy`, `kl_div`, `huber_loss`, `cosine_sim`), Activations & MLPs (`swiglu`, `swiglu_bf16`, `geglu`, `relu2_glu`, `silu`, `gelu_tanh`, `elu`, `leaky_relu`, `hard_swish`, `mish`, `softplus`), Routing & Optimizers (`moe_topk_router`, `adamw`) — all formally verified across all 6 default targets & differentially tested |
| **3. PyTorch, Rust & Go Ecosystem Interop** | `tbench_zero.load_torch_op`, `bindings/rust/tbench-zero/`, `zero bind` | Drop-in zero-copy `torch.library.custom_op` + `register_fake` (`torch.compile(fullgraph=True)` tested in CI), offline-compiling zero-crate Rust FFI crate (`AlignedBuffer<T>` + `cargo test` in CI), and Go `cgo` bindings |
| **4. `zero grad` + GIL-Free Tensor Runtime** | `zero grad <kernel.zero>`, `runtime/zero_tensor.{h,c}` | Symbolic reverse-mode autodiff emitting Z3-verifiable `.zero` backward kernels + 16-byte aligned zero-dependency C11 `f32`/`bf16`/`fp16` tensor runtime |
| **5. `zero-dist` Heterogeneous GPU Pooling** | `zero plan`, `runtime/zero_dist.c`, `tbench_zero.dist` | Pools mixed NVIDIA + AMD + Apple + Vulkan clusters via capacity-weighted micro-batching, VRAM-bounded asymmetric pipeline partitioning, live multi-worker C11 TCP All-Reduce/Broadcast/Barrier, and DiLoCo outer Nesterov sync |
| **6. AI-Agent DX, LSP & Proof Bundles** | `AGENTS.md`, `SKILL.md`, `zero lsp`, `zero pkg` | Machine-readable `--json` diagnostics (`Z1001`–`Z1502`) with `verify_ms` timing for AI coding loops, VS Code / Cursor LSP (`editors/vscode/`), RLVR proof-oracle SDK, and SHA-256 + live Z3 `.smt2` proof bundles |

### v0.7.0 Additions (Consumer GPUs, Quantization Proofs & AOT Tile Autotuner)

- **Consumer & Workstation CUDA Targets (`src/tbench_zero/targets.py`):** Added `cuda:sm86` (RTX 3090/3080/A6000 Ampere) and `cuda:sm89` (RTX 4090/L4/L40S Ada Lovelace) alongside the existing 6 default targets (`--target cuda:consumer` or `--target all-extended`).
- **Quantized Tensor Profiles & Safety Verifier (`src/tbench_zero/quant.py`):** Added bit-exact OCP `fp8_e4m3`, `fp8_e5m2`, signed `int4` nibble packing, and GGML-layout `q4_k` (256 weights = 144 B) helpers plus `zero quant-check` (proves overflow, pack alignment, shared-memory footprint, and F32 accumulator bounds via Z3 when installed or exact analytical interval arithmetic otherwise).
- **AOT Tile Autotuner (`src/tbench_zero/autotune.py`):** Added `zero autotune --target <id> --m M --n N --k K --dtype <dt>` to filter illegal tiles by hardware shared-memory/thread/subgroup constraints and rank legal candidates using a transparent analytical roofline proxy (no unverified GPU timing claims).
- **SHA-256 Proof Certificate & Compiler Resource Gates (`src/tbench_zero/proof_report.py`, `src/tbench_zero/perf_gate.py`):** Added `zero report <kernel.zero> --format markdown|json` for SHA-256 source-bound multi-target Z3 proof & SMEM summaries, plus `zero perf-gate <log>` to parse `nvcc -Xptxas -v` / AMDGPU logs and fail CI on local-memory register spills.
- **Portable Inference Demo (`examples/zero_infer_demo.zero`):** Standalone fused residual-scale kernel verifying across consumer and datacenter targets.

---

## Compiler Architecture

```text
   kernel.zero (Python-like surface syntax, never eval/exec'd)
        │
        ▼
  [1] Whitelist AST Frontend (src/tbench_zero/frontend.py)
      Strict static typing: dim, i32, i64, f32, bool, In/Out[f32|bf16|fp16, ...], vec4_f32
        │
        ▼
  [2] Typed Structured IR (src/tbench_zero/ir.py)
      Immutable parameters, explicit launch grid/block, shared buffers, structured loops
        │
        ▼
  [3] Target-Parameterized Formal Verifier (src/tbench_zero/verify/verifier.py)
      Evaluated across: cuda:sm90 | cuda:sm100 | hip:gfx942 | metal:apple | vulkan:spirv | cpu:c11
      ├── Pass 0: Contract satisfiability (Z1501) + positive launch grids (Z1105)
      ├── Pass 1: Global tensor bounds (Z1001), signed i64 overflow & portable // % (Z1002)
      ├── Pass 2: Shared/LDS index bounds (Z1101) & target byte budget (Z1102: 32/48/64 KiB)
      ├── Pass 3: Vector load4/store4 alignment & tail bounds (Z1201, Z1202)
      ├── Pass 4: Outward-rounded binary32 intervals (`sqrt`, `exp` overflow, `log > 0`, div-by-0: Z1301/Z1302)
      └── Pass 5: Two-thread symbolic barrier uniformity (Z1401) & phase shared race check (Z1402)
        │
        ▼ (emits artifacts ONLY if all obligations pass)
  [4] Zero-Dependency Multi-Vendor Codegen (src/tbench_zero/codegen/)
      ├── <kernel>.sm90.cu      NVIDIA H100 CUDA C++17 (32-lane warp reduction + host validator)
      ├── <kernel>.sm100.cu     NVIDIA B200 CUDA C++17 (32-lane warp reduction + host validator)
      ├── <kernel>.gfx942.hip   AMD MI300X ROCm HIP C++17 (64-lane wavefront reduction + host validator)
      ├── <kernel>.metal        Apple Silicon MSL 3.1 (`simd_sum`/`simd_max` + `threadgroup`)
      ├── <kernel>.comp         Vulkan GLSL 4.50 -> SPIR-V compute shader (`std430` + `push_constant`)
      ├── <kernel>.c / .h       Portable phase-based CPU C11 simulator + extern "C" header
      ├── <kernel>.abi.json     Machine-readable launch & parameter schema (zero.abi/0.1)
      ├── <kernel>.verify.json  Proof summary, resource budgets & launch guards (zero.verify/0.1)
      └── proofs/*.smt2         Replayable SMT-LIB2 solver queries verifiable directly in Z3
```

---

## Verified LLM Kernel Library (`kernels/`, 38 Kernels)

Every kernel below verifies across all 6 default hardware targets (`cuda:sm90`, `cuda:sm100`, `hip:gfx942`, `metal:apple`, `vulkan:spirv`, `cpu:c11`) and passes offline differential testing against a mathematical reference oracle:

### GEMM & Hardware Tensor Cores (4)
| Kernel | Storage Dtype | Highlights |
|---|---|---|
| [gemm.zero](kernels/gemm.zero) | `f32` | 16x16 shared/LDS tiled matrix multiply with proved backedge barrier |
| [gemm_bf16.zero](kernels/gemm_bf16.zero) | `bf16` | `bf16` storage tiled GEMM with `f32` accumulation |
| [gemm_wmma.zero](kernels/gemm_wmma.zero) | `bf16 -> f32` | Z3-proved 16x16x16 hardware Tensor/Matrix Core GEMM (`nvcuda::wmma` / CDNA3 `mfma` / Metal `simdgroup_matrix`) |
| [gemm_wgmma_64x128.zero](kernels/gemm_wgmma_64x128.zero) | `bf16 -> f32` | Z3-proved 64x128x64 Hopper `sm_90a` native WGMMA + 3-stage `cp.async.L2::128B` / CDNA3 24 KiB LDS MFMA / Metal 3.1 GEMM (measured on H100) |

### Attention & Paged KV-Cache (5)
| Kernel | Storage Dtype | Highlights |
|---|---|---|
| [flash_attn.zero](kernels/flash_attn.zero) | `f32` | Shared-query-cached 2-pass scaled dot-product attention with proved non-zero denominator |
| [flash_attn_v2.zero](kernels/flash_attn_v2.zero) | `f32` | Single-pass online-softmax causal FlashAttention-2 proved via contractive-affine loop bounds |
| [flash_attn_gqa.zero](kernels/flash_attn_gqa.zero) | `f32` | Grouped-Query Attention (GQA) causal FlashAttention-2 kernel |
| [paged_kv_append.zero](kernels/paged_kv_append.zero) | `f32` | vLLM / SGLang-style Paged KV-Cache block append kernel |
| [paged_kv_append_bf16.zero](kernels/paged_kv_append_bf16.zero) | `bf16` | Mixed-precision `bf16` storage Paged KV-Cache block append kernel |

### Normalization & Positional Embeddings (9)
| Kernel | Storage Dtype | Highlights |
|---|---|---|
| [add_rms.zero](kernels/add_rms.zero) | `f32` | Vectorized `load4`/`store4` fused residual + RMSNorm with `block_sum` |
| [add_rms_bf16.zero](kernels/add_rms_bf16.zero) | `bf16` | Native `bf16` storage (`uint16_t*` ABI) fused residual + RMSNorm with strict `f32` accumulation |
| [rms_norm.zero](kernels/rms_norm.zero) | `f32` | Standalone row-wise RMSNorm with proved positive variance denominator |
| [rms_norm_bf16.zero](kernels/rms_norm_bf16.zero) | `bf16` | Standalone `bf16` storage RMSNorm with `f32` reduction |
| [layernorm.zero](kernels/layernorm.zero) | `f32` | Row-wise affine LayerNorm with proved variance and scale bounds |
| [qk_norm.zero](kernels/qk_norm.zero) | `f32` | Qwen3 / Gemma-3 fused per-head Query + Key RMSNorm (`QK-Norm`) |
| [l2_norm.zero](kernels/l2_norm.zero) | `f32` | Row-wise L2 embedding normalization with proved epsilon guard |
| [rope.zero](kernels/rope.zero) | `f32` | Rotary Position Embeddings (`cos`/`sin` pair rotation) |
| [rope_bf16.zero](kernels/rope_bf16.zero) | `bf16` | Mixed-precision `bf16` storage Rotary Position Embeddings |

### Softmax, Losses & Similarity (7)
| Kernel | Storage Dtype | Highlights |
|---|---|---|
| [softmax.zero](kernels/softmax.zero) | `f32` | Numerically stable 2-pass `block_max` + `exp` + `block_sum` row softmax |
| [softmax_vec4.zero](kernels/softmax_vec4.zero) | `f32` | 128-bit `float4` coalesced `load4`/`store4` + `v4_max`/`v4_sum` row softmax |
| [log_softmax.zero](kernels/log_softmax.zero) | `f32` | Log-sum-exp fused log-softmax with Z3-proved `log(denom > 0)` |
| [cross_entropy.zero](kernels/cross_entropy.zero) | `f32` | Fused log-sum-exp cross-entropy loss kernel |
| [kl_div.zero](kernels/kl_div.zero) | `f32` | Numerically guarded KL divergence loss kernel |
| [huber_loss.zero](kernels/huber_loss.zero) | `f32` | Piecewise smooth L1 / Huber loss kernel |
| [cosine_sim.zero](kernels/cosine_sim.zero) | `f32` | Row-wise cosine similarity with epsilon-guarded denominators |

### Activations & Gated MLPs (11)
| Kernel | Storage Dtype | Highlights |
|---|---|---|
| [swiglu.zero](kernels/swiglu.zero) | `f32` | Fused SiLU-gated MLP (`gate / (1 + exp(-gate)) * up`) |
| [swiglu_bf16.zero](kernels/swiglu_bf16.zero) | `bf16` | 64-bit coalesced `uint64_t` `bf16` `load4`/`store4` fused SiLU-gated MLP |
| [geglu.zero](kernels/geglu.zero) | `f32` | Fused GELU-gated linear unit MLP (`GeGLU`) |
| [relu2_glu.zero](kernels/relu2_glu.zero) | `f32` | Squared-ReLU gated linear unit MLP (`ReLU^2-GLU`) |
| [silu.zero](kernels/silu.zero) | `f32` | Elementwise SiLU / Swish activation with proved `exp` bounds |
| [gelu_tanh.zero](kernels/gelu_tanh.zero) | `f32` | Tanh-approximated GELU activation |
| [elu.zero](kernels/elu.zero) | `f32` | Exponential Linear Unit (`ELU`) activation |
| [leaky_relu.zero](kernels/leaky_relu.zero) | `f32` | Leaky ReLU activation |
| [hard_swish.zero](kernels/hard_swish.zero) | `f32` | Piecewise linear Hard-Swish activation |
| [mish.zero](kernels/mish.zero) | `f32` | Smooth Mish (`x * tanh(softplus(x))`) activation |
| [softplus.zero](kernels/softplus.zero) | `f32` | Numerically bounded Softplus activation |

### Routing & Optimizers (2)
| Kernel | Storage Dtype | Highlights |
|---|---|---|
| [moe_topk_router.zero](kernels/moe_topk_router.zero) | `f32` | Mixture-of-Experts (MoE) Top-K router + token dispatch kernel |
| [adamw.zero](kernels/adamw.zero) | `f32` | Decoupled weight-decay AdamW fused optimizer update |

---

## Quickstart (1-Command Install or Offline Source Build, Zero GPU Required)

```bash
# Option A: Prebuilt standalone native `zeroc` binary (Linux x86_64 / macOS arm64, SHA-256 verified)
curl -fsSL https://raw.githubusercontent.com/Tbench-AI/zero/main/scripts/install.sh | sh

# Windows PowerShell:
# irm https://raw.githubusercontent.com/Tbench-AI/zero/main/scripts/install.ps1 | iex

# Option B: Python CLI + Z3 verifier directly from GitHub
pip install "tbench-zero[verify] @ git+https://github.com/Tbench-AI/zero.git"

# Option C: Editable checkout
pip install -e ".[verify,test]"

# 1. Catch real GPU bugs with minimal Z3 counterexamples
zero check examples/unsafe_bounds.zero
zero check examples/unsafe_barrier.zero
zero check examples/unsafe_epsilon.zero
zero check examples/unsafe_exp_overflow.zero

# 2. Verify kernels across CUDA, HIP, Metal, Vulkan, and CPU C11 (38 kernels in kernels/)
zero check kernels/softmax.zero --target all
zero check kernels/flash_attn_gqa.zero --target all
zero report kernels/qk_norm.zero --target all --format markdown

# 3. Emit standalone .cu, .hip, .metal, .comp, .c/.h, ABI JSON, and .smt2 proofs
zero build kernels/add_rms_bf16.zero --target all --out build/add_rms_bf16

# 4. Run offline differential tests (warp=32 and AMD wave=64)
zero test kernels/softmax.zero --cpu-subgroup 64

# 5. Generate PyTorch, Rust, Go, JAX, and CMake bindings
zero bind kernels/swiglu.zero --lang all --out build/bindings

# 6. Synthesize a Z3-verifiable backward kernel automatically
zero grad kernels/swiglu.zero --out build/swiglu_bwd.zero
zero check build/swiglu_bwd.zero --target all

# 7. Verify FP8/INT4/Q4_K quantization bounds & rank legal tile configs
zero quant-check --dtype fp8_e4m3 --input-bound 4.0 --scale 0.25 --target cuda:sm89
zero autotune --target cuda:sm89 --m 2048 --n 2048 --k 2048 --dtype bf16

# 8. Plan heterogeneous multi-vendor training (e.g. 2x H100 + 2x MI300X + 1x M3 Ultra)
zero plan examples/fleet.json --global-batch 64 --layers 40

# 9. Pack, verify, and install a proof-carrying bundle
zero pkg pack kernels/softmax.zero build/softmax
zero pkg verify build/softmax

# 10. Benchmark locally, check ptxas/AMDGPU spill gates, or run RLVR proof-oracle evaluation
zero bench kernels/swiglu.zero --iters 20
zero perf-gate build/ptxas.log --max-spill-bytes 0
zero eval kernels/softmax.zero --target all
```

---

## Target Hardware Profiles

| Target ID | Backend | Arch | Subgroup Width | Static Shared / LDS Limit | Emitted File |
|---|---|---|---|---|---|
| `cuda:sm86` | CUDA C++17 | `sm_86` (NVIDIA RTX 3090/A6000) | 32-lane warp | 48 KiB (49,152 B) | `<kernel>.sm86.cu` |
| `cuda:sm89` | CUDA C++17 | `sm_89` (NVIDIA RTX 4090/L40S) | 32-lane warp | 48 KiB (49,152 B) | `<kernel>.sm89.cu` |
| `cuda:sm90` | CUDA C++17 | `sm_90` (NVIDIA H100) | 32-lane warp | 48 KiB (49,152 B) | `<kernel>.sm90.cu` |
| `cuda:sm100` | CUDA C++17 | `sm_100` (NVIDIA B200) | 32-lane warp | 48 KiB (49,152 B) | `<kernel>.sm100.cu` |
| `hip:gfx942` | ROCm HIP C++17 | `gfx942` (AMD MI300X) | 64-lane wavefront | 64 KiB (65,536 B) | `<kernel>.gfx942.hip` |
| `metal:apple` | Metal MSL 3.1 | `apple_silicon` (M1–M4) | 32-lane simdgroup | 32 KiB (32,768 B) | `<kernel>.metal` |
| `vulkan:spirv` | Vulkan GLSL 4.50 | `spirv1.3` (NVIDIA/AMD/Intel/Mobile) | 32-lane portable | 32 KiB (32,768 B) | `<kernel>.comp` |
| `cpu:c11` | Portable C11 | Host CPU | 32 or 64 (`--cpu-subgroup`) | 48 KiB portable budget | `<kernel>.c` + `<kernel>.h` |

Aliases accepted by `--target`: `all` (6 default datacenter/portable targets), `all-extended` (all 8 targets including `sm86`/`sm89`), `cuda`, `cuda:consumer` (`sm86`,`sm89`), `hip`, `rocm`, `metal`, `apple`, `vulkan`, `spirv`, `cpu`, `c11`, or any comma-separated combination.

---

## Documentation

| Document | Contents |
|---|---|
| [AGENTS.md](AGENTS.md) | AI coding-agent specification: `--json` verification loop, grammar cheat sheet, and `Z1001`–`Z1502` counterexample-to-fix table |
| [SKILL.md](SKILL.md) | Reusable agent skill for writing, proving, and deploying Zero kernels into PyTorch and Rust |
| [SPEC.md](SPEC.md) | Formal language specification & EBNF grammar (Tier-1 Host Language + Tier-2 Verified `@kernel` Subset), types, ABI & exit codes |
| [docs/LANGUAGE.md](docs/LANGUAGE.md) | Complete v0.3 syntax handbook (`fn`/`struct`/`let`/`var`/`while`/`for`/`launch` + `@kernel`) and diagnostic reference (`Z0000`–`Z2002`) |
| [docs/STDLIB_AND_CLI.md](docs/STDLIB_AND_CLI.md) | Every Tier-1 native built-in (`Tensor`, `StrBuf`, `IVec`, strings, files, CLI args, math) + complete `zeroc` and `zero` CLI reference |
| [docs/COOKBOOK.md](docs/COOKBOOK.md) | Copy-pasteable recipes: standalone CLI tools, single-file host+kernel apps, portable Softmax, autodiff/bindings, and Stage-2 bootstrap |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Compiler stages, 6-backend lowering, host runtime guards (`rc 0..6`), phase-based C11 execution |
| [docs/VERIFICATION.md](docs/VERIFICATION.md) | Mathematical specification of all 6 proof passes, outward-rounded binary32 intervals, and replaying `.smt2` certificates |
| [docs/INTEROP.md](docs/INTEROP.md) | Calling Zero-compiled kernels from **Python / PyTorch**, **C / C++**, **Rust FFI**, and **Go `cgo`** |
| [docs/USE_CASES.md](docs/USE_CASES.md) | Production workflows, heterogeneous GPU pooling (`zero-dist`), and Stage-3+ roadmap |
| [LIMITATIONS.md](LIMITATIONS.md) | Explicit Trusted Computing Base (TCB), current scope boundaries, and CI vs. live GPU hardware honesty |

---

## Stage-3 Native Zero (`native/zeroc` + Fixed-Point Self-Hosting + Native Stdlib + Live Collectives)

Zero is a **two-tier native language** in a single `.zero` file:
- **Tier 1 — Zero Host Language (`fn`, `struct`, `let`/`var`, `for`/`while`/`if`/`break`/`continue`, `launch`) + Rich Native Stdlib (`runtime/zero_tensor.c`, `runtime/zero_std.c`, `runtime/zero_dist.c`):** Compiles directly to standalone native OS executables with zero Python runtime, zero GIL, and zero GC pauses. Includes 16-byte aligned ND-tensor math & `.zt` serialization, cross-platform TCP networking, HTTP/1.1, JSON parsing, dynamic `libz3` FFI (`z3_check_smt2`), and a live multi-threaded C11 TCP Collective Runtime (weighted All-Reduce Avg/Sum, Broadcast, Barrier, DiLoCo Nesterov).
- **Tier 2 — Verified `@kernel` Subset:** Formally proved via dynamic `libz3` across all 5 verification passes (`Z1001`–`Z1501`) and compiled natively to **NVIDIA CUDA** (`.sm90.cu`, `.sm100.cu`), **AMD ROCm HIP** (`.gfx942.hip`), **Apple Metal** (`.metal`), **Vulkan SPIR-V** (`.comp`), and **portable C11** (`.c`/`.h`).
- **Stage-3 Fixed-Point Self-Hosting Compiler (`compiler/zero_stage3.zero`):** Written 100% in Zero itself — compiles **ITSELF** to byte-for-byte identical C11 (`Gen2 == Gen3`, verified via `diff -u` in CI), runs live `libz3` verification on GPU `@kernel`s (`check`), and emits all 5 hardware targets (`build`) verified by real `nvcc`, `hipcc`, `glslangValidator`, and Clang ASan/UBSan.
- **Real GPU Benchmark Suite (`benchmarks/`):** Zero-mock `cudaEventRecord` ([cuda_bench.cu](benchmarks/cuda_bench.cu)), `hipEventRecord` ([hip_bench.hip](benchmarks/hip_bench.hip)), Metal `MTLCommandBuffer` ([metal_bench.mm](benchmarks/metal_bench.mm)), and one-command H100 Modal runner ([modal_gpu_bench.py](benchmarks/modal_gpu_bench.py)).

Build and run the standalone native C11 compiler (`native/zeroc`, links `libz3` dynamically with zero Python):

```bash
# Build standalone native compiler (Linux/macOS; on Windows use gcc / clang / zig cc)
cc -std=c11 -O2 -Wall -Wextra -Werror \
  native/zeroc.c native/zero_lexer_parser.c native/zero_verify_native.c native/zero_codegen_native.c \
  -o native/zeroc -ldl -lm

# 1. Catch all 5 bug classes natively via libz3 (no Python)
./native/zeroc version
./native/zeroc check examples/unsafe_bounds.zero --target cuda:sm90       # Z1001
./native/zeroc check examples/unsafe_barrier.zero --target cuda:sm90      # Z1401
./native/zeroc check examples/unsafe_epsilon.zero --target cuda:sm90      # Z1301
./native/zeroc check examples/unsafe_exp_overflow.zero --target cuda:sm90 # Z1302

# 2. Verify & emit full CUDA, HIP, Metal, Vulkan SPIR-V, and C11 directly from native zeroc
./native/zeroc build kernels/flash_attn.zero --target all --out native_dist
./native/zeroc build kernels/add_rms_bf16.zero --target all --out native_dist

# 3. Run native stdlib showcase + Stage-3 Fixed-Point Self-Hosting Bootstrap (Gen2 == Gen3)
./native/zeroc run examples/native_ai_app.zero
./native/zeroc run examples/native_stdlib_demo.zero
./native/zeroc compile compiler/zero_stage3.zero -o /tmp/zc_s3_gen1
/tmp/zc_s3_gen1 compile compiler/zero_stage3.zero /tmp/stage3_gen2.c
cc -std=c11 -O2 -Wall -Wextra -Werror -Iruntime /tmp/stage3_gen2.c runtime/zero_tensor.c runtime/zero_std.c runtime/zero_dist.c -o /tmp/zc_s3_gen2 -ldl -lpthread -lm
/tmp/zc_s3_gen2 compile compiler/zero_stage3.zero /tmp/stage3_gen3.c
diff -u /tmp/stage3_gen2.c /tmp/stage3_gen3.c
/tmp/zc_s3_gen2 build kernels/swiglu.zero /tmp/stage3_gpu
```

---

## Verification & CI Honesty

Every push runs live GitHub Actions CI across **5 real native vendor compilers compiling Stage-0 Python, Stage-2 Native `zeroc`, AND Stage-3 Self-Hosted `zc_s3_gen2` outputs** (plus cross-platform `v0.6.1` release binaries with SHA-256 checksums and GitHub Build Provenance Attestations):
- **Stage-2 Native `zeroc` + Stage-3 Fixed-Point Self-Hosting (`native-zeroc-compiler`):** Built with Clang ASan/UBSan (`-std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined`), dynamically loading `libz3.so` with zero Python, proving all negative counterexamples (`Z1001`, `Z1401`, `Z1301`, `Z1302`, `Z1402`, multiplicative loop widening), building all 15 LLM kernels across all 6 hardware targets, and proving 0-byte-diff fixed-point self-hosting (`Gen2 == Gen3` via `diff -u`).
- **Python 3.11 / 3.12 / 3.13** on `ubuntu-latest` and `windows-latest` (`compileall -W error::SyntaxWarning` + full unit, ecosystem, and adversarial soundness regression suites).
- **NVIDIA CUDA compilation** using real `nvcc` inside `nvidia/cuda:12.8.0-devel-ubuntu22.04` targeting `-arch=sm_90`, `-arch=sm_90a` (Hopper WGMMA), and `-arch=sm_100` across Python-emitted, native-`zeroc`-emitted, and Stage-3 self-hosted kernels.
- **AMD ROCm HIP compilation** using real `/opt/rocm/bin/hipcc` inside `rocm/dev-ubuntu-22.04:6.4.3` targeting `--offload-arch=gfx942` across all `kernels/*.zero` files.
- **Apple Silicon Metal compilation** using real `xcrun -sdk macosx metal -std=metal3.1` on `macos-latest` across all `kernels/*.zero` files.
- **Vulkan SPIR-V compilation** using real Khronos `glslangValidator -V` across all `kernels/*.zero` files.
- **CPU C11 native execution** with GCC differential tests (`subgroup=32` & `64`) plus Clang `-std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined` (ASan/UBSan) across generated kernels and `runtime/zero_tensor.c`.

NVIDIA **H100 80GB HBM3** measurements are published live above ([`benchmarks/results_h100.json`](benchmarks/results_h100.json)) and on [tbench.in/zero](https://tbench.in/zero). We never publish synthetic or extrapolated GPU speedups; physical silicon runs for Blackwell B200, AMD MI300X, and Apple M-series are tracked in [Issue #2](https://github.com/Tbench-AI/zero/issues/2).

---

## Where We Need Help (Contributors Welcome)

Zero is licensed under Apache 2.0-NC (source-available, Apache-2.0 terms with Section 10 No Claude exclusion; not OSI-approved open source) and built in the open. We actively welcome contributors across GPU performance engineering, formal verification, runtime systems, and hardware benchmarking ([browse all issues](https://github.com/Tbench-AI/zero/issues) · [join Discussions](https://github.com/Tbench-AI/zero/discussions)):

- **Physical Silicon Benchmarks ([Issue #2](https://github.com/Tbench-AI/zero/issues/2)):** Run our zero-mock harnesses on **AMD Instinct MI300X / MI325X (`hip_bench.hip`)**, **NVIDIA Blackwell B200 / RTX 4090 (`cuda_bench.cu`)**, **Apple M3/M4 (`metal_bench.mm`)**, and **Vulkan 1.2 GPUs** and PR the raw JSON output.
- **Peak Roofline GEMM & Attention (`v0.7.0`):** 2-warpgroup `128x256` Hopper WGMMA + TMA (`cp.async.bulk.tensor`) + L2 CTA swizzling ([Issue #6](https://github.com/Tbench-AI/zero/issues/6)), plus Tensor/Matrix Core lowering for `flash_attn_v2` and Multi-Head Latent Attention (MLA).
- **Low-Precision Codegen & Autodiff:** Hardware FP8 (`e4m3`/`e5m2`) & INT4/Q4_K GEMM codegen lowering paired with `zero quant-check` ([Issue #7](https://github.com/Tbench-AI/zero/issues/7)), and expanded backward reduction adjoints in `zero grad` ([Issue #8](https://github.com/Tbench-AI/zero/issues/8)).
- **New Verified LLM Kernels (`good first issue`):** Multi-Head Latent Attention (MLA), FlashDecoding split-K, FP8 block-scaled GEMM, Rotary/ALiBi variants, and fused MoE scatter/gather.
- **Distributed Runtime, Backends & Tooling:** GPU-direct NCCL/RCCL transport for `zero-dist`, Intel Xe / WebGPU SPIR-V validation, VS Code / Neovim LSP diagnostics, and PyPI Trusted Publisher + Homebrew tap ([Issue #9](https://github.com/Tbench-AI/zero/issues/9)).

---

## Tbench Open-Source Ecosystem

| Repository | Focus | License | Live Page |
| --- | --- | --- | --- |
| [**Tbench-AI/zero**](https://github.com/Tbench-AI/zero) | Z3-verified multi-vendor GPU kernel compiler (38 LLM/GPU kernels, CUDA `sm_86..sm_100`, ROCm HIP, Metal 3.1, Vulkan, C11) with physical H100 benchmarks | Apache 2.0-NC | [tbench.in/zero](https://tbench.in/zero) |
| [**Tbench-AI/relaybench**](https://github.com/Tbench-AI/relaybench) | Multi-agent coding handoff benchmark (`relay-0.2` long-horizon chains), `HANDOFF.md` linter, formal handoff contracts & 45-model budget router | Apache 2.0-NC | [relay.tbench.in](https://relay.tbench.in) |
| [**Tbench-AI/redbox**](https://github.com/Tbench-AI/redbox) | Stdio & Streamable HTTP/SSE MCP security firewall (`redbox.lock`), SARIF scanner & 25-vector SafePass@1 benchmark | Apache 2.0-NC | [redbox.tbench.in](https://redbox.tbench.in) |

---

## License & Trademarks

Licensed under the [Apache 2.0-NC License](LICENSE) (`LicenseRef-Apache-2.0-NC`, source-available: Apache-2.0 terms with Section 10 No Claude exclusion, not OSI-approved open source). See [NOTICE](NOTICE) for mandatory attribution and [TRADEMARKS.md](TRADEMARKS.md) for Tbench Inc. trademark rules.
