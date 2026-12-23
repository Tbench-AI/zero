# Tbench Zero Compiler Architecture

This document explains how `tbench-zero` v0.2 compiles a `.zero` kernel from source text to verified NVIDIA CUDA, AMD ROCm HIP, Apple Silicon Metal, Vulkan SPIR-V, and CPU C11 artifacts.

---

## 1. End-to-End Pipeline

```text
  .zero source
      │
      ▼
  tbench_zero.frontend.parse_zero_file()
      │  - Uses Python ast.parse() purely as a syntax tree parser (never eval/exec)
      │  - Whitelists every AST node type; rejects imports, classes, lambdas, slices, globals
      │  - Resolves compile-time constants, tensor shapes, parameter immutability, static types
      ▼
  ModuleIR / KernelIR (tbench_zero.ir)
      │  - Immutable dataclass IR: ScalarParam, TensorParam, SharedDecl, Expr, Stmt
      │  - Pretty-printable via `zero inspect <file.zero>`
      ▼
  tbench_zero.verify.verify_module(mod, targets, timeout_ms)
      │  - Runs independently per TargetSpec (cuda:sm90, cuda:sm100, hip:gfx942, metal:apple, vulkan:spirv, cpu:c11)
      │  - Discharges SMT obligations via Z3 (solver.py) + outward-rounded f32 intervals
      │  - Produces per-target report dicts + replayable .smt2 query strings
      ▼
  tbench_zero.codegen (ONLY invoked when verification passes)
      ├── gpu.py    -> <kernel>.sm90.cu, <kernel>.sm100.cu, <kernel>.gfx942.hip
      ├── metal.py  -> <kernel>.metal (Apple Silicon MSL 3.1)
      ├── vulkan.py -> <kernel>.comp (Vulkan GLSL 4.50 -> SPIR-V)
      ├── c11.py    -> <kernel>.h, <kernel>.c
      └── __init__.py -> <kernel>.abi.json, <kernel>.verify.json, proofs/*.smt2
```

---

## 2. Package Layout

| Module | Responsibility |
|---|---|
| `src/tbench_zero/frontend.py` | Whitelist AST parser, type inference/checking, constant folding, `requires(...)` extraction |
| `src/tbench_zero/ir.py` | Typed immutable IR dataclasses and deterministic IR pretty-printer |
| `src/tbench_zero/targets.py` | Target definitions (`cuda:sm90`, `cuda:sm100`, `hip:gfx942`, `metal:apple`, `vulkan:spirv`, `cpu:c11`) and `--target` resolver |
| `src/tbench_zero/verify/solver.py` | Z3 wrapper, timeout enforcement, SMT-LIB2 export, and minimal counterexample extraction |
| `src/tbench_zero/verify/verifier.py` | All 6 verification passes, outward-rounded binary32 interval engine, 2-thread uniformity & phase race checker |
| `src/tbench_zero/codegen/gpu.py` | Standalone CUDA C++17 and AMD ROCm HIP C++17 kernel + `extern "C"` validator/launcher emission |
| `src/tbench_zero/codegen/metal.py` | Standalone Apple Silicon MSL 3.1 compute shader emitter (`simd_sum`/`simd_max`, `threadgroup`) |
| `src/tbench_zero/codegen/vulkan.py` | Standalone Vulkan GLSL 4.50 compute shader emitter (`std430`, `push_constant`, SPIR-V compatible) |
| `src/tbench_zero/codegen/c11.py` | Portable phase-based CPU C11 simulator + `extern "C"` header emission (compiles clean under `-Wall -Wextra -Werror`) |
| `src/tbench_zero/bindings.py` | Auto-generator for PyTorch CUDA/ROCm C++ extensions, Rust FFI, and Go `cgo` (`zero bind`) |
| `src/tbench_zero/autodiff.py` | Symbolic reverse-mode autodiff emitting Z3-verifiable `.zero` backward kernels (`zero grad`) |
| `src/tbench_zero/dist.py` | Heterogeneous multi-vendor fleet planner, TCP weighted All-Reduce server, and DiLoCo optimizer (`zero plan`) |
| `src/tbench_zero/lsp.py` | JSON-RPC Language Server Protocol server for VS Code / Cursor (`zero lsp`) |
| `src/tbench_zero/bench.py` | Reproducible benchmark harness (`zero bench`) |
| `src/tbench_zero/eval_sdk.py` | RLVR proof-oracle evaluation SDK (`zero eval`) |
| `src/tbench_zero/pkg.py` | Proof-carrying SHA-256 + live Z3 `.smt2` replay bundle packager/verifier (`zero pkg`) |
| `runtime/zero_tensor.{h,c}` | Zero-dependency 16-byte aligned C11 `f32`/`bf16`/`fp16` tensor runtime |
| `src/tbench_zero/interpreter.py` | Native C11 shared-library build/loader (`gcc`/`clang`/`zig cc`/`cl`) + pure-Python fallback binary32 simulator |
| `src/tbench_zero/diagnostics.py` | Source-span rendering with error codes, context metadata, and counterexample formatting |
| `src/tbench_zero/cli.py` | All 11 CLI subcommands (`inspect`, `check`, `build`, `test`, `bind`, `grad`, `plan`, `bench`, `eval`, `lsp`, `pkg`) |

---

## 3. Cross-Vendor GPU Lowering (`codegen/gpu.py`)

A single `.zero` kernel lowers cleanly across NVIDIA and AMD hardware differences without user `#ifdef`s:

| Hardware Detail | `cuda:sm90` / `cuda:sm100` (NVIDIA) | `hip:gfx942` (AMD MI300X) |
|---|---|---|
| Subgroup width `W` | `32` (warp) | `64` (CDNA3 wavefront) |
| Subgroup shuffle reduction | `__shfl_down_sync(0xffffffffu, v, offset)` | `__shfl_down(v, offset, 64)` |
| `block_sum` scratch array | `__shared__ float _zero_reduce_scratch[BLOCK / 32]` | `__shared__ float _zero_reduce_scratch[BLOCK / 64]` |
| Static shared / LDS limit | `49,152` bytes (48 KiB) | `65,536` bytes (64 KiB) |
| Vector 4-lane load/store | `reinterpret_cast<const float4*>(...)` | `reinterpret_cast<const float4*>(...)` |
| Kernel dispatch | `zero_<name><<<grid, block, 0, stream>>>(...)` | `hipLaunchKernelGGL(zero_<name>, grid, block, 0, stream, ...)` |
| Stream type | `cudaStream_t` | `hipStream_t` |

### Emitted Entrypoints per GPU File

Every generated `.cu` and `.hip` file exports three `extern "C"` symbols:
1. `extern "C" __global__ void zero_<kernel>(...)` — raw device kernel (uses `__restrict__` pointers, hoisted loop bounds `_z_stop_N`, and target-tuned `zero_block_sum<BLOCK, W>`).
2. `extern "C" int zero_validate_<kernel>(...)` — host-side contract validator checking ABI dimension bounds, `NULL` pointers, 16-byte alignment for vectorized tensors, `isfinite(...)` on `f32` scalars, every scalar `requires(...)` predicate, byte-range pointer non-aliasing (`zero_ptrs_overlap`), and hardware grid bounds.
3. `extern "C" int zero_launch_<kernel>(..., cudaStream_t|hipStream_t stream)` — calls `zero_validate_<kernel>`, dispatches the kernel on `stream`, and checks `cudaGetLastError()` / `hipGetLastError()`.

---

## 4. Phase-Based CPU C11 Execution (`codegen/c11.py`)

Because GPU threads within a workgroup execute concurrently and synchronize at `sync_threads()` and `block_sum(...)`, naive sequential thread loops cannot execute barriers or shared-memory exchanges accurately.

Zero solves this by compiling each kernel into a **deterministic phase-based workgroup simulator** in standard C11:
- Each block allocates thread-local scalar state arrays (`_v_<name>[BLOCK_THREADS]`) and workgroup shared buffers on the stack/heap.
- Straight-line statements between barriers execute across all `BLOCK_THREADS` simulated threads (`tx`, `ty`), synchronizing at every `sync_threads()` and `block_sum(...)` phase boundary.
- `block_sum(...)` simulates exact subgroup-width reduction trees for either `subgroup_width=32` (NVIDIA) or `subgroup_width=64` (AMD) via `--cpu-subgroup 32|64`, catching warp-vs-wavefront ordering differences offline on any laptop.
- Generated `.c` and `.h` files compile cleanly with `-std=c11 -Wall -Wextra -Werror` under GCC, Clang (including `-fsanitize=address,undefined`), Zig CC, and MSVC.

---

## 5. Runtime Guard Return Codes

Both `zero_validate_<kernel>` / `zero_launch_<kernel>` (CUDA/HIP) and `zero_<kernel>_cpu` (C11) return identical integer status codes:

| Return Code | Condition |
|---|---|
| `0` | Validation passed and kernel executed / launched cleanly |
| `1` | `NULL` pointer passed for a tensor parameter |
| `2` | Tensor accessed with `load4`/`store4` is not 16-byte aligned (`((uintptr_t)ptr & 15u) != 0`) |
| `3` | Non-finite (`NaN` or `+/-Inf`) `f32` scalar parameter |
| `4` | `dim > 2^31 - 1`, violated `requires(...)` predicate, or invalid launch grid dimension |
| `5` | CUDA/HIP driver launch error (`cudaGetLastError() != cudaSuccess` or `hipGetLastError() != hipSuccess`) |
| `6` | Byte-range overlap between an `Out` buffer and any `In` or other `Out` buffer (`zero_ptrs_overlap`) |

---

## 6. Machine-Readable Artifacts

- **`<kernel>.abi.json` (`schema: "zero.abi/0.1"`):** Lists compiler version, kernel/CPU entrypoint names, block geometry, ordered scalar and tensor parameter metadata (access mode, dtype, symbolic shape), and all compiled `TargetSpec` descriptors. Designed for automated binding generators (PyTorch, Rust, Go, CMake).
- **`<kernel>.verify.json` (`schema: "zero.verify/0.1"`):** Records Z3 version, `source_sha256`, per-target resource budgets (`user_shared_bytes`, `reduction_scratch_bytes`, `total_shared_bytes`, `shared_limit_bytes`), obligation statuses (`PROVED`, `PROVED_WITH_LAUNCH_GUARDS`, `PROVED_WITH_INPUT_CONTRACT`), enforced `launch_checks`, and documented `input_assumptions`.
- **`proofs/<kernel>.<target>.<obligation>.smt2`:** Self-contained SMT-LIB2 scripts for every Z3 query discharged during compilation.
