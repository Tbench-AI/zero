# Tbench Zero

**Write a GPU kernel once. Prove memory bounds, alignment, integer safety, numerical preconditions, barrier uniformity, and shared-memory race freedom before launch. Compile cleanly to zero-dependency NVIDIA CUDA, AMD ROCm HIP, and portable CPU C11.**

Zero (`tbench-zero`) is an Apache-2.0 verifying GPU kernel language and ahead-of-time (AOT) compiler built for AI infrastructure, inference, and kernel engineering teams targeting both **NVIDIA** (`sm_90` H100, `sm_100` B200) and **AMD** (`gfx942` MI300X) GPUs without single-vendor lock-in.

---

## Where Zero Sits: Python vs. Go vs. Rust vs. CUDA/Triton vs. Zero

Zero does **not** replace Python, Go, or Rust. It compiles the **verified GPU kernel layer** that Python (PyTorch/JAX), C++, Rust, and Go call through a standard, zero-dependency C ABI (`extern "C"`):

| Language / Tool | Primary Role | Execution Target | Core Strength | What It Does Not Prove |
|---|---|---|---|---|
| **Python** | ML orchestration & glue | CPU (interpreted) | Massive ecosystem (PyTorch, vLLM, SGLang, Hugging Face) | Cannot run natively on GPU threads; delegates compute to compiled kernels |
| **Go** | Cloud & serving planes | CPU (compiled + GC) | Fast builds, goroutines, distributed infra | No GPU kernel backend; garbage collection prevents bare-metal GPU execution |
| **Rust** | Memory-safe systems code | CPU (compiled, no GC) | Ownership/borrow checker eliminates CPU data races & UAF | Not built for GPU SIMT semantics (32- vs 64-lane subgroups, LDS budgets, divergent barriers, `NaN` domain proofs) |
| **CUDA C++ / HIP** | Hand-written GPU kernels | NVIDIA or AMD GPU | Full hardware control & peak throughput | Unchecked bounds, silent warp-size portability bugs, divergent `__syncthreads()` deadlocks |
| **OpenAI Triton** | High-level Python GPU DSL | GPU (JIT via LLVM) | Fast authoring & strong auto-scheduling | No static symbolic proof across all shapes, no replayable `.smt2` certificates, runtime Python/compiler stack |
| **Tbench Zero (`.zero`)** | **Verified GPU kernel AOT compiler** | **CUDA (`.cu`), AMD HIP (`.hip`), CPU C11 (`.c`/`.h`)** | **Z3 SMT + outward-rounded `f32` proofs across all symbolic shapes; zero-dependency C ABI output** | Not a general-purpose web/OS language; v0.1 focuses on FP32 correctness before Tensor Core / MFMA schedules (see [LIMITATIONS.md](LIMITATIONS.md)) |

Because every compiled Zero kernel emits standalone `.cu`, `.hip`, `.c`, and `.h` files with **zero Python or Z3 runtime dependencies**, you keep 100% of the **PyTorch, vLLM, Rust, Go, and C++ ecosystems** and plug verified Zero kernels directly underneath them. See [docs/INTEROP.md](docs/INTEROP.md) and [examples/interop/](examples/interop/).

---

## Compiler Architecture

```text
   kernel.zero (Python-like surface syntax, never eval/exec'd)
        │
        ▼
  [1] Whitelist AST Frontend (src/tbench_zero/frontend.py)
      Strict grammar & static typing (dim, i32, i64, f32, bool, In/Out tensors, vec4_f32)
        │
        ▼
  [2] Typed Structured IR (src/tbench_zero/ir.py)
      Immutable parameters, explicit launch grid/block, shared buffers, structured loops
        │
        ▼
  [3] Target-Parameterized Formal Verifier (src/tbench_zero/verify/verifier.py)
      Evaluated against: cuda:sm90 | cuda:sm100 | hip:gfx942 | cpu:c11
      ├── Pass 0: Contract satisfiability (Z1501) + positive launch grids (Z1105)
      ├── Pass 1: Global tensor bounds (Z1001), signed i64 overflow & portable // % (Z1002)
      ├── Pass 2: Shared/LDS index bounds (Z1101) & target byte budget (Z1102: 48 KiB vs 64 KiB)
      ├── Pass 3: 16-byte vector load4/store4 alignment & tail bounds (Z1201, Z1202)
      ├── Pass 4: Outward-rounded IEEE-754 binary32 intervals & Z3 domain proofs (Z1301, Z1302)
      └── Pass 5: Two-thread symbolic barrier uniformity (Z1401) & phase shared race check (Z1402)
        │
        ▼ (emits artifacts ONLY if all obligations pass)
  [4] Zero-Dependency Codegen (src/tbench_zero/codegen/)
      ├── <kernel>.sm90.cu      NVIDIA H100 CUDA C++17 (32-lane warp reduction + host validator)
      ├── <kernel>.sm100.cu     NVIDIA B200 CUDA C++17 (32-lane warp reduction + host validator)
      ├── <kernel>.gfx942.hip   AMD MI300X ROCm HIP C++17 (64-lane wavefront reduction + host validator)
      ├── <kernel>.c / .h       Portable phase-based CPU C11 simulator + extern "C" header
      ├── <kernel>.abi.json     Machine-readable launch & parameter schema (zero.abi/0.1)
      ├── <kernel>.verify.json  Proof summary, resource budgets & launch guards (zero.verify/0.1)
      └── proofs/*.smt2         Replayable SMT-LIB2 solver queries verifiable directly in Z3
```

---

## Live Example: Catching GPU Bugs Before Launch

### 1. Off-by-one GEMM tail bug (`examples/unsafe_bounds.zero`)

A subtle `<=` instead of `<` passes square power-of-two unit tests and silently reads out of bounds on odd dimensions:

```python
for p in range(0, K, T):
    a[ty, tx] = A[i, p + tx] if i < M and p + tx <= K else 0.0
```

Running `zero check examples/unsafe_bounds.zero` returns a minimal Z3 counterexample in milliseconds:

```text
ZERO  gemm_unsafe_bounds [cuda:sm90] -> FAILED (block=256, subgroup=32, smem=2048/49152 B, solver=z3 5.5.0)

error[Z1001]: Global tensor access on `A` may exceed its shape.
  --> examples/unsafe_bounds.zero:25:21
     |
  25 |         a[ty, tx] = A[i, p + tx] if i < M and p + tx <= K else 0.0
     |                     ^^^^^^^^^^^^

  tensor: A
  shape: [M, K]
  failing_axis: 1
  index_expr: (p + tx)

  counterexample:
    M = 1, N = 1, K = 1
    blockIdx.x = 0, blockIdx.y = 0
    threadIdx.x = 1, threadIdx.y = 0, p = 0

  help: Tighten the index guard (e.g., use `<` instead of `<=`) or add a `requires(...)` divisibility clause.
```

### 2. Divergent GPU barrier deadlock (`examples/unsafe_barrier.zero`)

```python
if t < 128:
    sync_threads()
```

`zero check examples/unsafe_barrier.zero` proves two threads in the same workgroup diverge:

```text
error[Z1401]: Non-uniform workgroup barrier (`sync_threads`) can deadlock on GPU hardware.
  --> examples/unsafe_barrier.zero:15:9
     |
  15 |         sync_threads()
     |         ^^^^^^^^^^^^^^

  predicate: (t < 128)
  workgroup_size: 256
  behavior: thread_a enters barrier (predicate=true) while thread_b skips barrier (predicate=false)

  counterexample:
    N = 1, thread_a.x = 0, thread_b.x = 128
```

### 3. Verified Fused Residual RMSNorm (`kernels/add_rms.zero`)

Write the kernel once with explicit preconditions and portable collectives:

```python
T: const = 256
BLOCK_SIZE: const = 4 * T

@kernel(grid=(N,), block=(T,))
def add_rms(N: dim, D: dim, eps: f32, x: In[f32, N, D], skip: In[f32, N, D], w: In[f32, D], y: Out[f32, N, D]):
    requires(N > 0 and D > 0 and D <= 16384)
    requires(D % BLOCK_SIZE == 0)
    requires(isfinite(eps) and eps > 0.0 and eps <= 1.0)
    requires(bounded(x, 1024.0) and bounded(skip, 1024.0) and bounded(w, 1024.0))
    r = bid(0)
    t = tid(0)
    ss = 0.0
    for b in range(0, D, BLOCK_SIZE):
        j = b + 4 * t
        u = load4(x, r, j) + load4(skip, r, j)
        ss = ss + dot4(u, u)
    s = block_sum(ss)
    inv = 1.0 / sqrt(s / f32(D) + eps)
    for b in range(0, D, BLOCK_SIZE):
        j = b + 4 * t
        u = load4(x, r, j) + load4(skip, r, j)
        store4(y, r, j, (u * inv) * load4(w, j))
```

Zero automatically emits `zero_block_sum<256, 32>` (32 B shared scratch) for `cuda:sm90`/`cuda:sm100` and `zero_block_sum<256, 64>` (16 B LDS scratch) for `hip:gfx942`, paired with `zero_validate_add_rms(...)` runtime guards (NULL, 16-byte alignment, `isfinite`, precondition predicates, and byte-range non-aliasing) and `zero_launch_add_rms(..., stream)`.

---

## Quickstart (Runs Offline on Any Laptop, Zero GPU Required)

```bash
pip install -e ".[verify,test]"

# 1. Catch real kernel bugs with exact Z3 counterexamples
zero check examples/unsafe_bounds.zero
zero check examples/unsafe_barrier.zero
zero check examples/unsafe_epsilon.zero

# 2. Verify reference kernels across H100, B200, MI300X, and CPU C11
zero check kernels/add_rms.zero --target all
zero check kernels/gemm.zero --target all

# 3. Emit standalone .cu, .hip, .c/.h, ABI JSON, verification certificate, and .smt2 proofs
zero build kernels/add_rms.zero --target all --out build/add_rms
zero build kernels/gemm.zero --target all --out build/gemm

# 4. Run offline differential numerical tests (simulates both NVIDIA warp=32 and AMD wave=64)
zero test kernels/add_rms.zero --cpu-subgroup 64
zero test kernels/gemm.zero

# 5. Inspect lowered typed IR
zero inspect kernels/gemm.zero
```

---

## Target Hardware Profiles

| Target ID | Backend | Arch | Subgroup Width | Static Shared / LDS Limit | Emitted File |
|---|---|---|---|---|---|
| `cuda:sm90` | CUDA C++17 | `sm_90` (NVIDIA H100) | 32-lane warp | 48 KiB (49,152 B) | `<kernel>.sm90.cu` |
| `cuda:sm100` | CUDA C++17 | `sm_100` (NVIDIA B200) | 32-lane warp | 48 KiB (49,152 B) | `<kernel>.sm100.cu` |
| `hip:gfx942` | ROCm HIP C++17 | `gfx942` (AMD MI300X) | 64-lane wavefront | 64 KiB (65,536 B) | `<kernel>.gfx942.hip` |
| `cpu:c11` | Portable C11 | Host CPU | 32 or 64 (`--cpu-subgroup`) | 48 KiB portable budget | `<kernel>.c` + `<kernel>.h` |

Aliases accepted by `--target`: `all`, `cuda`, `hip`, `rocm`, `cpu`, `c11`, or any comma-separated combination.

---

## Documentation

| Document | Contents |
|---|---|
| [SPEC.md](SPEC.md) | Formal v0.1 language specification, grammar summary, ABI & exit codes |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Compiler stages, IR design, host runtime guards (`rc 0..6`), phase-based C11 execution, ABI/verify JSON schemas |
| [docs/LANGUAGE.md](docs/LANGUAGE.md) | Complete `.zero` tutorial, types, intrinsics, scoping/mutability rules, and full diagnostic reference (`Z0000`–`Z2002`) |
| [docs/VERIFICATION.md](docs/VERIFICATION.md) | Mathematical specification of all 6 proof passes, outward-rounded binary32 intervals, and replaying `.smt2` certificates |
| [docs/INTEROP.md](docs/INTEROP.md) | Calling Zero-compiled kernels from **Python / PyTorch**, **C / C++**, **Rust FFI**, and **Go `cgo`** |
| [docs/USE_CASES.md](docs/USE_CASES.md) | Production workflows (LLM kernel-synthesis verification loops, NVIDIA <-> AMD portability, zero-dep serving) & roadmap |
| [LIMITATIONS.md](LIMITATIONS.md) | Explicit Trusted Computing Base (TCB), v0.1 scope boundaries, and CI vs. live GPU hardware honesty |

---

## Verification & CI Honesty

Every push runs live CI across:
- **Python 3.11 / 3.12 / 3.13** on `ubuntu-latest` and `windows-latest` (`compileall -W error::SyntaxWarning` + unit and adversarial soundness regression suites).
- **NVIDIA CUDA compilation** using real `nvcc` inside `nvidia/cuda:12.8.0-devel-ubuntu22.04` targeting `-arch=sm_90` and `-arch=sm_100`.
- **AMD ROCm HIP compilation** using real `/opt/rocm/bin/hipcc` inside `rocm/dev-ubuntu-22.04:6.4.3` targeting `--offload-arch=gfx942`.
- **CPU C11 native execution** with GCC differential tests (`subgroup=32` & `64`) plus Clang `-std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined` (ASan/UBSan).

We do **not** publish synthetic or unmeasured GPU hardware speedups. Live H100/B200/MI300X runtime benchmarks are tracked in [Issue #2](https://github.com/Tbench-AI/zero/issues/2).

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE).
