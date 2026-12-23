# Tbench Zero

**Write a GPU kernel once. Verify its memory, alignment, numerical-domain, and synchronization safety before launch. Compile cleanly to NVIDIA CUDA, AMD ROCm HIP, and portable CPU C11.**

Zero (`tbench-zero`) is an Apache-2.0 verifying GPU kernel compiler built for AI/ML infrastructure teams targeting both NVIDIA (H100 `sm_90`, B200 `sm_100`) and AMD (MI300X `gfx942`) hardware.

---

## Why Zero?

Writing portable GPU kernels across NVIDIA CUDA (32-lane warps, 48 KiB static shared memory) and AMD ROCm HIP (64-lane CDNA3 wavefronts, 64 KiB LDS) still breaks silently in production:

- Off-by-one tile guards that pass power-of-two shapes and read out of bounds on partial tails.
- Hardcoded 32-lane warp masks (`0xffffffffu`) that silently drop upper lanes `32..63` on AMD MI300X.
- Divergent `__syncthreads()` inside thread-dependent branches that pass unit tests and hang clusters.
- Missing numerical preconditions (like `eps > 0.0`) that trigger division-by-zero / `NaN` gradients on zero rows.

Zero parses `.zero` kernels through a strict whitelist AST (never `eval`/`exec`), lowers them to a typed structured IR, discharges safety obligations via **Z3 SMT**, and emits standalone, zero-dependency **CUDA C++17 (`.cu`)**, **HIP C++17 (`.hip`)**, and **phase-based CPU C11 (`.c`/`.h`)** source.

---

## Quickstart (Runs Offline on Any Laptop, Zero GPU Required)

```bash
pip install -e ".[verify,test]"

# 1. Catch a deliberate off-by-one GEMM bug before launch (returns exact Z3 counterexample)
zero check examples/unsafe_bounds.zero

# 2. Catch a GPU deadlock caused by a divergent barrier
zero check examples/unsafe_barrier.zero

# 3. Verify fused residual RMSNorm and tiled GEMM across H100, B200, MI300X, and CPU C11
zero check kernels/add_rms.zero --target all
zero check kernels/gemm.zero --target all

# 4. Emit standalone .cu, .hip, .c/.h, ABI manifest, and replayable .smt2 proof queries
zero build kernels/add_rms.zero --target all --out build

# 5. Run differential numerical tests offline (supports both warp=32 and AMD wave=64 simulation)
zero test kernels/add_rms.zero --cpu-subgroup 64
zero test kernels/gemm.zero
```

---

## What `zero check` Proves (v0.1)

| Pass | Diagnostic | What It Proves / Catches |
|---|---|---|
| **Contract Satisfiability** | `Z1501` | Rejects contradictory `requires(...)` assumptions so proofs cannot pass vacuously. |
| **Global Tensor Bounds** | `Z1001`, `Z1002`, `Z1202` | Proves `0 <= idx < shape` and portable nonnegative integer `//`/`%`/`ceildiv` semantics across all symbolic launch shapes with minimized counterexamples. |
| **Shared Memory & Grid** | `Z1101`, `Z1102`, `Z1105` | Proves shared-tile index bounds, positive launch grids, and static shared/LDS byte budgets (including target reduction scratch). |
| **16-Byte Vector Alignment** | `Z1201` | Proves `load4`/`store4` element offsets satisfy `offset % 4 == 0` (paired with runtime base-pointer alignment checks). |
| **Numerical Domains** | `Z1301`, `Z1302` | Interval + Z3 checks on division denominators, `sqrt(...)` nonnegativity, and documented `bounded(...)` input contracts. |
| **Barrier & Shared Races** | `Z1401`, `Z1402` | Two-thread symbolic uniformity checks for `sync_threads()` / `block_sum()` plus phase-based shared-memory race detection (including missing loop-backedge barriers). |

---

## Architecture & Scope Honesty

- Generated `.cu`, `.hip`, and `.c` artifacts have **zero Python or Z3 runtime dependencies**.
- CI validates generated CUDA with `nvcc -arch=sm_90` and `sm_100` (`nvidia/cuda:12.8.0-devel-ubuntu22.04`), AMD HIP with `hipcc --offload-arch=gfx942` (`rocm/dev-ubuntu-22.04:6.4.3`), and CPU C11 with GCC, Clang ASan/UBSan execution, and Windows MSVC.
- See [SPEC.md](SPEC.md) for the v0.1 language grammar and [LIMITATIONS.md](LIMITATIONS.md) for the exact trusted computing base and roadmap (`bf16`/`fp16`, RoPE, SwiGLU, backward kernels, and tensor-core/MFMA schedules).

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE).
