# Tbench Zero v0.1 Language Specification

Zero `.zero` files use a restricted Python-3.11-compatible surface syntax parsed exclusively via a whitelist AST visitor (`.zero` files are never executed with Python `eval`, `exec`, or module import).

## Top-Level Constructs

- Compile-time integer constants: `NAME: const = <const_int_expr>`
- Kernels: `@kernel(grid=(...), block=(...))` decorating `def name(params...):`

## Types

| Type | Meaning |
|---|---|
| `dim` | Symbolic nonnegative integer dimension representable in the launch ABI |
| `i32`, `i64` | Signed integers |
| `f32` | IEEE-754 binary32 under the strict numerical profile |
| `bool` | Logical predicate |
| `In[f32, d0, ...]` | Read-only row-major tensor |
| `Out[f32, d0, ...]` | Write-only row-major tensor |
| `vec4_f32` | Inferred 4-lane `f32` vector returned by `load4(...)` |

## Built-In Intrinsics

- Launch coordinates: `bid(0)`, `bid(1)`, `tid(0)`, `tid(1)`
- Preconditions (leading statements inside `@kernel`): `requires(predicate)`, `isfinite(x)`, `bounded(tensor, limit)`
- Shared memory (kernel top level): `shared(f32, d0, ...)`
- Vectorized global memory (16-byte aligned): `load4(tensor, ...)`, `store4(tensor, ..., vec4)`, `dot4(a, b)`
- Synchronization & collectives (workgroup-uniform control flow required): `sync_threads()`, `block_sum(val)`
- Math & helpers: `ceildiv(a, b)`, `f32(x)`, `sqrt(x)`

## Portable Integer Semantics
- Integer `//` and `%` require proven nonnegative dividends (`>= 0`) and strictly positive divisors (`> 0`), and `ceildiv(a, b)` requires `a >= 0` with a positive compile-time constant `b` (enforced via `Z1002`). Under this domain, Z3 Euclidean arithmetic, Python `//`/`%`, C11, CUDA C++17, and AMD ROCm HIP C++17 division and remainder are identical with zero undefined behavior.
- Every `@kernel` grid axis must be proved strictly positive (`> 0`) under `requires(...)` (`Z1105`).
- Generated host launchers validate scalar preconditions, ABI dimension ranges, 16-byte vector alignment, and byte-range non-aliasing across output/input buffers prior to dispatch.

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Verification passed / artifacts built / differential tests passed |
| `1` | Verification counterexample, syntax/type error, or numerical test failure |
| `2` | CLI, file I/O, or missing `z3-solver` environment error |
| `3` | Inconclusive SMT proof (solver `unknown` or timeout) |
