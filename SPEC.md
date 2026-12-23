# Tbench Zero v0.1 Language Specification

Zero `.zero` files use a restricted, statically typed, Python-3.11-compatible surface syntax parsed exclusively via a whitelist AST visitor (`ast.parse` -> `src/tbench_zero/frontend.py`). `.zero` source files are **never** executed with Python `eval`, `exec`, or `import`.

---

## 1. Module Structure

A `.zero` module consists solely of:
1. **Top-level compile-time integer constants:**
   ```python
   NAME: const = <const_int_expr>
   ```
   Supported constant expression operators: integer literals, previously defined `const` names, unary `+`/`-`, and binary `+`, `-`, `*`, `//`, `%` (division/modulo by zero rejected with `Z0004`). Duplicate constant names are rejected (`Z0002`).
2. **One or more `@kernel` definitions:**
   ```python
   @kernel(grid=(gx,) | (gx, gy), block=(bx,) | (bx, by))
   def kernel_name(param1: Type1, ...):
       requires(...)
       ...
   ```
   - `grid` must be a 1-tuple or 2-tuple of integer expressions referencing only `dim` parameters, compile-time constants, or `ceildiv(...)`.
   - `block` must be a 1-tuple or 2-tuple of strictly positive compile-time integer constants.
   - Total threads per workgroup `bx * by` must satisfy `1 <= block_threads <= target.max_threads_per_block` (`1024` across all v0.1 targets; `Z1103`).
   - If the kernel calls `block_sum(...)`, `block_threads` must be a multiple of `target.subgroup_width` (`32` on CUDA, `64` on AMD CDNA3; `Z1104`).

---

## 2. Type System

| Type | Kind | ABI / Host C Type | Semantics |
|---|---|---|---|
| `dim` | Scalar parameter | `uint64_t` (checked `<= 2^31 - 1`) | Immutable nonnegative symbolic tensor dimension |
| `i32` | Scalar parameter / local | `int32_t` (promoted to `int64_t` in IR arithmetic) | Signed 32-bit integer |
| `i64` | Scalar parameter / local | `int64_t` | Signed 64-bit integer; arithmetic overflow proved absent (`Z1002`) |
| `f32` | Scalar parameter / local | `float` | IEEE-754 binary32 under `strict-f32` profile |
| `bool` | Local / predicate | `bool` | Logical predicate (`and`, `or`, `not`, comparisons) |
| `In[f32, d0, ...]` | Tensor parameter | `const float *` | Read-only row-major contiguous buffer; writing rejected (`Z0040`) |
| `Out[f32, d0, ...]` | Tensor parameter | `float *` | Write-only row-major contiguous buffer; reading rejected (`Z0028`) |
| `vec4_f32` | Inferred local value | `float4` / `zero_f32x4` | 4-lane `f32` vector produced by `load4(...)` and elementwise vector ops |

### Scoping & Mutability Rules
- **Kernel parameters (`dim`, `i32`, `i64`, `f32`, tensors) are strictly immutable** (`Z0042`). Tensor shapes always refer to the original immutable `dim` parameters.
- Local variables are statically typed on first assignment; reassigning a local variable to a different type is rejected (`Z0041`).
- Loop variables (`for idx in range(start, stop, step):`) cannot be reassigned inside the loop body and are bound as `i64`.
- Loop upper bounds (`stop`) are evaluated **once** before the loop begins (`const int64_t _z_stop_N = ...;` in emitted C11/CUDA/HIP), matching Python `range()` and Z3 verification semantics even if a variable used in `stop` is reassigned in the loop body.
- `shared(f32, d0, ...)` declarations are permitted only at kernel top level with positive compile-time constant dimensions.

---

## 3. Built-In Intrinsics

| Intrinsic | Allowed Context | Signature / Behavior |
|---|---|---|
| `requires(pred)` | Leading statements inside `@kernel` only | Declares a symbolic precondition; verified satisfiable (`Z1501`) and enforced at host launch |
| `isfinite(x)` | Inside `requires(...)` | Declares scalar `f32` parameter `x` is finite (not `NaN`, not `+/-Inf`) |
| `bounded(T, limit)` | Inside `requires(...)` | Declares every element `v` of `In[f32, ...]` tensor `T` satisfies `|v| <= limit` (finite positive float literal) |
| `shared(f32, d0, ...)` | Kernel top-level assignment | Allocates static workgroup shared memory / AMD LDS array of `f32` |
| `bid(axis)` | Kernel body | Workgroup index (`blockIdx.x` for `0`, `blockIdx.y` for `1`); axis must be `< len(grid)` |
| `tid(axis)` | Kernel body | Thread index within workgroup (`threadIdx.x` for `0`, `threadIdx.y` for `1`); axis must be `< len(block)` |
| `ceildiv(a, b)` | `grid` or kernel body | Ceiling integer division `(a + b - 1) // b`; requires `a >= 0` and compile-time constant `b > 0` (`Z1002`) |
| `f32(x)` | Kernel body | Explicit numeric conversion from integer (`i32`/`i64`/`dim`) to `f32` |
| `sqrt(x)` | Kernel body | IEEE-754 binary32 square root; verifier proves `x >= 0.0` (`Z1302`) |
| `load4(T, i0, ...)` | Kernel body | 16-byte aligned 4-lane vector load from `In[f32, ...]`; proves offset `% 4 == 0` (`Z1201`) and `offset + 3 < size` (`Z1202`) |
| `store4(T, i0, ..., v)` | Kernel body | 16-byte aligned 4-lane vector store to `Out[f32, ...]`; same alignment and tail bounds proofs |
| `dot4(a, b)` | Kernel body | 4-lane `vec4_f32` dot product returning scalar `f32` (`a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w`) |
| `sync_threads()` | Workgroup-uniform control flow | Full workgroup barrier (`__syncthreads()`); non-uniform calls rejected (`Z1401`) |
| `block_sum(v)` | Workgroup-uniform control flow | Workgroup-wide sum reduction of `f32` `v` across all threads; lowers to warp-32 (CUDA) or wave-64 (HIP) shuffle + shared scratch |

---

## 4. Portable Integer & Floating-Point Semantics

1. **Portable Integer Division & Modulo (`Z1002`):**
   C/CUDA/HIP use truncating division toward zero, whereas Python and Z3 `Int` use Euclidean/floor division. To make all backends semantically identical, Zero requires every integer `a // b` and `a % b` to have a Z3 proof that `a >= 0` and `b > 0` under the active path condition, and every `ceildiv(a, b)` to have `a >= 0` with constant `b > 0`.
2. **Signed 64-Bit Overflow Freedom (`Z1002`):**
   Every integer `+`, `-`, `*`, unary `-`, `ceildiv` numerator `a + b - 1`, and loop-terminal increment `idx + step` is proved to remain inside `[-2^63, 2^63 - 1]` under `requires(...)`, eliminating C/C++ signed overflow undefined behavior.
3. **Positive Launch Grids (`Z1105`):**
   Every axis of `grid=(...)` is proved strictly positive (`> 0`) under `requires(...)`.
4. **Strict Binary32 Numerical Profile (`strict-f32`):**
   Float intervals are computed using sound outward-rounded IEEE-754 binary32 bounds (`_f32_down`, `_f32_up`), rejecting division by zero (`Z1301`), negative `sqrt` inputs (`Z1302`), and potential `Inf`/`NaN` overflow.
5. **Host Launcher Contract (`zero_validate_<kernel>`):**
   Generated CUDA, HIP, and C11 host entrypoints enforce before kernel launch:
   - `rc = 0`: Success.
   - `rc = 1`: `NULL` tensor pointer.
   - `rc = 2`: Tensor pointer not 16-byte aligned (for tensors accessed via `load4`/`store4`).
   - `rc = 3`: Non-finite `f32` scalar parameter (`NaN` or `+/-Inf`).
   - `rc = 4`: `dim` out of ABI range (`> 2^31 - 1`), failed `requires(...)` predicate, or invalid launch grid.
   - `rc = 5`: Underlying CUDA/HIP kernel launch error (`cudaGetLastError()` / `hipGetLastError()`).
   - `rc = 6`: Overlapping byte ranges between any `Out` buffer and any `In` or other `Out` buffer.

---

## 5. CLI Exit Codes

| Exit Code | Meaning |
|---|---|
| `0` | Verification passed, artifacts emitted, or differential tests passed |
| `1` | Verification counterexample, syntax/type error, or differential test failure |
| `2` | CLI usage error, file I/O error, or missing `z3-solver` runtime dependency |
| `3` | Inconclusive SMT proof (`unknown` or solver timeout exceeded) |
