# Tbench Zero Language Guide & Diagnostic Reference

This guide covers writing `.zero` kernels from scratch and resolving every compiler and verifier diagnostic (`Z0000`–`Z2002`).

---

## 1. Anatomy of a `.zero` Kernel

```python
# 1. Optional compile-time integer constants
T: const = 16

# 2. Launch geometry decorator: 1D or 2D grid and block
@kernel(grid=(ceildiv(N, T), ceildiv(M, T)), block=(T, T))
def gemm(
    M: dim,            # Immutable symbolic dimension (uint64_t, <= 2^31 - 1)
    N: dim,
    K: dim,
    A: In[f32, M, K],  # Read-only row-major tensor (const float *)
    B: In[f32, K, N],
    C: Out[f32, M, N], # Write-only row-major tensor (float *)
):
    # 3. Leading preconditions (verified satisfiable & checked at launch)
    requires(M > 0 and N > 0 and K > 0 and K <= 16384)
    requires(bounded(A, 1024.0) and bounded(B, 1024.0))

    # 4. Top-level static workgroup shared / LDS buffers
    a = shared(f32, T, T)
    b = shared(f32, T, T)

    # 5. Thread & workgroup coordinates
    tx = tid(0)
    ty = tid(1)
    i = bid(1) * T + ty
    j = bid(0) * T + tx

    # 6. Structured loops & workgroup-uniform barriers
    acc = 0.0
    for p in range(0, K, T):
        a[ty, tx] = A[i, p + tx] if i < M and p + tx < K else 0.0
        b[ty, tx] = B[p + ty, j] if p + ty < K and j < N else 0.0
        sync_threads()
        for k in range(0, T, 1):
            acc = acc + a[ty, k] * b[k, tx]
        sync_threads()

    if i < M and j < N:
        C[i, j] = acc
```

### Key Rules to Remember
- **Every `for` loop takes explicit `(start, stop, step)`** with a positive compile-time constant `step`. The `stop` bound is evaluated once before loop entry (matching Python `range()`).
- **Parameters are immutable (`Z0042`).** Do not reassign `M`, `N`, `eps`, or tensor bindings inside a kernel.
- **No implicit float/int mixing (`Z0025`).** Use `f32(n)` to convert integers to `f32`, and use `//` for integer division vs `/` for `f32` division.
- **Always pair shared-memory tiles inside loops with a trailing `sync_threads()`.** Without the second `sync_threads()` in `gemm` above, iteration `p + T` can overwrite `a[ty, tx]` while another thread in the same workgroup is still reading `a[ty, k]` from iteration `p` — Zero catches that loop-backedge race with `Z1402`.
- **Vectorized loads (`load4` / `store4`):** Require the flat element index to be proved divisible by `4` (`Z1201`) and `offset + 3 < total_elements` (`Z1202`), plus 16-byte aligned base pointers (checked at host launch, `rc = 2`).

---

## 2. Diagnostic Reference (`Z0000`–`Z2002`)

### Frontend Syntax & Type Errors (`Z0000`–`Z0049`)

| Code | Cause | How to Fix |
|---|---|---|
| `Z0000` | Python syntax error in `.zero` file | Fix Python-3.11-compatible syntax at reported line/column |
| `Z0001` | Module contains no `@kernel` definitions | Add at least one `@kernel(...) def name(...):` |
| `Z0002` | Invalid or duplicate top-level statement | Top level allows only `NAME: const = <int_expr>` and `@kernel` defs |
| `Z0003` | Unknown or unsupported compile-time constant expression | Use integer literals, earlier `const`s, and `+ - * // %` |
| `Z0004` | Division or modulo by zero in compile-time constant | Ensure constant divisor is non-zero |
| `Z0007` | Invalid `@kernel(grid=..., block=...)` specification | Pass 1- or 2-tuples; `block` must be positive compile-time constants |
| `Z0008` | Invalid `requires(...)` placement or non-`bool` argument | Place `requires(...)` only as leading statements in `@kernel` |
| `Z0009` | Unsupported AST statement or disallowed Python construct | Stay within the `.zero` whitelist (no imports, lambdas, slices, `while`) |
| `Z0010`–`Z0013` | Missing/invalid parameter type annotation or tensor shape | Annotate every parameter with `dim`, `i32`, `i64`, `f32`, `In[...]`, or `Out[...]` |
| `Z0020`–`Z0028` | Literal overflow, undefined variable, type mismatch, reading `Out`, or rank mismatch | Match types/ranks explicitly; read only `In[...]` or `shared(...)` |
| `Z0030`–`Z0032` | Unknown function call, bad intrinsic arguments, or nested `block_sum`/`block_max` | Call only built-in Zero intrinsics (`bid`, `tid`, `load4`, `store4`, `dot4`, `block_sum`, `block_max`, `sync_threads`, `ceildiv`, `f32`, `sqrt`, `exp`, `log`, `sin`, `cos`, `abs`, `max`, `min`) and assign `block_sum`/`block_max` directly to a local variable |
| `Z0040` | Writing to read-only `In[...]` tensor | Write only to `Out[...]` tensors or `shared(...)` arrays |
| `Z0041` | Reassigning local variable with a different type | Keep each local variable's static type fixed |
| `Z0042` | Reassigning an immutable kernel parameter or loop index | Bind a new local variable instead of mutating parameters |

### Formal Verification Failures (`Z1001`–`Z1501`)

| Code | Pass | What Failed | Typical Fix |
|---|---|---|---|
| `Z1001` | Global Bounds | Global tensor index `< 0` or `>= shape[axis]` | Tighten guard (`<` instead of `<=`) or add `requires(...)` bound |
| `Z1002` | Integer Safety | Possible negative dividend / non-positive divisor in `//` `%` `ceildiv`, or signed `int64_t` overflow | Add `requires(x >= 0)` / `requires(d <= ...)` upper bounds |
| `Z1101` | Shared Bounds | Shared/LDS array index out of `[0, dim)` | Clamp or guard shared index with thread/loop bounds |
| `Z1102` | Shared Budget | `user_shared_bytes + reduction_scratch_bytes > target.static_shared_limit` | Reduce tile dimensions to fit 48 KiB (NVIDIA/CPU) or 64 KiB (MI300X) |
| `Z1103` | Block Size | `block_threads > target.max_threads_per_block` (`1024`) | Shrink `block=(...)` dimensions |
| `Z1104` | Subgroup Multiple | `block_sum(...)` used with `block_threads % subgroup_width != 0` | Make `block_threads` a multiple of `64` (portable across warp-32 and wave-64) |
| `Z1105` | Launch Grid | A `grid` axis may be `<= 0` under `requires(...)` | Add `requires(N > 0)` (or equivalent) for every grid dimension |
| `Z1201` | 16B Alignment | `load4`/`store4` flat element offset is not proved divisible by `4` | Ensure leading stride and offset are multiples of `4` (`requires(D % BLOCK_SIZE == 0)`) |
| `Z1202` | Vector Tail Bounds | `load4`/`store4` lanes `[off .. off + 3]` may exceed tensor size | Add divisibility precondition or guard `off + 3 < size` |
| `Z1301` | Division Domain | Float denominator interval includes `0.0` or overflows `f32` | Add `requires(eps > 0.0 and isfinite(eps))` and `bounded(...)` contracts |
| `Z1302` | Math / Finite Domain | `sqrt(x)` `< 0`, `log(x)` `<= 0`, `exp(x)` `> 88.0`, or expression may overflow to `Inf`/`NaN` | Prove argument stays in valid finite domain (e.g., shift logits by `block_max` + `min(x - m, 0.0)` before `exp`, add `eps > 0` before `sqrt`/`log`) and tighten `bounded(...)` |
| `Z1401` | Barrier Uniformity | `sync_threads()` or `block_sum()` reachable by `thread_a` while skipped by `thread_b` | Hoist barriers out of thread-dependent `if` or non-uniform `for` loops |
| `Z1402` | Shared Race | Distinct threads `thread_a != thread_b` may conflict on the same `shared` element without an intervening barrier | Insert `sync_threads()` between shared writes and cross-thread reads (including loop back-edges) |
| `Z1501` | Contract SAT | `requires(...)` predicates are mutually contradictory | Fix impossible preconditions so the launch contract is satisfiable |

### Solver / Environment Errors (`Z2001`–`Z2002`)

| Code | Cause | How to Fix |
|---|---|---|
| `Z2001` | `z3-solver` Python package not installed (exit code `2`) | Run `pip install -e ".[verify]"` |
| `Z2002` | Z3 returned `unknown` or hit `--timeout-ms` (exit code `3`) | Simplify nonlinear index arithmetic or raise `--timeout-ms` |
