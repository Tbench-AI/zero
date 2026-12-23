# Tbench Zero Language Guide & Syntax Handbook (v0.3)

This handbook teaches you how to write **both** tiers of Tbench Zero (`.zero`):
1. **Tier 1 — Zero Host Language:** Standalone compiled native programs (`fn`, `struct`, `let`/`var`, loops, `Tensor`, `StrBuf`, `IVec`, file & CLI I/O, `launch`) with zero Python runtime.
2. **Tier 2 — Verified `@kernel` Subset:** Formally proved GPU/CPU kernels compiled to NVIDIA CUDA, AMD ROCm HIP, Apple Metal, Vulkan SPIR-V, and C11.

For the formal EBNF grammar see [SPEC.md](../SPEC.md). For every built-in function and CLI flag see [STDLIB_AND_CLI.md](STDLIB_AND_CLI.md).

---

## 1. Quick Mental Model

A `.zero` file uses clean Python-style indentation, Rust-style static typing (`let`/`var`, `fn ... -> Type`, `i64`/`f32`), and C-level zero-overhead compilation:

- **No Python interpreter at runtime:** `zeroc compile app.zero -o app` emits strict `-std=c11 -Wall -Wextra -Werror` native code and links a standalone OS binary.
- **One file for host + device:** You can define `struct`s, host `fn`s, and formally verified `@kernel`s in the exact same `.zero` file and invoke kernels directly with `launch`.
- **No implicit int/float mixing:** Convert explicitly with `f32(n)`, `i64(x)`, or `i32(x)`. Use `//` for integer division and `/` for `f32` division.

---

## 2. Tier 1: Zero Host Language Syntax

### 2.1 Hello World & Entrypoint
Every standalone executable defines `fn main() -> i32:` (returning `0` on success):

```python
fn main() -> i32:
    print("Hello from native Zero!")
    return 0
```

Run it directly with `zeroc` (zero Python required):
```bash
./native/zeroc run hello.zero
```

### 2.2 Constants, Variables & Mutability
- **Top-level compile-time integer constants:** `NAME: const = <int_expr>` (shared across both host `fn`s and `@kernel`s).
- **Local bindings:** Use `let` for bindings you do not plan to mutate and `var` for mutable variables. Type annotations (`: Type`) are optional when the initializer makes the type unambiguous.

```python
BLOCK: const = 64
DOUBLE_BLOCK: const = BLOCK * 2

fn demo() -> i64:
    let limit: i64 = 10      # explicit type
    let scale = 2.5          # inferred as f32
    var total: i64 = 0       # mutable variable
    total = total + limit
    return total
```

Supported primitive types:
- `i64` — signed 64-bit integer (default for integer literals and `range()` loop variables)
- `i32` — signed 32-bit integer (returned by `main()` and `launch`)
- `f32` — IEEE-754 32-bit float (default for float literals like `1.0`, `1e-5`)
- `bool` — `true`/`false` (or `True`/`False`)
- `str` — immutable null-terminated byte string (`"..."` or `'...'`)
- `void` — omitted return type on `fn`

### 2.3 Control Flow & Expressions
```python
fn classify(n: i64) -> i64:
    if n < 0:
        return -1
    elif n == 0:
        return 0
    else:
        return 1

fn sum_even_up_to(limit: i64) -> i64:
    var acc: i64 = 0
    var i: i64 = 0
    while i <= limit:
        if i % 2 != 0:
            i = i + 1
            continue
        acc = acc + i
        if acc > 1000:
            break
        i = i + 1
    return acc
```

- **Chained comparisons** work naturally: `if 0 <= x < n:` lowers to `(0 <= x) and (x < n)`.
- **Inline conditional select:** `let y: f32 = a if cond else b`.
- **`for` loops** iterate over `range(stop)`, `range(start, stop)`, or `range(start, stop, step)` where `step` is a positive compile-time constant:
```python
var sum: i64 = 0
for i in range(0, 100, 2):
    sum = sum + i
```

### 2.4 Structs (Value Types)
Define record types with `struct`, construct them positionally, read fields with `.`, and mutate fields on local variables:

```python
struct RunStats:
    elements: i64
    rc: i32
    checksum: f32

fn make_stats(n: i64, rc: i32, s: f32) -> RunStats:
    var st = RunStats(n, rc, s)
    st.checksum = st.checksum * 2.0
    return st
```

### 2.5 Native Tensors, Strings, Dynamic Buffers & I/O
Tier 1 provides zero-GC native data structures built right into the compiler:

- **16-byte aligned Tensors (`Tensor`, `TensorBF16`, `TensorFP16`):**
  ```python
  let x = tensor_f32(128)
  tensor_fill(x, 1.5)
  tensor_set(x, 0, 3.0)
  let v: f32 = tensor_get(x, 0)
  let n: i64 = tensor_len(x)
  tensor_free(x)
  ```
- **Growable String Builder (`StrBuf`):**
  ```python
  let out = buf_new()
  buf_push_str(out, "count=")
  buf_push_i64(out, 42)
  print(buf_str(out))
  buf_free(out)
  ```
- **Growable Integer Vector (`IVec`, bounds-checked at runtime):**
  ```python
  let xs = ivec_new()
  ivec_push(xs, 10)
  ivec_push(xs, 20)
  let second: i64 = ivec_get(xs, 1)
  ivec_set(xs, 0, 99)
  ivec_free(xs)
  ```
- **Strings, Files, CLI Args, Printing & Assertions:**
  - `str_len(s)`, `str_byte(s, i)`, `str_eq(a, b)`, `str_eq_slice(src, pos, len, lit)`, `str_slice_eq(src, p1, l1, p2, l2)`
  - `file_read(path) -> str`, `file_write(path, content) -> i32` (`0` on success, `1` on error)
  - `args_count() -> i64`, `args_get(i) -> str`
  - `print(a, b, ...)` — accepts any mix of `str`, `i64`/`i32`, `f32`, and `bool` arguments followed by a newline
  - `assert(cond)` — aborts with line number if false

### 2.6 Calling Verified `@kernel`s from Host Code (`launch`)
Any `@kernel` defined in the same file can be launched directly from `fn`:

```python
T: const = 64

@kernel(grid=(ceildiv(N, T),), block=(T,))
def scale_vec(N: dim, alpha: f32, x: In[f32, N], y: Out[f32, N]):
    requires(N > 0 and isfinite(alpha))
    requires(bounded(x, 1024.0))
    i = bid(0) * T + tid(0)
    if i < N:
        y[i] = alpha * x[i]

fn main() -> i32:
    let n: i64 = 128
    let x = tensor_f32(n)
    let y = tensor_f32(n)
    tensor_fill(x, 2.0)

    let rc: i32 = launch scale_vec(n, 3.0, x, y)
    assert(rc == 0)
    assert(abs(tensor_get(y, 0) - 6.0) < 0.0001)

    tensor_free(x)
    tensor_free(y)
    return 0
```

Before emitting C11, `zeroc` proves `scale_vec` safe across all symbolic `N > 0` via `libz3`. If a bug exists (e.g., `if i <= N:`), compilation fails with a concrete Z3 counterexample (`Z1001`) instead of producing a broken binary.

---

## 3. Tier 2: Verified GPU `@kernel` Guide

### 3.1 Anatomy of a `.zero` Kernel
```python
# 1. Compile-time integer constants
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

### 3.2 Key Rules Inside `@kernel`
- **Immutable parameters (`Z0042`):** Never reassign `M`, `N`, scalar params, loop variables, or tensor handles inside a kernel.
- **No implicit float/int mixing (`Z0025`):** Use `f32(n)` to cast integers to `f32`, `//` for integer division, and `/` for `f32` division.
- **Pair shared-memory tiles in loops with a trailing `sync_threads()`:** Without the second `sync_threads()` in `gemm` above, iteration `p + T` can overwrite `a[ty, tx]` while another thread still reads `a[ty, k]` from iteration `p` — caught by `Z1402`.
- **Portable workgroup reductions (`block_sum`, `block_max`):**
  - Must be assigned directly to a local variable (`s = block_sum(v)`, `m = block_max(v)`).
  - Must execute in workgroup-uniform control flow (`Z1401`).
  - Make `block_threads` a multiple of `64` (`Z1104`) so the same kernel compiles cleanly for both 32-lane NVIDIA/Apple/Vulkan warps and 64-lane AMD MI300X wavefronts.
- **Vectorized `load4` / `store4`:** Proves flat element offset `% 4 == 0` (`Z1201`) and `offset + 3 < total_elements` (`Z1202`), plus 16-byte (`f32`) or 8-byte (`bf16`/`fp16`) base pointer alignment at host launch (`rc = 2`).
- **Numerical safety (`Z1301`/`Z1302`):** Declare `requires(bounded(X, ...))` and `requires(eps > 0.0 and isfinite(eps))` so Z3 can prove `sqrt(x >= 0)`, `log(x > 0)`, `exp(x <= 88.0)`, and non-zero denominators without `NaN`/`Inf`.

### 3.3 `bf16` and `fp16` Storage with `f32` Accumulation
Switching a kernel from FP32 storage to BF16 or FP16 requires changing only the tensor type annotations (`In[bf16, ...]` / `Out[bf16, ...]`). Loads automatically unpack to `f32`, all math executes in `f32`, and stores round back to `bf16`/`fp16` across CUDA, HIP, Metal, Vulkan, and C11. See [kernels/add_rms_bf16.zero](../kernels/add_rms_bf16.zero) and [kernels/gemm_bf16.zero](../kernels/gemm_bf16.zero).

---

## 4. Diagnostic Reference (`Z0000`–`Z2002`)

### 4.1 Frontend Syntax & Type Errors (`Z0000`–`Z0049`)

| Code | Cause | How to Fix |
|---|---|---|
| `Z0000` | Syntax error in `.zero` file | Fix syntax / indentation at reported line and column |
| `Z0001` | Parse error (`zeroc`) or module contains no `@kernel` (`zero`) | Fix syntax error or add a `@kernel` definition |
| `Z0002` | Invalid or duplicate top-level statement | Top level allows `NAME: const = ...`, `struct`, `@kernel`, and `fn` |
| `Z0003` | Unknown or unsupported compile-time constant expression | Use integer literals, earlier `const`s, and `+ - * // %` |
| `Z0004` | Division or modulo by zero in compile-time constant | Ensure constant divisor is non-zero |
| `Z0007` | Invalid `@kernel(grid=..., block=...)` specification | Pass 1- or 2-tuples; `block` must be positive compile-time constants |
| `Z0008` | Invalid `requires(...)` placement or non-`bool` argument | Place `requires(...)` only as leading statements in `@kernel` |
| `Z0009` | Unsupported construct inside `@kernel` | Keep `while`, strings, structs, and heap allocations in Tier-1 `fn`s |
| `Z0010`–`Z0013` | Missing/invalid parameter type annotation or tensor shape | Annotate every parameter with a valid scalar, tensor, or struct type |
| `Z0020`–`Z0028` | Literal overflow, undefined variable, type mismatch, reading `Out`, or rank mismatch | Match types/ranks explicitly; read only `In[...]` or `shared(...)` |
| `Z0030`–`Z0032` | Unknown function call, bad intrinsic arguments, or nested `block_sum`/`block_max` | Call valid intrinsics and assign `block_sum`/`block_max` directly to a local variable |
| `Z0040` | Writing to read-only `In[...]` tensor | Write only to `Out[...]` tensors or `shared(...)` arrays |
| `Z0041` | Reassigning local variable with a different type | Keep each local variable's static type fixed |
| `Z0042` | Reassigning an immutable kernel parameter or loop index | Bind a new local variable instead of mutating parameters |

### 4.2 Formal Verification Failures (`Z1001`–`Z1501`)

| Code | Pass | What Failed | Typical Fix |
|---|---|---|---|
| `Z1001` | Global Bounds | Global tensor index `< 0` or `>= shape[axis]` | Tighten guard (`<` instead of `<=`) or add `requires(...)` bound |
| `Z1002` | Integer Safety | Possible negative dividend / non-positive divisor in `//` `%` `ceildiv`, or signed `int64_t` overflow | Add `requires(x >= 0)` / `requires(d <= ...)` upper bounds |
| `Z1101` | Shared Bounds | Shared/LDS array index out of `[0, dim)` | Clamp or guard shared index with thread/loop bounds |
| `Z1102` | Shared Budget | `user_shared_bytes + reduction_scratch_bytes > target.static_shared_limit` | Reduce tile dimensions to fit 32 KiB (Metal/Vulkan), 48 KiB (CUDA/CPU), or 64 KiB (MI300X) |
| `Z1103` | Block Size | `block_threads > target.max_threads_per_block` (`1024`) | Shrink `block=(...)` dimensions |
| `Z1104` | Subgroup Multiple | `block_sum`/`block_max` used with `block_threads % subgroup_width != 0` | Make `block_threads` a multiple of `64` (portable across warp-32 and wave-64) |
| `Z1105` | Launch Grid | A `grid` axis may be `<= 0` under `requires(...)` | Add `requires(N > 0)` for every grid dimension |
| `Z1201` | 16B Alignment | `load4`/`store4` flat element offset not proved divisible by `4` | Ensure leading stride and offset are multiples of `4` |
| `Z1202` | Vector Tail Bounds | `load4`/`store4` lanes `[off .. off + 3]` may exceed tensor size | Add divisibility precondition or guard `off + 3 < size` |
| `Z1301` | Division Domain | Float denominator interval includes `0.0` or overflows `f32` | Add `requires(eps > 0.0 and isfinite(eps))` and `bounded(...)` contracts |
| `Z1302` | Math / Finite Domain | `sqrt(x < 0)`, `log(x <= 0)`, `exp(x > 88.0)`, or overflow to `Inf`/`NaN` | Subtract `block_max` + `min(x - m, 0.0)` before `exp`, add `eps > 0` before `sqrt`/`log`, tighten `bounded(...)` |
| `Z1401` | Barrier Uniformity | `sync_threads`/`block_sum`/`block_max` reachable by one thread while skipped by another | Hoist barriers out of thread-dependent `if` or non-uniform loops |
| `Z1402` | Shared Race | Distinct threads `thread_a != thread_b` may conflict on the same `shared` element without an intervening barrier | Insert `sync_threads()` between shared writes and cross-thread reads (including loop back-edges) |
| `Z1501` | Contract SAT | `requires(...)` predicates are mutually contradictory | Fix impossible preconditions so the launch contract is satisfiable |

### 4.3 Solver & Environment Errors (`Z2001`–`Z2002`)

| Code | Cause | How to Fix |
|---|---|---|
| `Z2001` | `libz3` (`zeroc`) or `z3-solver` (`zero`) not found (exit code `2`) | Pass `--z3 <path>` / set `ZERO_Z3_LIB` for `zeroc`, or run `pip install -e ".[verify]"` for `zero` |
| `Z2002` | Z3 returned `unknown` or hit `--timeout-ms` (exit code `3`) | Simplify nonlinear index arithmetic or increase `--timeout-ms` |
