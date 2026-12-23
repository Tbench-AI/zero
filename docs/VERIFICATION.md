# Formal Verification Model

Tbench Zero's verifier (`src/tbench_zero/verify/verifier.py`) checks every `.zero` kernel symbolically across **all valid launch shapes and thread coordinates** before any code is emitted. Unlike unit testing (which checks specific shapes like `M=64, N=64, K=64`), a passing proof holds for every input satisfying `requires(...)` within the ABI domain.

---

## 1. Symbolic Environment

For each `(kernel, target)` pair, the verifier constructs a Z3 logical context containing:
- **Symbolic dimensions:** For each `dim` parameter `d`, `0 <= d <= 2^31 - 1`.
- **Symbolic scalars:** For each `i32` parameter `x`, `-2^31 <= x <= 2^31 - 1`; for `i64`, `-2^63 <= x <= 2^63 - 1`; for `f32`, real-valued symbolic variable paired with outward-rounded IEEE-754 binary32 interval bounds.
- **Launch coordinates:**
  - `0 <= bid(k) < grid[k]` for each grid axis `k`.
  - `0 <= tid(k) < block[k]` for each block axis `k`.
- **User preconditions:** All leading `requires(...)` clauses translated into Z3 constraints and/or float interval assumptions (`isfinite`, `bounded`).

---

## 2. The Six Verification Passes

### Pass 0: Contract Satisfiability (`Z1501`) & Positive Grids (`Z1105`)
- **Non-vacuous preconditions (`Z1501`):** Before trusting any downstream proof, Z3 checks `SAT` on `requires(...)` together with ABI bounds. If preconditions contradict each other (e.g., `requires(N > 10 and N < 5)`), verification fails immediately so later `UNSAT` checks cannot pass vacuously.
- **Positive grid axes (`Z1105`):** For each axis expression `g` in `grid=(...)`, Z3 proves `g <= 0` is `UNSAT`.
- **Workgroup geometry (`Z1103`, `Z1104`):** Checks `block_threads <= target.max_threads_per_block` and (if `block_sum` is used) `block_threads % target.subgroup_width == 0`.

### Pass 1: Global Memory Bounds (`Z1001`) & Integer Arithmetic Safety (`Z1002`)
- **Global tensor bounds (`Z1001`):** For every scalar global load/store `T[e_0, ..., e_{r-1}]` under active path condition `P`, Z3 proves:
  - `P ∧ (e_k < 0)` is `UNSAT`, and
  - `P ∧ (e_k >= shape_k)` is `UNSAT` for every axis `k`.
- **Portable integer `//`, `%`, and `ceildiv` (`Z1002`):** Every `a // b` and `a % b` generates proof obligations `P ∧ (a < 0)` `UNSAT` and `P ∧ (b <= 0)` `UNSAT` (incrementally, including inside `requires(...)` itself so circular assumptions cannot hide negative dividends). Under `a >= 0, b > 0`, Z3 Euclidean division, Python `//`/`%`, C11, CUDA, and HIP produce identical results.
- **Signed `int64_t` overflow freedom (`Z1002`):** Every integer `+`, `-`, `*`, unary `-`, `ceildiv` numerator `a + b - 1`, and loop-terminal step `idx + step` is checked to stay within `[-2^63, 2^63 - 1]`.

### Pass 2: Shared Memory / LDS Bounds & Hardware Budget (`Z1101`, `Z1102`)
- **Shared index bounds (`Z1101`):** Every shared read/write `buf[e_0, ...]` is proved in-bounds (`0 <= e_k < dim_k`) across all threads and loop iterations.
- **Target static byte budget (`Z1102`):** Computes:
  - `user_shared_bytes = sum(4 * product(dims))` across all `shared(...)` declarations.
  - `reduction_scratch_bytes = 4 * (block_threads // target.subgroup_width)` when `block_sum(...)` is used (`32 B` on CUDA vs `16 B` on AMD CDNA3 for `block=256`).
  - Verifies `user_shared_bytes + reduction_scratch_bytes <= target.static_shared_limit` (`49,152 B` on H100/B200/CPU, `65,536 B` on MI300X).

### Pass 3: 16-Byte Vector Alignment & Tail Bounds (`Z1201`, `Z1202`)
- For every `load4(T, i0, ...)` and `store4(T, i0, ..., v)`:
  - Proves flat element offset `off` satisfies `off % 4 == 0` (`Z1201`) so `float4` loads/stores never trigger misaligned access faults when paired with the launcher's 16-byte base-pointer alignment guard.
  - Proves `off >= 0` and `off + 3 < total_elements(T)` (`Z1202`) so 4-lane accesses never read or write past the end of the tensor.

### Pass 4: Numerical Domains & Outward-Rounded Binary32 Intervals (`Z1301`, `Z1302`)
- Every `f32` and `vec4_f32` expression (including inside `if` conditions, ternary `select`, and shared stores) is tracked with sound **outward-rounded IEEE-754 binary32 intervals** `[lo, hi]` using bit-exact `_f32_down` and `_f32_up` rounding helpers.
- Loops use a **2-pass fixed-point widening** over float locals so accumulation bounds (such as `ss = ss + dot4(u, u)` over `for b in range(0, D, BLOCK_SIZE)`) soundly account for up to the maximum symbolic iteration count.
- **Zero-division freedom (`Z1301`):** Proves `0.0` is strictly excluded from the denominator interval (or proved unreachable via Z3).
- **Square-root domain (`Z1302`):** Proves `arg.lo >= 0.0` for `sqrt(arg)`. For integer-to-float casts `f32(e)`, Z3 checks whether `e < 0` is satisfiable before assigning a nonnegative interval.
- **No unsound `Real` branch pruning:** Inside kernel bodies, float comparisons do not prune Z3 path conditions (preventing rounding discrepancies between mathematical reals and binary32 from hiding bugs).
- When a proof depends on tensor magnitude contracts such as `bounded(x, 1024.0)` or 16-byte host pointer alignment, the report status is explicitly marked `VERIFIED_CONDITIONAL` with every assumption recorded in `*.verify.json`.

### Pass 5: Barrier Uniformity (`Z1401`) & Shared-Memory Race Freedom (`Z1402`)
- **Two-thread symbolic uniformity (`Z1401`):** For every `sync_threads()` and `block_sum(...)`, the verifier clones thread-dependent variables for two distinct symbolic threads `thread_a` and `thread_b` inside the same workgroup (`blockIdx` equal, `threadIdx` arbitrary) and asks Z3 whether `thread_a` can satisfy the enclosing branch/loop condition while `thread_b` does not. If `SAT`, Z3 emits exact coordinates `(thread_a, thread_b)` demonstrating a GPU deadlock.
- **Phase-based shared-memory race analysis (`Z1402`):** Partitions statements into barrier phases split by `sync_threads()` and `block_sum(...)` (including loop back-edges, where a write in the final phase of iteration `k` can race with a read/write in the first phase of iteration `k + 1` if no trailing barrier exists). Within each phase, two symbolic distinct threads `thread_a != thread_b` are checked for conflicting shared-memory accesses (write-write or read-write) to the same element under their respective path conditions. If `SAT` (or inconclusive), verification fails closed with `Z1402`.

---

## 3. Replaying Proofs Independently in Z3

Every `zero build` writes all SMT-LIB2 obligations under `<out>/proofs/`, or you can dump them directly from `zero check`:

```bash
zero check kernels/gemm.zero --target cuda:sm90 --dump-smt smt_out
```

Inspect or replay any query with a standalone `z3` binary:

```bash
z3 smt_out/gemm.cuda_sm90.gbounds_A_ax1_20.smt2
# Expected output: unsat (for safety obligations) or sat (for requires_satisfiable)
```

Every safety obligation encodes the **negation** of the safety property (searching for a bug witness), so `unsat` is a machine-checked proof that no counterexample exists within the modeled domain.
