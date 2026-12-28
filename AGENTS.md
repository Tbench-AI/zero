# AGENTS.md — AI Coding Agent Guide for Tbench Zero (`Tbench-AI/zero`)

Tbench Zero is a **formally verified multi-vendor GPU kernel language & self-hosted native compiler** (Apache 2.0-NC, `LicenseRef-Apache-2.0-NC`).
Unlike CUDA/Triton/HIP, every `@kernel` in Zero is **mathematically proved safe on CPU via Z3 SMT** before any GPU code is emitted or executed. One verified `.zero` file lowers directly to:
- **NVIDIA CUDA** (`.sm90.cu` Hopper H100, `.sm100.cu` Blackwell B200 — including `nvcuda::wmma` Tensor Cores & 128-bit `float4` loads)
- **AMD ROCm HIP** (`.gfx942.hip` Instinct MI300X — including 64-lane `__shfl_down` & CDNA3 `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k` Matrix Cores)
- **Apple Silicon Metal** (`.metal` MSL 3.1 — including `simd_sum`/`simd_max` & `metal::simdgroup_float8x8` Matrix Cores)
- **Vulkan Compute** (`.comp` GLSL 4.50 -> SPIR-V with `GL_KHR_shader_subgroup_arithmetic`)
- **Portable CPU C11** (`.c` / `.h` — drop-in for PyTorch `torch.library.custom_op` and Rust FFI)

---

## 1. The Fast Edit -> Z3 Prove -> Test Agent Loop (Runs 100% on CPU!)

You do **NOT** need a GPU to synthesize, verify, and numerically test Zero kernels:

```bash
# 1. Sub-100ms native C11 Z3 check with machine-readable JSON diagnostics (preferred when ./native/zeroc is built):
./native/zeroc check kernels/my_kernel.zero --target all --json

# 2. Python CLI check across all 6 hardware targets (32-lane NVIDIA/Apple/Vulkan + 64-lane AMD ROCm):
zero check kernels/my_kernel.zero --target all --json

# 3. Differential test against binary32 reference (tests BOTH warp=32 and wavefront=64):
zero test kernels/my_kernel.zero --backend auto --cpu-subgroup 32
zero test kernels/my_kernel.zero --backend auto --cpu-subgroup 64

# 4. Build all 6 hardware targets + SMT-LIB2 proof certificates:
zero build kernels/my_kernel.zero --target all --out dist_build

# 5. Drop straight into PyTorch (eager + torch.compile(fullgraph=True)):
python -c "from tbench_zero import load_torch_op; op = load_torch_op('kernels/gemm_wmma.zero'); print(op)"
```

---

## 2. Exact Kernel Grammar Cheat Sheet

Every verified GPU kernel in `.zero` follows this strict, static, analyzable subset:

```python
T: const = 256
BLOCK_ELEMS: const = 4 * T

@kernel(grid=(N,), block=(T,))
def my_norm(
    N: dim,
    D: dim,
    eps: f32,
    x: In[bf16, N, D],       # Allowed tensor dtypes: f32, bf16, fp16; access: In or Out
    y: Out[bf16, N, D],
):
    # Preconditions MUST come first, before any executable statement:
    requires(N > 0 and D > 0 and D <= 16384)
    requires(D % BLOCK_ELEMS == 0)
    requires(isfinite(eps) and eps > 0.0 and eps <= 1.0)
    requires(bounded(x, 1024.0))

    r = bid(0)
    t = tid(0)
    ss = 0.0
    for b in range(0, D, BLOCK_ELEMS):      # step MUST be a positive compile-time constant
        v = load4(x, r, b + 4 * t)          # 64-bit / 128-bit coalesced vector load -> vec4_f32
        ss = ss + dot4(v, v)
    total = block_sum(ss)                   # Hardware warp/wavefront reduction (MUST be uniform!)
    inv = 1.0 / sqrt(total / f32(D) + eps)
    for b in range(0, D, BLOCK_ELEMS):
        v = load4(x, r, b + 4 * t)
        store4(y, r, b + 4 * t, v * inv)
```

### Supported Intrinsics
- **Coordinates:** `bid(0)`, `bid(1)`, `tid(0)`, `tid(1)`, `ceildiv(num, const_den)`
- **Math (`f32`):** `f32(int_expr)`, `sqrt(x)`, `exp(x)`, `log(x)`, `sin(x)`, `cos(x)`, `abs(x)`, `max(a, b)`, `min(a, b)`
- **Vectorized `vec4_f32`:** `load4(in_tensor, idx...)`, `store4(out_tensor, idx..., v4)`, `dot4(a, b)`, `v4_max(v4)`, `v4_sum(v4)`, `exp(v4)`, `min(v4, s)`, `max(v4, s)`, `-v4`, elementwise `+ - * /` with `vec4_f32` or `f32`
- **Workgroup Sync & Reductions (MUST be workgroup-uniform):** `sync_threads()`, `s = block_sum(x)`, `m = block_max(x)` (must be assigned directly to a local variable)
- **Shared Memory (top of kernel):** `tile = shared(f32, 16, 16)`
- **Hardware Tensor / Matrix Cores (`16x16x16`, `block` multiple of 64 for NVIDIA+AMD portability):**
  `mma_tile16(C, A, B, row0, col0, K)` where `A: In[bf16|fp16, M, K]`, `B: In[bf16|fp16, K, N]`, `C: Out[f32, M, N]`

---

## 3. Diagnostic Counterexample -> Exact Fix Table

When `zero check` or `zeroc check` fails, Z3 prints a minimal counterexample. Fix the root cause — **never weaken tests or suppress diagnostics**:

| Code | Cause | Exact Fix |
| :--- | :--- | :--- |
| `Z1001` | Global or shared memory index may be `< 0` or `>= dim` | Guard with `if i < N:` or add `requires(D % BLOCK_ELEMS == 0)` matching your stride |
| `Z1002` | Integer div/mod by zero or signed `i64` overflow | Add `requires(D > 0 and D <= 16384)` (bound symbolic dimensions) |
| `Z1202` | `load4`/`store4` index is not provably a multiple of 4 or overflows trailing dim | Ensure trailing index has factor `4` and `requires(D % (4 * T) == 0)` |
| `Z1301` | Floating-point division denominator may be `0.0` | Add `requires(eps > 0.0)` or shift softmax by `block_max` so `exp(x - m) > 0` |
| `Z1302` | `exp(x) > 88.0`, `sqrt(x < 0)`, `log(x <= 0)`, or unbounded loop accumulation | Add `bounded(T, L)` + `min(x - m, 0.0)` before `exp(...)`; use direct `m = max(m, score)` for running extrema and `l = l * alpha + beta` with `0 <= alpha <= 1` for online softmax |
| `Z1401` | `sync_threads()`, `block_sum`, `block_max`, or `mma_tile16` inside a thread-dependent `if` or loop | Hoist the collective outside `if tid(...)` / non-uniform loops; use conditional select (`a if cond else 0.0`) inside uniform loops instead |
| `Z1402` | Data race on `shared(...)` memory between two threads without a barrier | Insert `sync_threads()` between shared writes and cross-thread reads |
| `Z1501` | Block size exceeds target limit, shared memory exceeds limit (32 KiB Metal/Vulkan, 48 KiB CUDA, 64 KiB HIP), or `mma_tile16` block not a multiple of 64 | Use `block=(64,)` or `block=(256,)` (divisible by both 32 and 64) and stay within 32 KiB shared memory for full 5-vendor portability |
| `Z1502` | `mma_tile16` tile coordinates or matrix dims violate 16x16x16 alignment/bounds | Add `requires(M % 16 == 0 and N % 16 == 0 and K % 16 == 0)` and tile coords `bid(1) * 16`, `bid(0) * 16` |

---

## 4. Mandatory Verification Gates Before Committing Changes

1. `python -W error::SyntaxWarning -m compileall -q src tests`
2. `pytest -v` (must pass 100% including `tests/test_torch_ops.py` when PyTorch is installed)
3. Verify ALL kernels in `kernels/*.zero` pass `zero check <k> --target all`
4. Keep Stage-0 (Python `src/tbench_zero/`), Stage-2 (Native C11 `native/`), and Stage-3 (`compiler/zero_stage3.zero`) in sync — `native/zeroc` must compile with `-std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined` and Stage-3 fixed-point bootstrap (`Gen2 == Gen3`) must have `0` bytes diff.
5. **Never claim unmeasured GPU speedups.** Only report throughput/latency measured by `benchmarks/cuda_bench.cu`, `benchmarks/hip_bench.hip`, or `benchmarks/modal_gpu_bench.py` on real hardware.
