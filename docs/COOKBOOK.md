# Tbench Zero Cookbook (v0.3)

Copy-pasteable, CI-verified recipes covering native Tier-1 executables, Tier-2 verified GPU kernels, multi-language FFI, and the Stage-2 Zero-in-Zero compiler bootstrap.

---

## Recipe 1: Standalone Native CLI Tool (File & Arg Processing)

A pure Tier-1 Zero program that reads a file path from command-line arguments, counts lines and bytes with `str_len` / `str_byte`, builds a formatted report with `StrBuf`, and writes the output to disk:

```python
struct FileStats:
    bytes: i64
    lines: i64

fn scan_text(src: str) -> FileStats:
    let n: i64 = str_len(src)
    var lines: i64 = 1
    var i: i64 = 0
    while i < n:
        if str_byte(src, i) == 10:
            lines = lines + 1
        i = i + 1
    return FileStats(n, lines)

fn main() -> i32:
    if args_count() < 3:
        print("usage: wc_zero <input_path> <output_path>")
        return 1
    let src: str = file_read(args_get(1))
    let st = scan_text(src)

    let out = buf_new()
    buf_push_str(out, "bytes=")
    buf_push_i64(out, st.bytes)
    buf_push_str(out, " lines=")
    buf_push_i64(out, st.lines)
    buf_push_str(out, "\n")

    let rc: i32 = file_write(args_get(2), buf_str(out))
    print(buf_str(out))
    buf_free(out)
    return rc
```

Compile and run natively with zero Python:
```bash
./native/zeroc compile wc_zero.zero -o wc_zero
./wc_zero README.md /tmp/stats.txt
```

---

## Recipe 2: Single-File Host + Z3-Verified GPU Kernel (`launch`)

Combine Tier-1 host tensor management with a Tier-2 Z3-verified fused SwiGLU kernel in one file (see [examples/native_ai_app.zero](../examples/native_ai_app.zero)):

```python
T: const = 64

@kernel(grid=(ceildiv(N, T),), block=(T,))
def swiglu_fused(
    N: dim,
    gate: In[f32, N],
    up: In[f32, N],
    out: Out[f32, N],
):
    requires(N > 0)
    requires(bounded(gate, 16.0) and bounded(up, 16.0))
    i = bid(0) * T + tid(0)
    if i < N:
        g = gate[i]
        out[i] = (g / (1.0 + exp(-g))) * up[i]

fn main() -> i32:
    let n: i64 = 128
    let gate = tensor_f32(n)
    let up = tensor_f32(n)
    let out = tensor_f32(n)
    tensor_fill(gate, 1.0)
    tensor_fill(up, 2.0)

    let rc: i32 = launch swiglu_fused(n, gate, up, out)
    assert(rc == 0)
    print("y0=", tensor_get(out, 0))

    tensor_free(gate)
    tensor_free(up)
    tensor_free(out)
    return 0
```

Run natively via `zeroc` (verifies `swiglu_fused` with `libz3`, compiles to native binary, executes):
```bash
./native/zeroc run examples/native_ai_app.zero
```

Emit the same verified kernel for NVIDIA H100/B200, AMD MI300X, Apple Metal, and Vulkan SPIR-V:
```bash
./native/zeroc build examples/native_ai_app.zero --target all --out native_dist
```

---

## Recipe 3: Numerically Stable Row Softmax (Portable Warp-32 + Wave-64)

Notice the three patterns that make this verify across all 6 hardware targets (`cuda:sm90`, `cuda:sm100`, `hip:gfx942`, `metal:apple`, `vulkan:spirv`, `cpu:c11`):
1. `BLOCK = 64` (divisible by both 32-lane warps and 64-lane AMD wavefronts -> passes `Z1104`).
2. `min(x - row_max, 0.0)` before `exp(...)` proves the exponent is `<= 0.0 <= 88.0` -> passes `Z1302`.
3. `requires(bounded(X, 16.0))` guarantees `exp(x - row_max)` stays strictly positive and bounded -> proves `denom > 0.0` (`Z1301`).

```python
BLOCK: const = 64

@kernel(grid=(N,), block=(BLOCK,))
def softmax(N: dim, D: dim, X: In[f32, N, D], Y: Out[f32, N, D]):
    requires(N > 0 and D > 0 and D <= 4096)
    requires(bounded(X, 16.0))
    row = bid(0)
    t = tid(0)

    local_max = -16.0
    for c in range(t, D, BLOCK):
        v = X[row, c]
        local_max = max(local_max, v)
    row_max = block_max(local_max)

    local_sum = 0.0
    for c in range(t, D, BLOCK):
        e = exp(min(X[row, c] - row_max, 0.0))
        local_sum = local_sum + e
    denom = block_sum(local_sum)

    for c in range(t, D, BLOCK):
        Y[row, c] = exp(min(X[row, c] - row_max, 0.0)) / denom
```

Verify, test differentially on AMD wave-64 emulation, and pack a SHA-256 + `.smt2` proof bundle:
```bash
zero check kernels/softmax.zero --target all
zero test kernels/softmax.zero --cpu-subgroup 64
zero build kernels/softmax.zero --target all --out build/softmax
zero pkg pack kernels/softmax.zero build/softmax
zero pkg verify build/softmax
```

---

## Recipe 4: Generate Autodiff Backward Kernel + PyTorch / Rust / Go Bindings

Synthesize a Z3-verifiable backward kernel automatically from a forward `.zero` kernel and generate drop-in bindings for PyTorch, Rust, and Go:

```bash
# 1. Synthesize & Z3-verify backward kernel
zero grad kernels/swiglu.zero --out build/swiglu_bwd.zero --check --target all

# 2. Emit PyTorch CUDA/ROCm C++ extension, Rust extern "C" FFI, and Go cgo bindings
zero bind kernels/swiglu.zero --lang all --out build/bindings
```

See [docs/INTEROP.md](INTEROP.md) for wiring the generated bindings into `torch.utils.cpp_extension`, Cargo `build.rs`, and `cgo`.

---

## Recipe 5: Stage-2 Zero-in-Zero Compiler Bootstrap

`examples/selfhost_compiler.zero` is a Zero compiler written **in Zero itself** using `StrBuf`, `IVec`, `file_read`, `file_write`, and `args_get`. Build it with `native/zeroc`, then use the resulting Zero-written compiler binary to compile `examples/bootstrap_target.zero` into strict `-Werror` C11:

```bash
# Step 1: Compile the Zero-in-Zero compiler natively with zeroc (zero Python)
./native/zeroc compile examples/selfhost_compiler.zero -o native/selfhost_zc

# Step 2: Run built-in self-test
./native/selfhost_zc

# Step 3: Use the Zero-written compiler to compile a target .zero program -> C11
./native/selfhost_zc examples/bootstrap_target.zero /tmp/bootstrapped.c

# Step 4: Compile strict C11 and execute (prints 55 and 55)
cc -std=c11 -O2 -Wall -Wextra -Werror /tmp/bootstrapped.c -o /tmp/bootstrapped
/tmp/bootstrapped
```
