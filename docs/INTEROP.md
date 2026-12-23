# Integrating Zero Kernels with Python, PyTorch, C/C++, Rust, and Go

Zero does **not** require a new runtime or package ecosystem. Every `zero build` emits standard, standalone `.cu`, `.hip`, `.c`, and `.h` files exporting plain `extern "C"` symbols with **zero Python or Z3 runtime dependencies**.

Start by building a verified kernel:

```bash
zero build kernels/add_rms.zero --target all --out build/add_rms
```

This generates:
- `build/add_rms/add_rms.h` + `build/add_rms/add_rms.c` (`zero_add_rms_cpu`)
- `build/add_rms/add_rms.sm90.cu` / `add_rms.sm100.cu` (`zero_validate_add_rms`, `zero_launch_add_rms`)
- `build/add_rms/add_rms.gfx942.hip` (`zero_validate_add_rms`, `zero_launch_add_rms`)
- `build/add_rms/add_rms.abi.json` (parameter names, types, shapes, entrypoints)

All examples below are saved under [examples/interop/](../examples/interop/).

---

## 1. C / C++ (CPU C11 or CUDA / ROCm)

### Compile & Run CPU C11 (`examples/interop/c_example.c`)
```bash
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -Ibuild/add_rms \
  examples/interop/c_example.c build/add_rms/add_rms.c \
  -lm -o add_rms_demo
./add_rms_demo
```

### Compile with NVIDIA `nvcc` (H100 / B200)
```bash
nvcc -std=c++17 -O3 -arch=sm_90 -c build/add_rms/add_rms.sm90.cu -o add_rms_sm90.o
# Link add_rms_sm90.o into any C/C++ app and call:
#   int rc = zero_launch_add_rms(N, D, eps, d_x, d_skip, d_w, d_y, stream);
```

### Compile with AMD `hipcc` (MI300X)
```bash
hipcc -std=c++17 -O3 --offload-arch=gfx942 -c build/add_rms/add_rms.gfx942.hip -o add_rms_gfx942.o
# Identical C API on AMD ROCm:
#   int rc = zero_launch_add_rms(N, D, eps, d_x, d_skip, d_w, d_y, hip_stream);
```

---

## 2. Python (`ctypes` Shared Library — Runs Offline on Any Laptop)

Compile the generated C11 file into a shared library (`--compile` or manually with `cc -shared`), then call it directly from Python (`examples/interop/python_ctypes_example.py`):

```bash
zero build kernels/add_rms.zero --target cpu:c11 --out build/add_rms --compile
python examples/interop/python_ctypes_example.py build/add_rms
```

Because Zero enforces 16-byte pointer alignment (`rc = 2`), allocate aligned buffers (NumPy `float32` allocations on 64-bit platforms or aligned `ctypes` buffers) and always assert `rc == 0`.

---

## 3. PyTorch Custom Op (NVIDIA CUDA & AMD ROCm)

Zero's emitted `.cu` and `.hip` files plug straight into PyTorch via `torch.utils.cpp_extension` (see `examples/interop/pytorch_extension.cpp`):

```python
from torch.utils.cpp_extension import load

zero_ops = load(
    name="zero_add_rms_ext",
    sources=["examples/interop/pytorch_extension.cpp", "build/add_rms/add_rms.sm90.cu"],
    extra_cuda_cflags=["-O3", "-arch=sm_90"],
)

# Inside any PyTorch model (vLLM, FSDP2, custom Transformer block):
y = zero_ops.add_rms(x, skip, weight, 1e-5)
```

On AMD ROCm PyTorch builds, swap the source file to `build/add_rms/add_rms.gfx942.hip` — the C++ wrapper calls the **exact same `zero_launch_add_rms(...)` signature** on `at::cuda::getCurrentCUDAStream()`.

---

## 4. Rust (`extern "C"` FFI)

Compile `add_rms.c` (or `add_rms.sm90.cu` / `add_rms.gfx942.hip`) into a static library (`libzero_add_rms.a`) in `build.rs`, then bind directly with zero overhead (see `examples/interop/rust_ffi.rs`):

```rust
extern "C" {
    fn zero_add_rms_cpu(
        n: u64,
        d: u64,
        eps: f32,
        x: *const f32,
        skip: *const f32,
        w: *const f32,
        y: *mut f32,
    ) -> i32;
}
```

Ensure slices backing `load4`/`store4` kernels are 16-byte aligned (e.g., `#[repr(align(16))]`) and non-overlapping, or check the returned `rc` (`0` = OK, `2` = alignment error, `6` = aliasing error).

---

## 5. Go (`cgo`)

Link the compiled static or shared library via `cgo` directives (see `examples/interop/go_cgo.go`):

```go
/*
#cgo CFLAGS: -I../../build/add_rms
#cgo LDFLAGS: -L../../build/add_rms -lzero_add_rms -lm
#include "add_rms.h"
*/
import "C"
```

Pass `(*C.float)(unsafe.Pointer(&buf[0]))` (16-byte aligned via `C.aligned_alloc(16, ...)`) and check `rc := C.zero_add_rms_cpu(...) == 0`.
