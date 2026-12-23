"""Call a Zero-compiled CPU C11 shared library directly from Python via ctypes.

Usage:
    zero build kernels/add_rms.zero --target cpu:c11 --out build/add_rms --compile
    python examples/interop/python_ctypes_example.py build/add_rms
"""

from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path


def _aligned16_f32_array(values: list[float]) -> tuple[ctypes.Array, ctypes.POINTER(ctypes.c_float)]:
    """Allocate a 16-byte aligned float32 buffer backed by a ctypes byte array."""
    nbytes = len(values) * ctypes.sizeof(ctypes.c_float)
    raw = (ctypes.c_ubyte * (nbytes + 16))()
    base = ctypes.addressof(raw)
    pad = (16 - (base % 16)) % 16
    ptr = ctypes.cast(base + pad, ctypes.POINTER(ctypes.c_float))
    for idx, val in enumerate(values):
        ptr[idx] = val
    return raw, ptr


def main() -> int:
    build_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/add_rms")
    candidates = [
        build_dir / "add_rms.dll",
        build_dir / "libadd_rms.so",
        build_dir / "libadd_rms.dylib",
        build_dir / "add_rms.so",
    ]
    lib_path = next((p for p in candidates if p.exists()), None)
    if lib_path is None:
        raise FileNotFoundError(
            f"Compiled shared library not found in {build_dir}. "
            "Run: zero build kernels/add_rms.zero --target cpu:c11 --out build/add_rms --compile"
        )

    lib = ctypes.CDLL(str(lib_path))
    fn = lib.zero_add_rms_cpu
    fn.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    fn.restype = ctypes.c_int

    n_rows, dim, eps = 2, 1024, 1e-5
    _rx, px = _aligned16_f32_array([1.5] * (n_rows * dim))
    _rs, ps = _aligned16_f32_array([0.5] * (n_rows * dim))
    _rw, pw = _aligned16_f32_array([1.0] * dim)
    _ry, py = _aligned16_f32_array([0.0] * (n_rows * dim))

    rc = fn(n_rows, dim, eps, px, ps, pw, py)
    if rc != 0:
        raise RuntimeError(f"zero_add_rms_cpu returned error code {rc}")

    expected = 2.0 / math.sqrt(4.0 + eps)
    max_err = max(abs(py[i] - expected) for i in range(n_rows * dim))
    print(f"Python ctypes -> zero_add_rms_cpu OK (y[0]={py[0]:.6f}, max_err={max_err:.3e})")
    assert max_err < 1e-5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
