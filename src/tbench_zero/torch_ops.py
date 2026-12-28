# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Drop-in zero-copy PyTorch (`torch.library.custom_op` + `torch.compile`) integration for Tbench Zero.

Every `.zero` kernel is formally proved via Z3 BEFORE any shared library or CUDA/ROCm
extension is compiled or registered into PyTorch. Registered operators provide exact
`register_fake` meta-tensor shape/dtype inference so `torch.compile(..., fullgraph=True)`
traces through verified Zero kernels with zero graph breaks.
"""

from __future__ import annotations

import ctypes
import hashlib
import tempfile
from pathlib import Path
from typing import Any

from . import __version__
from .bindings import emit_pytorch_cpp
from .codegen import emit_gpu_source
from .diagnostics import ZeroError
from .frontend import parse_zero_file
from .interpreter import compile_and_load_c11
from .ir import KernelIR, ScalarParam, TensorParam
from .targets import resolve_targets
from .verify import verify_module


_LIB_CACHE: dict[str, Any] = {}
_OP_CACHE: dict[str, Any] = {}


def _infer_dim_map(kernel: KernelIR, in_tensors: list[TensorParam], args_tensors: dict[str, Any]) -> dict[str, int]:
    dims: dict[str, int] = {}
    for tp in in_tensors:
        t = args_tensors[tp.name]
        for ax, d in enumerate(tp.shape):
            sz = int(t.size(ax))
            if d.name is not None:
                if d.name in dims and dims[d.name] != sz:
                    raise ValueError(
                        f"Dimension `{d.name}` mismatch on `{tp.name}` axis {ax}: expected {dims[d.name]}, got {sz}."
                    )
                dims[d.name] = sz
            elif d.const_val is not None and sz != d.const_val:
                raise ValueError(
                    f"Constant dimension mismatch on `{tp.name}` axis {ax}: expected {d.const_val}, got {sz}."
                )
    return dims


def _torch_dtype_for(torch: Any, zero_dtype: str) -> Any:
    return {
        "f32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[zero_dtype]


def _ctype_scalar(dtype: str) -> Any:
    return {
        "dim": ctypes.c_uint64,
        "i32": ctypes.c_int32,
        "i64": ctypes.c_int64,
        "f32": ctypes.c_float,
        "bool": ctypes.c_bool,
    }[dtype]


def _build_schema(kernel: KernelIR, namespace: str) -> tuple[str, list[TensorParam], list[TensorParam], list[ScalarParam], list[ScalarParam]]:
    in_tensors = [p for p in kernel.params if isinstance(p, TensorParam) and p.access == "In"]
    out_tensors = [p for p in kernel.params if isinstance(p, TensorParam) and p.access == "Out"]
    non_dim_scalars = [p for p in kernel.params if isinstance(p, ScalarParam) and p.dtype != "dim"]
    dim_params = [p for p in kernel.params if isinstance(p, ScalarParam) and p.dtype == "dim"]

    inferred_dim_names: set[str] = set()
    for tp in in_tensors:
        for d in tp.shape:
            if d.name is not None:
                inferred_dim_names.add(d.name)
    extra_dims = [d for d in dim_params if d.name not in inferred_dim_names]

    schema_args: list[str] = [f"Tensor {t.name}" for t in in_tensors]
    for s in non_dim_scalars:
        sty = {"f32": "float", "i32": "int", "i64": "int", "bool": "bool"}[s.dtype]
        schema_args.append(f"{sty} {s.name}")
    for d in extra_dims:
        schema_args.append(f"int {d.name}")

    ret_sig = "Tensor" if len(out_tensors) == 1 else "Tensor[]"
    schema = f"({', '.join(schema_args)}) -> {ret_sig}"
    return schema, in_tensors, out_tensors, non_dim_scalars, extra_dims


def load_torch_op(
    source_path: str | Path,
    *,
    kernel_name: str | None = None,
    device: str = "auto",
    subgroup_width: int = 32,
    namespace: str = "zero",
    cache_dir: str | Path | None = None,
    timeout_ms: int = 3000,
) -> Any:
    """Formally verify a `.zero` kernel with Z3, compile it, and register a `torch.library.custom_op`.

    Returns the registered `torch.ops.<namespace>.<kernel_name>` callable, compatible with
    both eager PyTorch execution and `torch.compile(..., fullgraph=True)`.
    """
    import torch

    path = Path(source_path).resolve()
    mod = parse_zero_file(path)
    if kernel_name is not None:
        matches = [k for k in mod.kernels if k.name == kernel_name]
        if not matches:
            raise ValueError(f"Kernel `{kernel_name}` not found in `{path}`.")
        kernel = matches[0]
    else:
        kernel = mod.kernels[0]

    use_gpu = False
    if device == "cuda":
        use_gpu = True
    elif device == "auto":
        use_gpu = bool(torch.cuda.is_available())
    elif device != "cpu":
        raise ValueError(f"Unsupported device `{device}`. Choose 'auto', 'cpu', or 'cuda'.")

    is_rocm = getattr(torch.version, "hip", None) is not None
    target_id = ("hip:gfx942" if is_rocm else "cuda:sm90") if use_gpu else "cpu:c11"
    targets = resolve_targets(target_id, cpu_subgroup=subgroup_width)
    res = verify_module(mod, targets, timeout_ms=timeout_ms)
    if not res["passed"]:
        first_diag = None
        for rep in res["reports"]:
            if rep.get("_diagnostic_objects"):
                first_diag = rep["_diagnostic_objects"][0]
                break
        if first_diag is not None:
            raise ZeroError(first_diag, exit_code=1)
        raise RuntimeError(f"Zero formal verification failed for `{path}` on `{target_id}`.")

    rep = next(r for r in res["reports"] if r["kernel"] == kernel.name and r["target"] == targets[0].id)
    key_raw = f"{__version__}|{mod.source_text}|{kernel.name}|{target_id}|{subgroup_width}|{namespace}"
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
    op_key = f"{namespace}::{kernel.name}::{digest}"
    if op_key in _OP_CACHE:
        return _OP_CACHE[op_key]

    build_root = (
        Path(cache_dir).resolve()
        if cache_dir is not None
        else Path(tempfile.gettempdir()) / "tbench_zero_torch_cache" / f"{kernel.name}_{digest}"
    )
    build_root.mkdir(parents=True, exist_ok=True)

    schema, in_tensors, out_tensors, non_dim_scalars, extra_dims = _build_schema(kernel, namespace)

    c_fn = None
    gpu_ext = None
    if use_gpu:
        from torch.utils.cpp_extension import load as load_cpp_ext

        gpu_src = emit_gpu_source(kernel, targets[0], verify_report=rep)
        k_file = build_root / f"{kernel.name}{targets[0].file_suffix}"
        k_file.write_text(gpu_src, encoding="utf-8")
        cpp_file = build_root / f"{kernel.name}_torch.cpp"
        cpp_file.write_text(emit_pytorch_cpp(kernel), encoding="utf-8")
        extra_cuda = ["-O3", "--offload-arch=gfx942"] if is_rocm else ["-O3"]
        gpu_ext = load_cpp_ext(
            name=f"zero_{kernel.name}_{digest}",
            sources=[str(cpp_file), str(k_file)],
            extra_cuda_cflags=extra_cuda,
            verbose=False,
        )
    else:
        lib = _LIB_CACHE.get(digest)
        if lib is None:
            lib = compile_and_load_c11(kernel, targets[0], build_root, verify_report=rep)
            _LIB_CACHE[digest] = lib
        c_fn = getattr(lib, f"zero_{kernel.name}_cpu")
        argtypes: list[Any] = []
        for p in kernel.params:
            if isinstance(p, ScalarParam):
                argtypes.append(_ctype_scalar(p.dtype))
            elif isinstance(p, TensorParam):
                argtypes.append(ctypes.c_void_p)
        c_fn.argtypes = argtypes
        c_fn.restype = ctypes.c_int

    op_qualname = f"{namespace}::{kernel.name}"

    def _impl_core(*flat_args: Any) -> Any:
        n_in = len(in_tensors)
        n_sc = len(non_dim_scalars)
        raw_t = flat_args[:n_in]
        raw_sc = flat_args[n_in : n_in + n_sc]
        raw_ed = flat_args[n_in + n_sc :]

        if use_gpu and gpu_ext is not None:
            return getattr(gpu_ext, kernel.name)(*flat_args)

        t_map: dict[str, Any] = {}
        for tp, val in zip(in_tensors, raw_t, strict=True):
            exp_dt = _torch_dtype_for(torch, tp.dtype)
            if val.device.type != "cpu":
                raise ValueError(f"`{tp.name}` must be on CPU for cpu:c11 op (got `{val.device}`).")
            if val.dtype != exp_dt:
                raise ValueError(f"`{tp.name}` expected dtype `{exp_dt}`, got `{val.dtype}`.")
            if val.dim() != tp.rank:
                raise ValueError(f"`{tp.name}` expected rank {tp.rank}, got {val.dim()}.")
            t_map[tp.name] = val.contiguous()

        dims = _infer_dim_map(kernel, in_tensors, t_map)
        for dp, dv in zip(extra_dims, raw_ed, strict=True):
            dims[dp.name] = int(dv)

        sc_map = {sp.name: sv for sp, sv in zip(non_dim_scalars, raw_sc, strict=True)}
        outs: list[Any] = []
        out_map: dict[str, Any] = {}
        for ot in out_tensors:
            shape = tuple(dims[d.name] if d.name is not None else int(d.const_val or 0) for d in ot.shape)
            t_out = torch.empty(shape, dtype=_torch_dtype_for(torch, ot.dtype), device="cpu")
            outs.append(t_out)
            out_map[ot.name] = t_out

        call_args: list[Any] = []
        for p in kernel.params:
            if isinstance(p, ScalarParam):
                if p.dtype == "dim":
                    call_args.append(int(dims[p.name]))
                elif p.dtype == "f32":
                    call_args.append(float(sc_map[p.name]))
                elif p.dtype == "bool":
                    call_args.append(bool(sc_map[p.name]))
                else:
                    call_args.append(int(sc_map[p.name]))
            elif isinstance(p, TensorParam):
                buf = t_map[p.name] if p.access == "In" else out_map[p.name]
                call_args.append(ctypes.c_void_p(int(buf.data_ptr())))

        assert c_fn is not None
        rc = int(c_fn(*call_args))
        if rc != 0:
            raise RuntimeError(f"Zero kernel `{kernel.name}` contract violation rc={rc}.")
        return outs[0] if len(outs) == 1 else outs

    def _fake_core(*flat_args: Any) -> Any:
        n_in = len(in_tensors)
        n_sc = len(non_dim_scalars)
        raw_t = flat_args[:n_in]
        raw_ed = flat_args[n_in + n_sc :]
        t_map = {tp.name: val for tp, val in zip(in_tensors, raw_t, strict=True)}
        dims = _infer_dim_map(kernel, in_tensors, t_map)
        for dp, dv in zip(extra_dims, raw_ed, strict=True):
            dims[dp.name] = int(dv)
        ref_dev = raw_t[0].device if raw_t else "cpu"
        outs = [
            torch.empty(
                tuple(dims[d.name] if d.name is not None else int(d.const_val or 0) for d in ot.shape),
                dtype=_torch_dtype_for(torch, ot.dtype),
                device=ref_dev,
            )
            for ot in out_tensors
        ]
        return outs[0] if len(outs) == 1 else outs

    param_names = [t.name for t in in_tensors] + [s.name for s in non_dim_scalars] + [d.name for d in extra_dims]
    p_sig = ", ".join(param_names)
    wrap_ns: dict[str, Any] = {"_impl_core": _impl_core, "_fake_core": _fake_core}
    exec(f"def _impl({p_sig}):\n    return _impl_core({p_sig})\n", wrap_ns)
    exec(f"def _fake({p_sig}):\n    return _fake_core({p_sig})\n", wrap_ns)

    custom_fn = torch.library.custom_op(op_qualname, wrap_ns["_impl"], mutates_args=(), schema=schema)
    custom_fn.register_fake(wrap_ns["_fake"])
    op_handle = getattr(getattr(torch.ops, namespace), kernel.name)
    _OP_CACHE[op_key] = op_handle
    return op_handle
