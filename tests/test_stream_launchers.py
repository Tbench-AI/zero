# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Tests for CUDA Graph / HIP Graph capture-safe async stream launchers."""

from __future__ import annotations

from pathlib import Path

from tbench_zero.bindings import emit_pytorch_cpp
from tbench_zero.codegen.gpu import emit_abi_manifest, emit_gpu_source
from tbench_zero.frontend import parse_zero_file
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

ROOT = Path(__file__).resolve().parents[1]


def test_cuda_and_hip_emit_capture_safe_launch_stream_without_device_sync() -> None:
    mod = parse_zero_file(ROOT / "kernels" / "softmax.zero")
    k = mod.kernels[0]

    for tid, stream_ty in (("cuda:sm90", "cudaStream_t"), ("cuda:sm100", "cudaStream_t"), ("hip:gfx942", "hipStream_t")):
        target = resolve_targets(tid)[0]
        res = verify_module(mod, [target])
        assert res["passed"] is True
        src = emit_gpu_source(k, target, verify_report=res["reports"][0])
        assert f'extern "C" int {k.name}_launch_stream(' in src
        assert f"{stream_ty} stream)" in src
        assert "cudaDeviceSynchronize" not in src
        assert "hipDeviceSynchronize" not in src
        assert "cudaStreamSynchronize" not in src
        assert "hipStreamSynchronize" not in src

    manifest = emit_abi_manifest(k, resolve_targets("cuda:sm90,hip:gfx942"))
    assert manifest["stream_entrypoint"] == "softmax_launch_stream"

    torch_cpp = emit_pytorch_cpp(k)
    assert "at::cuda::getCurrentCUDAStream().stream()" in torch_cpp
    assert f"{k.name}_launch_stream(" in torch_cpp


def test_wgmma_kernel_guards_func_set_attribute_during_cuda_graph_capture() -> None:
    mod = parse_zero_file(ROOT / "kernels" / "gemm_wgmma_64x128.zero")
    k = mod.kernels[0]
    target = resolve_targets("cuda:sm90")[0]
    res = verify_module(mod, [target])
    assert res["passed"] is True
    src = emit_gpu_source(k, target, verify_report=res["reports"][0])
    assert "cudaStreamIsCapturing(stream, &_cap_status)" in src
    assert "cudaStreamCaptureStatusNone" in src
    assert f'extern "C" int {k.name}_launch_stream(' in src
    assert "cudaDeviceSynchronize" not in src
