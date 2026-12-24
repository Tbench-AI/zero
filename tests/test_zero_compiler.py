"""Comprehensive test suite for Tbench Zero frontend, Z3 formal verifier, codegen, and differential numerics."""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tbench_zero.cli import main
from tbench_zero.codegen import emit_c11_source, emit_gpu_source
from tbench_zero.diagnostics import ZeroError
from tbench_zero.frontend import parse_zero_file, parse_zero_source
from tbench_zero.interpreter import compile_and_load_c11, find_c_compiler, simulate_kernel
from tbench_zero.ir import pretty_print_kernel
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

REPO_ROOT = Path(__file__).resolve().parents[1]
ADD_RMS = REPO_ROOT / "kernels" / "add_rms.zero"
GEMM = REPO_ROOT / "kernels" / "gemm.zero"
UNSAFE_BOUNDS = REPO_ROOT / "examples" / "unsafe_bounds.zero"
UNSAFE_BARRIER = REPO_ROOT / "examples" / "unsafe_barrier.zero"
UNSAFE_EPSILON = REPO_ROOT / "examples" / "unsafe_epsilon.zero"


def test_frontend_parses_kernels_and_rejects_python_escape_hatches() -> None:
    mod_rms = parse_zero_file(ADD_RMS)
    assert len(mod_rms.kernels) == 1
    ir_txt = pretty_print_kernel(mod_rms.kernels[0])
    assert "kernel @add_rms" in ir_txt
    assert "reduce.workgroup.add" in ir_txt

    mod_gemm = parse_zero_file(GEMM)
    assert "barrier.workgroup()" in pretty_print_kernel(mod_gemm.kernels[0])

    # Must NEVER permit Python imports, classes, eval, or slicing
    for bad in [
        "import os\n@kernel(grid=(N,), block=(1,))\ndef k(N: dim): pass\n",
        "class Foo: pass\n",
        "@kernel(grid=(N,), block=(1,))\ndef k(N: dim, x: In[f32, N]):\n    v = eval('1')\n",
    ]:
        with pytest.raises(ZeroError):
            parse_zero_source(bad)


def test_verify_valid_kernels_across_all_targets() -> None:
    targets = resolve_targets("all")
    for path in (ADD_RMS, GEMM):
        mod = parse_zero_file(path)
        res = verify_module(mod, targets)
        assert res["passed"] is True, json.dumps([r["diagnostics"] for r in res["reports"]], indent=2)
        by_target = {r["target"]: r for r in res["reports"]}
        assert set(by_target.keys()) == {"cuda:sm90", "cuda:sm100", "hip:gfx942", "metal:apple", "vulkan:spirv", "cpu:c11"}
        if path == ADD_RMS:
            # Verify subgroup-specific scratch accounting: 256/32*4 = 32B CUDA vs 256/64*4 = 16B MI300X
            assert by_target["cuda:sm90"]["resources"]["reduction_scratch_bytes"] == 32
            assert by_target["hip:gfx942"]["resources"]["reduction_scratch_bytes"] == 16
            assert by_target["cuda:sm90"]["obligations"]["alignment"] == "PROVED_WITH_LAUNCH_GUARDS"
        else:
            assert by_target["cuda:sm90"]["resources"]["user_shared_bytes"] == 2048
            assert by_target["hip:gfx942"]["resources"]["user_shared_bytes"] == 2048


def test_verify_catches_unsafe_bounds_with_minimized_witness() -> None:
    mod = parse_zero_file(UNSAFE_BOUNDS)
    res = verify_module(mod, resolve_targets("cuda:sm90"))
    assert res["passed"] is False
    diags = res["reports"][0]["diagnostics"]
    assert any(d["code"] == "Z1001" for d in diags)
    z1001 = next(d for d in diags if d["code"] == "Z1001")
    ce = z1001["counterexample"]
    assert ce["M"] == 1 and ce["K"] == 1
    assert ce["threadIdx.x"] == 1


def test_verify_catches_divergent_barrier_deadlock() -> None:
    mod = parse_zero_file(UNSAFE_BARRIER)
    res = verify_module(mod, resolve_targets("hip:gfx942"))
    assert res["passed"] is False
    diags = res["reports"][0]["diagnostics"]
    assert any(d["code"] == "Z1401" for d in diags)
    z1401 = next(d for d in diags if d["code"] == "Z1401")
    ce = z1401["counterexample"]
    assert ce["thread_a.x"] < 128 and ce["thread_b.x"] >= 128


def test_verify_catches_missing_epsilon_div_by_zero() -> None:
    mod = parse_zero_file(UNSAFE_EPSILON)
    res = verify_module(mod, resolve_targets("cuda:sm90"))
    assert res["passed"] is False
    diags = res["reports"][0]["diagnostics"]
    assert any(d["code"] == "Z1301" for d in diags)


def test_verify_catches_misaligned_load4_shared_oob_budget_race_and_contradiction() -> None:
    # 1. Misaligned load4 (j + 1) -> Z1201
    bad_align = ADD_RMS.read_text(encoding="utf-8").replace("load4(x, r, j)", "load4(x, r, j + 1)", 1)
    r1 = verify_module(parse_zero_source(bad_align), resolve_targets("cuda:sm90"))
    assert any(d["code"] == "Z1201" for d in r1["reports"][0]["diagnostics"])

    # 2. Shared OOB a[ty, tx + 1] -> Z1101
    bad_sh_oob = GEMM.read_text(encoding="utf-8").replace("a[ty, tx] =", "a[ty, tx + 1] =", 1)
    r2 = verify_module(parse_zero_source(bad_sh_oob), resolve_targets("cuda:sm90"))
    assert any(d["code"] == "Z1101" for d in r2["reports"][0]["diagnostics"])

    # 3. Oversized static shared memory (65536 B > 49152 B CUDA limit, <= 65536 B MI300X LDS) -> Z1102 on CUDA, OK on MI300X
    big_smem = """
T: const = 16
@kernel(grid=(N,), block=(T,))
def big(N: dim, x: In[f32, N, T], y: Out[f32, N, T]):
    requires(N > 0)
    requires(bounded(x, 10.0))
    buf = shared(f32, 128, 128)
    r = bid(0)
    t = tid(0)
    buf[0, t] = x[r, t]
    y[r, t] = buf[0, t]
"""
    r3_cuda = verify_module(parse_zero_source(big_smem), resolve_targets("cuda:sm90"))
    assert any(d["code"] == "Z1102" for d in r3_cuda["reports"][0]["diagnostics"])
    r3_hip = verify_module(parse_zero_source(big_smem), resolve_targets("hip:gfx942"))
    assert r3_hip["passed"] is True

    # 4. Missing second sync_threads() in GEMM loop -> Z1402 (loop-backedge WAR race)
    lines = GEMM.read_text(encoding="utf-8").splitlines()
    last_sync_idx = max(i for i, ln in enumerate(lines) if "sync_threads()" in ln)
    lines.pop(last_sync_idx)
    r4 = verify_module(parse_zero_source("\n".join(lines) + "\n"), resolve_targets("cuda:sm90"))
    assert any(d["code"] == "Z1402" for d in r4["reports"][0]["diagnostics"])

    # 5. Contradictory requires(N > 0 and N < 0) -> Z1501
    contra = """
@kernel(grid=(N,), block=(1,))
def c(N: dim, x: In[f32, N], y: Out[f32, N]):
    requires(N > 0 and N < 0)
    r = bid(0)
    y[r] = x[r]
"""
    r5 = verify_module(parse_zero_source(contra), resolve_targets("cuda:sm90"))
    assert any(d["code"] == "Z1501" for d in r5["reports"][0]["diagnostics"])


def test_codegen_cuda_vs_rocm_hip_and_c11_structure() -> None:
    mod = parse_zero_file(ADD_RMS)
    k = mod.kernels[0]
    cuda_src = emit_gpu_source(k, resolve_targets("cuda:sm90")[0])
    hip_src = emit_gpu_source(k, resolve_targets("hip:gfx942")[0])
    c11_src = emit_c11_source(k, resolve_targets("cpu:c11", cpu_subgroup=64)[0])

    assert "#include <cuda_runtime.h>" in cuda_src
    assert "__shfl_down_sync(0xffffffffu, v, delta, 32)" in cuda_src
    assert "zero_block_sum<256, 32>" in cuda_src

    assert "#include <hip/hip_runtime.h>" in hip_src
    assert "__shfl_down(v, delta, 64)" in hip_src
    assert "zero_block_sum<256, 64>" in hip_src
    assert "0xffffffffu" not in hip_src

    assert "zero_cpu_block_sum(_red_in, 256u, 64u)" in c11_src


def test_differential_rms_and_upper_wave64_lanes_and_gemm(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)

    # 1. Fused residual RMSNorm across subgroup=32 and subgroup=64 including upper-32-lanes-only AMD wave64 test
    mod_rms = parse_zero_file(ADD_RMS)
    k_rms = mod_rms.kernels[0]
    for w_sub in (32, 64):
        N, D, eps = 2, 1024, 1e-5
        x = rng.uniform(-2.0, 2.0, size=(N, D)).astype(np.float32)
        skip = rng.uniform(-2.0, 2.0, size=(N, D)).astype(np.float32)
        # Put nonzero data ONLY in lanes 32..63 of each 64-lane wavefront on row 1
        x[1, :] = 0.0
        skip[1, :] = 0.0
        for tid in range(256):
            if (tid % 64) >= 32:
                x[1, 4 * tid : 4 * tid + 4] = 1.5
        w = rng.uniform(-1.5, 1.5, size=(D,)).astype(np.float32)
        y_buf = [0.0] * (N * D)
        simulate_kernel(
            k_rms,
            {"N": N, "D": D, "eps": eps, "x": x.ravel().tolist(), "skip": skip.ravel().tolist(), "w": w.tolist(), "y": y_buf},
            subgroup_width=w_sub,
        )
        u64 = x.astype(np.float64) + skip.astype(np.float64)
        ref = (u64 / np.sqrt(np.mean(u64 * u64, axis=-1, keepdims=True) + eps)) * w.astype(np.float64)
        actual = np.array(y_buf, dtype=np.float32).reshape(N, D)
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-5)

    # 2. Tiled GEMM including non-multiples of 16: (1,1,1), (17,15,33), (31,33,32)
    mod_gemm = parse_zero_file(GEMM)
    k_gemm = mod_gemm.kernels[0]
    for M, N, K in [(1, 1, 1), (17, 15, 33), (31, 33, 32)]:
        A = rng.uniform(-1.5, 1.5, size=(M, K)).astype(np.float32)
        B = rng.uniform(-1.5, 1.5, size=(K, N)).astype(np.float32)
        C_buf = [0.0] * (M * N)
        simulate_kernel(k_gemm, {"M": M, "N": N, "K": K, "A": A.ravel().tolist(), "B": B.ravel().tolist(), "C": C_buf})
        ref = A.astype(np.float64) @ B.astype(np.float64)
        actual = np.array(C_buf, dtype=np.float32).reshape(M, N)
        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-5)

    # 3. If native C compiler is present (e.g. Linux/Windows CI), compile and verify C11 DLL/SO too!
    if find_c_compiler() is not None:
        lib = compile_and_load_c11(k_gemm, resolve_targets("cpu:c11")[0], tmp_path / "c11_gemm")
        M, N, K = 17, 15, 33
        A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
        B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float32)
        ca = (ctypes.c_float * A.size)(*A.ravel())
        cb = (ctypes.c_float * B.size)(*B.ravel())
        cc = (ctypes.c_float * (M * N))()
        assert lib.zero_gemm_cpu(M, N, K, ca, cb, cc) == 0
        ref = A.astype(np.float64) @ B.astype(np.float64)
        np.testing.assert_allclose(np.array(list(cc), dtype=np.float32).reshape(M, N), ref, rtol=1e-5, atol=1e-5)


def test_cli_build_check_and_test(tmp_path: Path) -> None:
    out_dir = tmp_path / "build"
    assert main(["check", str(ADD_RMS), "--target", "all"]) == 0
    assert main(["check", str(UNSAFE_BOUNDS), "--target", "cuda:sm90"]) == 1
    assert main(["build", str(ADD_RMS), "--target", "all", "--out", str(out_dir)]) == 0
    for expected in (
        "add_rms.sm90.cu",
        "add_rms.sm100.cu",
        "add_rms.gfx942.hip",
        "add_rms.c",
        "add_rms.h",
        "add_rms.abi.json",
        "add_rms.verify.json",
    ):
        assert (out_dir / expected).is_file(), f"Missing emitted artifact {expected}"
    assert list((out_dir / "proofs").glob("*.smt2"))
    assert main(["test", str(ADD_RMS), "--backend", "sim", "--cpu-subgroup", "64"]) == 0
    assert main(["test", str(GEMM), "--backend", "sim"]) == 0


def test_adversarial_soundness_regressions() -> None:
    tgt = resolve_targets("cuda:sm90")

    # 1. Negative-dividend modulo/div bypass (Z3 Euclidean (-1)%4 == 3 vs C truncating (-1)%4 == -1 OOB) -> Z1002
    neg_mod = """
@kernel(grid=(N,), block=(4,))
def bad_mod(N: dim, x: In[f32, 4], y: Out[f32, 4]):
    requires(N > 0)
    idx = (tid(0) - 1) % 4
    y[idx] = x[idx]
"""
    r_mod = verify_module(parse_zero_source(neg_mod), tgt)
    assert r_mod["passed"] is False
    assert any(d["code"] == "Z1002" for d in r_mod["reports"][0]["diagnostics"])

    # 2. Integer division by zero -> Z1002
    div_zero = """
@kernel(grid=(N,), block=(4,))
def bad_div(N: dim, x: In[f32, 4], y: Out[f32, 4]):
    requires(N > 0)
    idx = tid(0) // 0
    y[idx] = x[idx]
"""
    r_dz = verify_module(parse_zero_source(div_zero), tgt)
    assert r_dz["passed"] is False
    assert any(d["code"] == "Z1002" for d in r_dz["reports"][0]["diagnostics"])

    # 3. Non-uniform loop trip count containing sync_threads() -> Z1401 deadlock
    nu_loop = """
@kernel(grid=(N,), block=(4,))
def bad_loop_sync(N: dim, x: In[f32, 4], y: Out[f32, 4]):
    requires(N > 0)
    t = tid(0)
    for i in range(0, t, 1):
        sync_threads()
    y[t] = x[t]
"""
    r_nl = verify_module(parse_zero_source(nu_loop), tgt)
    assert r_nl["passed"] is False
    assert any(d["code"] == "Z1401" for d in r_nl["reports"][0]["diagnostics"])

    # 4. If-branch float mutation creating division by zero after merge -> Z1301
    if_fdiv = """
@kernel(grid=(N,), block=(4,))
def bad_if_div(N: dim, x: In[f32, 4], y: Out[f32, 4]):
    requires(N > 0)
    requires(bounded(x, 10.0))
    t = tid(0)
    d = 1.0
    if t == 0:
        d = 0.0
    y[t] = x[t] / d
"""
    r_ifd = verify_module(parse_zero_source(if_fdiv), tgt)
    assert r_ifd["passed"] is False
    assert any(d["code"] == "Z1301" for d in r_ifd["reports"][0]["diagnostics"])

    # 5. If-branch int mutation creating OOB after merge -> Z1001
    if_int = """
@kernel(grid=(N,), block=(4,))
def bad_if_idx(N: dim, x: In[f32, N], y: Out[f32, N]):
    requires(N > 0)
    idx = 0
    if tid(0) == 0:
        idx = N
    y[idx] = x[0]
"""
    r_ifi = verify_module(parse_zero_source(if_int), tgt)
    assert r_ifi["passed"] is False
    assert any(d["code"] == "Z1001" for d in r_ifi["reports"][0]["diagnostics"])

    # 6. Binary32 subnormal underflow literal (1e-50 -> 0.0f) in denominator -> Z1301
    underflow = """
@kernel(grid=(N,), block=(1,))
def bad_underflow(N: dim, x: In[f32, N], y: Out[f32, N]):
    requires(N > 0)
    requires(bounded(x, 10.0))
    r = bid(0)
    y[r] = x[r] / 1e-50
"""
    r_uf = verify_module(parse_zero_source(underflow), tgt)
    assert r_uf["passed"] is False
    assert any(d["code"] == "Z1301" for d in r_uf["reports"][0]["diagnostics"])

    # 7. Potentially non-positive grid dimension -> Z1105
    zero_grid = """
@kernel(grid=(N - 1,), block=(1,))
def bad_grid(N: dim, x: In[f32, N], y: Out[f32, N]):
    requires(N > 0)
    r = bid(0)
    y[r] = x[r]
"""
    r_zg = verify_module(parse_zero_source(zero_grid), tgt)
    assert r_zg["passed"] is False
    assert any(d["code"] == "Z1105" for d in r_zg["reports"][0]["diagnostics"])

    # 8. Loop-mutated outer integer variable cannot retain stale pre-loop constant value -> Z1001
    loop_int = """
@kernel(grid=(1,), block=(1,))
def bad_loop_idx(N: dim, x: In[f32, N], y: Out[f32, N]):
    requires(N > 0)
    acc = 0
    for i in range(0, 4, 1):
        acc = acc + 1
    y[acc] = x[0]
"""
    r_li = verify_module(parse_zero_source(loop_int), tgt)
    assert r_li["passed"] is False
    assert any(d["code"] == "Z1001" for d in r_li["reports"][0]["diagnostics"])

    # 9. Circular requires(n // 2 == 0) with signed i64 (C (-1)/2 == 0 passes guard!) -> Z1002
    circ_req = """
@kernel(grid=(1,), block=(1,))
def bad_req_div(n: i64, x: In[f32, 1], y: Out[f32, 2]):
    requires(n // 2 == 0)
    y[n] = x[0]
"""
    r_cr = verify_module(parse_zero_source(circ_req), tgt)
    assert r_cr["passed"] is False
    assert any(d["code"] == "Z1002" for d in r_cr["reports"][0]["diagnostics"])

    # 10. Mutable loop bound hoisting: end=1; for i in range(0, end, 1): end=2 must hoist stop before loop
    hoist_k = parse_zero_source(
        """
@kernel(grid=(1,), block=(1,))
def hoist(x: In[f32, 1], y: Out[f32, 1]):
    end = 1
    for i in range(0, end, 1):
        y[i] = x[0]
        end = 2
"""
    ).kernels[0]
    assert "const int64_t _z_stop_" in emit_c11_source(hoist_k, resolve_targets("cpu:c11")[0])
    assert "const int64_t _z_stop_" in emit_gpu_source(hoist_k, resolve_targets("cuda:sm90")[0])

    # 11. Reassigning immutable scalar parameters (dim / f32) rejected by frontend -> Z0042
    for bad_param_mut in [
        "@kernel(grid=(1,), block=(1,))\ndef k(n: dim, y: Out[f32, n]):\n    requires(n == 1)\n    n = 2\n    y[1] = 1.0\n",
        "@kernel(grid=(1,), block=(1,))\ndef k(a: f32, y: Out[f32, 1]):\n    requires(a == 1.0)\n    a = 0.0\n    y[0] = a\n",
    ]:
        with pytest.raises(ZeroError):
            parse_zero_source(bad_param_mut)

    # 12. IEEE-754 f32 absorption / underflow in divisor -> Z1301
    for f32_div_case in [
        "y[0] = x[0] / (1e-30 * 1e-30)",
        "y[0] = x[0] / ((16777216.0 + 1.0) - 16777216.0)",
        "d = 1.0\n    for i in range(0, 2, 1):\n        y[0] = x[0] / d\n        d = 0.0",
        "if 1.0 / 0.0 == 0.0:\n        y[0] = x[0]",
        "s = shared(f32, 1)\n    s[0] = x[0] / 0.0\n    y[0] = s[0]",
    ]:
        src = f"@kernel(grid=(1,), block=(1,))\ndef k(x: In[f32, 1], y: Out[f32, 1]):\n    requires(bounded(x, 10.0))\n    {f32_div_case}\n"
        res_f = verify_module(parse_zero_source(src), tgt)
        assert res_f["passed"] is False, f"Expected Z1301 on:\n{src}"
        assert any(d["code"] == "Z1301" for d in res_f["reports"][0]["diagnostics"])

    # 13. Real vs binary32 branch pruning: `if 16777216.0 + 1.0 == 16777216.0: y[1] = x[0]` -> Z1001
    f32_branch = """
@kernel(grid=(1,), block=(1,))
def k(x: In[f32, 1], y: Out[f32, 1]):
    if 16777216.0 + 1.0 == 16777216.0:
        y[1] = x[0]
"""
    r_fb = verify_module(parse_zero_source(f32_branch), tgt)
    assert r_fb["passed"] is False
    assert any(d["code"] == "Z1001" for d in r_fb["reports"][0]["diagnostics"])

    # 14. Signed i32 cast into sqrt -> Z1302
    sqrt_i32 = """
@kernel(grid=(1,), block=(1,))
def k(i: i32, y: Out[f32, 1]):
    y[0] = sqrt(f32(i))
"""
    r_si = verify_module(parse_zero_source(sqrt_i32), tgt)
    assert r_si["passed"] is False
    assert any(d["code"] == "Z1302" for d in r_si["reports"][0]["diagnostics"])

    # 15. Signed int64 overflow in integer arithmetic -> Z1002
    ovf_i64 = """
@kernel(grid=(1,), block=(1,))
def k(x: In[f32, 1], y: Out[f32, 1]):
    y[0] = x[0] + f32(9223372036854775807 + 1)
"""
    r_ov = verify_module(parse_zero_source(ovf_i64), tgt)
    assert r_ov["passed"] is False
    assert any(d["code"] == "Z1002" for d in r_ov["reports"][0]["diagnostics"])

    # 16. Uniform local variable in `if` containing `sync_threads()` must emit `_v_a[0]` cleanly in C11
    uni_sync = parse_zero_source(
        """
@kernel(grid=(1,), block=(1,))
def k(x: In[f32, 1], y: Out[f32, 1]):
    a = 1
    if a == 1:
        sync_threads()
    y[0] = x[0]
"""
    )
    assert verify_module(uni_sync, resolve_targets("cpu:c11"))["passed"] is True
    c11_uni = emit_c11_source(uni_sync.kernels[0], resolve_targets("cpu:c11")[0])
    assert "_v_a[0]" in c11_uni


def test_v05_vectorized_wmma_and_flash_attn_v2_verification_and_codegen() -> None:
    targets = resolve_targets("all")
    for kname in ("swiglu_bf16.zero", "softmax_vec4.zero", "gemm_wmma.zero", "flash_attn_v2.zero"):
        mod = parse_zero_file(REPO_ROOT / "kernels" / kname)
        res = verify_module(mod, targets)
        assert res["passed"] is True, f"{kname} failed Z3 verification: {res}"

    # Verify real hardware lowering across all 5 backends for gemm_wmma
    wmma_k = parse_zero_file(REPO_ROOT / "kernels" / "gemm_wmma.zero").kernels[0]
    cu_src = emit_gpu_source(wmma_k, resolve_targets("cuda:sm90")[0])
    hip_src = emit_gpu_source(wmma_k, resolve_targets("hip:gfx942")[0])
    from tbench_zero.codegen import emit_metal_source, emit_vulkan_source
    mtl_src = emit_metal_source(wmma_k, resolve_targets("metal:apple")[0])
    vk_src = emit_vulkan_source(wmma_k, resolve_targets("vulkan:spirv")[0])
    assert "nvcuda::wmma::mma_sync" in cu_src
    assert "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k" in hip_src
    assert "simdgroup_multiply_accumulate" in mtl_src
    assert "verified 16x16x16 tile matmul" in vk_src

    # Verify Vulkan subgroup arithmetic & CUDA/HIP aligned float4 loads on softmax_vec4
    sm4_k = parse_zero_file(REPO_ROOT / "kernels" / "softmax_vec4.zero").kernels[0]
    sm4_cu = emit_gpu_source(sm4_k, resolve_targets("cuda:sm90")[0])
    sm4_vk = emit_vulkan_source(sm4_k, resolve_targets("vulkan:spirv")[0])
    assert "reinterpret_cast<const float4*>" in sm4_cu
    assert "GL_KHR_shader_subgroup_arithmetic" in sm4_vk
    assert "subgroupAdd(" in sm4_vk
    assert "subgroupMax(" in sm4_vk


def test_v05_mma_tile16_negative_counterexamples() -> None:
    # 1. Missing K % 16 == 0 -> Z1502
    bad_k_mod = """
TILE: const = 16
@kernel(grid=(ceildiv(N, TILE), ceildiv(M, TILE)), block=(64,))
def bad_wmma_k(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 1024)
    requires(M % 16 == 0 and N % 16 == 0)
    requires(bounded(A, 16.0) and bounded(B, 16.0))
    mma_tile16(C, A, B, bid(1) * TILE, bid(0) * TILE, K)
"""
    r1 = verify_module(parse_zero_source(bad_k_mod), resolve_targets("cuda:sm90"))
    assert r1["passed"] is False
    assert any(d["code"] == "Z1502" for d in r1["reports"][0]["diagnostics"])

    # 2. Block size 32 fails on AMD 64-lane CDNA3 wavefront -> Z1501
    bad_block = """
TILE: const = 16
@kernel(grid=(ceildiv(N, TILE), ceildiv(M, TILE)), block=(32,))
def bad_wmma_blk(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 1024)
    requires(M % 16 == 0 and N % 16 == 0 and K % 16 == 0)
    requires(bounded(A, 16.0) and bounded(B, 16.0))
    mma_tile16(C, A, B, bid(1) * TILE, bid(0) * TILE, K)
"""
    r2 = verify_module(parse_zero_source(bad_block), resolve_targets("hip:gfx942"))
    assert r2["passed"] is False
    assert any(d["code"] == "Z1501" for d in r2["reports"][0]["diagnostics"])

    # 3. Divergent mma_tile16 inside thread-dependent if -> Z1401
    bad_div = """
TILE: const = 16
@kernel(grid=(ceildiv(N, TILE), ceildiv(M, TILE)), block=(64,))
def bad_wmma_div(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 1024)
    requires(M % 16 == 0 and N % 16 == 0 and K % 16 == 0)
    requires(bounded(A, 16.0) and bounded(B, 16.0))
    if tid(0) < 32:
        mma_tile16(C, A, B, bid(1) * TILE, bid(0) * TILE, K)
"""
    r3 = verify_module(parse_zero_source(bad_div), resolve_targets("cuda:sm90"))
    assert r3["passed"] is False
    assert any(d["code"] == "Z1401" for d in r3["reports"][0]["diagnostics"])

    # 4. Missing bounded(...) on A/B -> Z1302
    bad_bnd = """
TILE: const = 16
@kernel(grid=(ceildiv(N, TILE), ceildiv(M, TILE)), block=(64,))
def bad_wmma_bnd(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 1024)
    requires(M % 16 == 0 and N % 16 == 0 and K % 16 == 0)
    mma_tile16(C, A, B, bid(1) * TILE, bid(0) * TILE, K)
"""
    r4 = verify_module(parse_zero_source(bad_bnd), resolve_targets("cuda:sm90"))
    assert r4["passed"] is False
    assert any(d["code"] == "Z1302" for d in r4["reports"][0]["diagnostics"])


def test_v06_mma_tile64x128_verification_codegen_and_parity() -> None:
    targets = resolve_targets("all")
    mod = parse_zero_file(REPO_ROOT / "kernels" / "gemm_wgmma_64x128.zero")
    res = verify_module(mod, targets)
    assert res["passed"] is True, f"gemm_wgmma_64x128.zero failed Z3 verification: {res}"

    k = mod.kernels[0]
    from tbench_zero.codegen import emit_metal_source, emit_vulkan_source
    cu_src = emit_gpu_source(k, resolve_targets("cuda:sm90")[0])
    hip_src = emit_gpu_source(k, resolve_targets("hip:gfx942")[0])
    mtl_src = emit_metal_source(k, resolve_targets("metal:apple")[0])
    vk_src = emit_vulkan_source(k, resolve_targets("vulkan:spirv")[0])
    c11_src = emit_c11_source(k, resolve_targets("cpu:c11")[0])

    assert "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16" in cu_src
    assert "cp.async.cg.shared.global" in cu_src
    assert "ldmatrix.sync.aligned.x4.m8n8.shared.b16" in cu_src
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in cu_src
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize" in cu_src
    assert "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k" in hip_src
    assert "uint16_t sA[2][64][32]" in hip_src
    assert "simdgroup_multiply_accumulate" in mtl_src
    assert "verified 64x128x64 tile matmul" in vk_src
    assert "for (int64_t _ri = 0; _ri < 64; ++_ri)" in c11_src

    # Interpreter numerical parity check on 64x128x64 BF16 GEMM
    from tbench_zero.interpreter import bf16_u16_to_f32, f32_to_bf16_u16
    rng = np.random.default_rng(2026)
    M, N, K = 64, 128, 64
    a_f = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
    b_f = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float32)
    a_u16 = [f32_to_bf16_u16(float(x)) for x in a_f.ravel()]
    b_u16 = [f32_to_bf16_u16(float(x)) for x in b_f.ravel()]
    c_out = [0.0] * (M * N)
    simulate_kernel(k, {"M": M, "N": N, "K": K, "A": a_u16, "B": b_u16, "C": c_out})
    a_q = np.array([bf16_u16_to_f32(u) for u in a_u16], dtype=np.float32).reshape(M, K)
    b_q = np.array([bf16_u16_to_f32(u) for u in b_u16], dtype=np.float32).reshape(K, N)
    ref = a_q @ b_q
    got = np.array(c_out, dtype=np.float32).reshape(M, N)
    assert float(np.max(np.abs(got - ref))) < 1e-4


def test_v06_mma_tile64x128_negative_counterexamples() -> None:
    # 1. Missing K % 64 == 0 -> Z1502
    bad_k = """
@kernel(grid=(N // 128, M // 64), block=(128,))
def bad64_k(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 4096)
    requires(M % 64 == 0 and N % 128 == 0 and K % 16 == 0)
    requires(bounded(A, 16.0) and bounded(B, 16.0))
    mma_tile64x128(C, A, B, bid(1) * 64, bid(0) * 128, K)
"""
    r1 = verify_module(parse_zero_source(bad_k), resolve_targets("cuda:sm90"))
    assert r1["passed"] is False
    assert any(d["code"] == "Z1502" for d in r1["reports"][0]["diagnostics"])

    # 2. Block size 64 < 128 warpgroup requirement -> Z1501
    bad_blk = """
@kernel(grid=(N // 128, M // 64), block=(64,))
def bad64_blk(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 4096)
    requires(M % 64 == 0 and N % 128 == 0 and K % 64 == 0)
    requires(bounded(A, 16.0) and bounded(B, 16.0))
    mma_tile64x128(C, A, B, bid(1) * 64, bid(0) * 128, K)
"""
    r2 = verify_module(parse_zero_source(bad_blk), resolve_targets("cuda:sm90"))
    assert r2["passed"] is False
    assert any(d["code"] == "Z1501" for d in r2["reports"][0]["diagnostics"])

    # 3. Non-uniform row0 (depends on tid) -> Z1401
    bad_uni = """
@kernel(grid=(N // 128, M // 64), block=(128,))
def bad64_uni(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 4096)
    requires(M % 64 == 0 and N % 128 == 0 and K % 64 == 0)
    requires(bounded(A, 16.0) and bounded(B, 16.0))
    if tid(0) < 64:
        mma_tile64x128(C, A, B, bid(1) * 64, bid(0) * 128, K)
"""
    r3 = verify_module(parse_zero_source(bad_uni), resolve_targets("cuda:sm90"))
    assert r3["passed"] is False
    assert any(d["code"] == "Z1401" for d in r3["reports"][0]["diagnostics"])

    # 4. Missing bounded(...) on A/B -> Z1302
    bad_bnd = """
@kernel(grid=(N // 128, M // 64), block=(128,))
def bad64_bnd(M: dim, N: dim, K: dim, A: In[bf16, M, K], B: In[bf16, K, N], C: Out[f32, M, N]):
    requires(M > 0 and N > 0 and K > 0 and K <= 4096)
    requires(M % 64 == 0 and N % 128 == 0 and K % 64 == 0)
    mma_tile64x128(C, A, B, bid(1) * 64, bid(0) * 128, K)
"""
    r4 = verify_module(parse_zero_source(bad_bnd), resolve_targets("cuda:sm90"))
    assert r4["passed"] is False
    assert any(d["code"] == "Z1302" for d in r4["reports"][0]["diagnostics"])
