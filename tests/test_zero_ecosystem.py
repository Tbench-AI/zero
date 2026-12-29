"""End-to-end tests covering all 6 layers of the Tbench Zero AI/ML ecosystem."""

from __future__ import annotations

import io
import json
import math
import threading
from pathlib import Path

import pytest

from tbench_zero.autodiff import synthesize_backward_kernel
from tbench_zero.bench import benchmark_kernel_file
from tbench_zero.bindings import generate_bindings
from tbench_zero.cli import _run_differential_for_kernel, main as cli_main
from tbench_zero.dist import (
    DeviceSpec,
    DiLoCoOuterOptimizer,
    ZeroAllReduceServer,
    plan_heterogeneous_fleet,
    tcp_weighted_all_reduce,
)
from tbench_zero.eval_sdk import evaluate_candidate
from tbench_zero.frontend import parse_zero_file, parse_zero_source
from tbench_zero.interpreter import simulate_kernel
from tbench_zero.lsp import _write_lsp_message, analyze_document_diagnostics, run_lsp_server
from tbench_zero.pkg import pack_bundle, verify_bundle
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = REPO_ROOT / "kernels"
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_all_ten_llm_kernels_verify_across_all_six_targets() -> None:
    targets = resolve_targets("all")
    assert len(targets) == 6
    kernel_files = sorted(KERNELS_DIR.glob("*.zero"))
    assert len(kernel_files) >= 10
    for kf in kernel_files:
        mod = parse_zero_file(kf)
        res = verify_module(mod, targets)
        assert res["passed"], f"{kf.name} failed verification: {res}"
        assert len(res["reports"]) == 6


def test_differential_accuracy_for_new_llm_kernels() -> None:
    for name in ("add_rms_bf16.zero", "gemm_bf16.zero", "softmax.zero", "log_softmax.zero", "swiglu.zero", "rope.zero", "flash_attn.zero", "adamw.zero"):
        mod = parse_zero_file(KERNELS_DIR / name)
        ok, notes = _run_differential_for_kernel(mod.kernels[0], backend="sim", subgroup_width=64, seed=7)
        assert ok, f"{name} failed differential test: {notes}"


def test_negative_exp_overflow_and_log_and_block_max_caught() -> None:
    # 1. exp overflow
    res_exp = verify_module(parse_zero_file(EXAMPLES_DIR / "unsafe_exp_overflow.zero"), resolve_targets("cuda:sm90"))
    assert not res_exp["passed"]
    codes = {d["code"] for d in res_exp["reports"][0]["diagnostics"]}
    assert "Z1302" in codes

    # 2. log of non-positive value
    bad_log = """
T: const = 64
@kernel(grid=(N,), block=(T,))
def bad_log(N: dim, x: In[f32, N, T], y: Out[f32, N, T]):
    requires(N > 0 and bounded(x, 4.0))
    y[bid(0), tid(0)] = log(x[bid(0), tid(0)])
"""
    res_log = verify_module(parse_zero_source(bad_log), resolve_targets("cuda:sm90"))
    assert not res_log["passed"]
    assert "Z1302" in {d["code"] for d in res_log["reports"][0]["diagnostics"]}

    # 3. divergent block_max deadlock
    bad_bmax = """
T: const = 64
@kernel(grid=(N,), block=(T,))
def bad_bmax(N: dim, x: In[f32, N, T], y: Out[f32, N, T]):
    requires(N > 0 and bounded(x, 4.0))
    t = tid(0)
    m = 0.0
    if t < 32:
        m = block_max(x[bid(0), t])
    y[bid(0), t] = m
"""
    res_bm = verify_module(parse_zero_source(bad_bmax), resolve_targets("cuda:sm90"))
    assert not res_bm["passed"]
    assert "Z1401" in {d["code"] for d in res_bm["reports"][0]["diagnostics"]}


def test_zero_bind_generates_pytorch_rust_go(tmp_path: Path) -> None:
    for kf in ("add_rms.zero", "add_rms_bf16.zero", "softmax.zero"):
        mod = parse_zero_file(KERNELS_DIR / kf)
        written = generate_bindings(mod.kernels[0], "all", tmp_path / kf.replace(".zero", ""))
        assert len(written) == 8
        cpp = next(p for p in written if p.name.endswith("_torch.cpp")).read_text(encoding="utf-8")
        assert f"zero_launch_{mod.kernels[0].name}" in cpp
        if "bf16" in kf:
            assert "torch::kBFloat16" in cpp
            assert "uint16_t" in cpp


def test_zero_bind_generates_jax_ffi_and_cmake(tmp_path: Path) -> None:
    import shutil
    import subprocess

    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    for kf in ("add_rms.zero", "add_rms_bf16.zero", "softmax.zero"):
        mod = parse_zero_file(KERNELS_DIR / kf)
        k = mod.kernels[0]
        jax_dir = tmp_path / f"{k.name}_jax"
        cmake_dir = tmp_path / f"{k.name}_cmake"

        assert cli_main(["bind", str(KERNELS_DIR / kf), "--lang", "jax", "--out", str(jax_dir)]) == 0
        assert cli_main(["bind", str(KERNELS_DIR / kf), "--lang", "cmake", "--out", str(cmake_dir)]) == 0

        cc_path = jax_dir / f"{k.name}_jax_ffi.cc"
        py_path = jax_dir / f"{k.name}_jax.py"
        cm_path = cmake_dir / "CMakeLists.txt"
        cfg_path = cmake_dir / "TbenchZeroConfig.cmake"
        assert cc_path.is_file() and py_path.is_file()
        assert cm_path.is_file() and cfg_path.is_file()

        cc_src = cc_path.read_text(encoding="utf-8")
        assert f"zero_jax_ffi_{k.name}" in cc_src
        assert f"zero_jax_ffi_handler_{k.name}" in cc_src
        assert f"zero_{k.name}_cpu" in cc_src
        if "bf16" in kf:
            assert "dtype != 16" in cc_src
            assert "uint16_t" in cc_src

        py_src = py_path.read_text(encoding="utf-8")
        compile(py_src, str(py_path), "exec")
        assert "jax.ffi.register_ffi_target" in py_src
        assert "jax.ffi.ffi_call" in py_src

        cm_src = cm_path.read_text(encoding="utf-8")
        cfg_src = cfg_path.read_text(encoding="utf-8")
        assert f"TbenchZero::{k.name}" in cm_src
        assert "TbenchZeroTargets" in cm_src
        assert "TbenchZeroConfig.cmake" in cm_src
        assert "TbenchZero_FOUND TRUE" in cfg_src

        if cxx is not None:
            obj_path = jax_dir / f"{k.name}_jax_ffi.o"
            proc = subprocess.run(
                [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-c", str(cc_path), "-o", str(obj_path)],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"{cxx} failed on {cc_path.name}:\n{proc.stderr}"
            assert obj_path.is_file()


def test_zero_grad_synthesizes_verified_backward_matching_finite_diff(tmp_path: Path) -> None:
    fwd_mod = parse_zero_file(KERNELS_DIR / "swiglu.zero")
    bwd_src = synthesize_backward_kernel(fwd_mod.kernels[0])
    bwd_path = tmp_path / "swiglu_bwd.zero"
    bwd_path.write_text(bwd_src, encoding="utf-8")

    bwd_mod = parse_zero_file(bwd_path)
    ver = verify_module(bwd_mod, resolve_targets("all"))
    assert ver["passed"], f"Synthesized backward kernel failed Z3 check: {ver}"

    # Verify analytical backward against central finite differences
    N = 16
    gate = [-1.5 + 0.2 * i for i in range(N)]
    up = [0.5 + 0.1 * i for i in range(N)]
    d_out = [1.0 - 0.05 * i for i in range(N)]
    d_gate = [0.0] * N
    d_up = [0.0] * N
    simulate_kernel(
        bwd_mod.kernels[0],
        {"N": N, "gate": gate, "up": up, "d_out": d_out, "d_gate": d_gate, "d_up": d_up},
    )
    h = 1e-4
    for i in range(N):
        f_gp = ((gate[i] + h) / (1.0 + math.exp(-(gate[i] + h)))) * up[i]
        f_gm = ((gate[i] - h) / (1.0 + math.exp(-(gate[i] - h)))) * up[i]
        num_dg = ((f_gp - f_gm) / (2 * h)) * d_out[i]
        num_du = (gate[i] / (1.0 + math.exp(-gate[i]))) * d_out[i]
        assert abs(d_gate[i] - num_dg) < 1e-3
        assert abs(d_up[i] - num_du) < 1e-4


def test_zero_dist_heterogeneous_planner_and_live_tcp_diloco() -> None:
    fleet = [
        DeviceSpec(name="h100", vendor="nvidia", target="cuda:sm90", bf16_tflops=989.0, vram_gb=80.0, count=2),
        DeviceSpec(name="mi300x", vendor="amd", target="hip:gfx942", bf16_tflops=1307.0, vram_gb=192.0, count=1),
        DeviceSpec(name="m4_max", vendor="apple", target="metal:apple", bf16_tflops=54.0, vram_gb=64.0, count=1),
    ]
    plan = plan_heterogeneous_fleet(fleet, global_batch=256, total_layers=32, layer_vram_gb=1.5)
    assert sum(b["micro_batch"] for b in plan.batch_splits) == 256
    assert sum(s["num_layers"] for s in plan.pipeline_stages) == 32
    assert plan.strategy == "heterogeneous_diloco_weighted_dp"
    assert set(plan.sync_topology["vendors"]) == {"amd", "apple", "nvidia"}
    assert len(plan.warnings) >= 1

    # Real localhost TCP weighted All-Reduce across 3 heterogeneous workers + DiLoCo outer step
    srv = ZeroAllReduceServer(world_size=3)
    srv.start()
    results: list[list[float]] = [[], [], []]
    try:
        worker_inputs = [
            (2.0, [1.0, 2.0, 3.0, 4.0]),  # e.g., MI300X weight 2
            (2.0, [2.0, 4.0, 6.0, 8.0]),  # e.g., H100 weight 2
            (1.0, [5.0, 5.0, 5.0, 5.0]),  # e.g., Apple M4 weight 1
        ]

        def run_worker(idx: int, w: float, vec: list[float]) -> None:
            results[idx] = tcp_weighted_all_reduce(srv.host, srv.port, vec, weight=w)

        threads = [
            threading.Thread(target=run_worker, args=(i, w, vec))
            for i, (w, vec) in enumerate(worker_inputs)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
    finally:
        srv.close()

    expected_avg = [
        (2.0 * 1.0 + 2.0 * 2.0 + 1.0 * 5.0) / 5.0,
        (2.0 * 2.0 + 2.0 * 4.0 + 1.0 * 5.0) / 5.0,
        (2.0 * 3.0 + 2.0 * 6.0 + 1.0 * 5.0) / 5.0,
        (2.0 * 4.0 + 2.0 * 8.0 + 1.0 * 5.0) / 5.0,
    ]
    for r in results:
        assert len(r) == 4
        for a, b in zip(r, expected_avg, strict=True):
            assert abs(a - b) < 1e-5

    opt = DiLoCoOuterOptimizer([10.0, 10.0, 10.0, 10.0], outer_lr=0.5, momentum=0.9)
    updated = opt.step(results[0])
    assert all(u < 10.0 for u in updated)


def test_zero_lsp_live_diagnostics_and_jsonrpc_protocol() -> None:
    bad_src = (EXAMPLES_DIR / "unsafe_bounds.zero").read_text(encoding="utf-8")
    diags = analyze_document_diagnostics("file:///unsafe_bounds.zero", bad_src, target_spec="cuda:sm90")
    assert any(d["code"] == "Z1001" for d in diags)

    in_buf = io.BytesIO()
    out_buf = io.BytesIO()
    _write_lsp_message(in_buf, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    _write_lsp_message(
        in_buf,
        {
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {"textDocument": {"uri": "file:///unsafe_bounds.zero", "text": bad_src}},
        },
    )
    _write_lsp_message(
        in_buf,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/codeAction",
            "params": {
                "textDocument": {"uri": "file:///unsafe_bounds.zero"},
                "context": {"diagnostics": diags},
            },
        },
    )
    good_src = (KERNELS_DIR / "add_rms.zero").read_text(encoding="utf-8")
    _write_lsp_message(
        in_buf,
        {
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {"textDocument": {"uri": "file:///add_rms.zero", "text": good_src}},
        },
    )
    _write_lsp_message(
        in_buf,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/hover",
            "params": {
                "textDocument": {"uri": "file:///add_rms.zero"},
                "position": {"line": 4, "character": 12},
            },
        },
    )
    _write_lsp_message(in_buf, {"jsonrpc": "2.0", "id": 4, "method": "shutdown", "params": {}})
    _write_lsp_message(in_buf, {"jsonrpc": "2.0", "method": "exit"})
    in_buf.seek(0)

    rc = run_lsp_server(in_stream=in_buf, out_stream=out_buf, target_spec="cuda:sm90")
    assert rc == 0
    raw_out = out_buf.getvalue().decode("utf-8")
    assert "tbench-zero-lsp" in raw_out
    assert "hoverProvider" in raw_out
    assert "codeActionProvider" in raw_out
    assert "publishDiagnostics" in raw_out
    assert "Z1001" in raw_out
    assert "requires(" in raw_out
    assert "Static shared / LDS bytes" in raw_out
    assert "cuda:sm90" in raw_out and "metal:apple" in raw_out


def test_zero_eval_sdk_and_bench_and_pkg_bundle(tmp_path: Path) -> None:
    # 1. RLVR eval SDK rewards
    r_bad = evaluate_candidate((EXAMPLES_DIR / "unsafe_barrier.zero").read_text(encoding="utf-8"), target_spec="cuda:sm90")
    assert r_bad["syntax_ok"] and not r_bad["z3_verified"] and r_bad["reward"] == 0.25
    assert any("Z1401" in fb for fb in r_bad["feedback"])

    r_good = evaluate_candidate(
        (KERNELS_DIR / "swiglu.zero").read_text(encoding="utf-8"),
        target_spec="cuda:sm90,metal:apple,vulkan:spirv,cpu:c11",
        test_cases=[
            {
                "inputs": {"N": 4, "gate": [0.0, 1.0, -1.0, 2.0], "up": [2.0, 3.0, 4.0, 5.0], "out": [0.0] * 4},
                "expected": {
                    "out": [
                        (g / (1.0 + math.exp(-g))) * u
                        for g, u in zip([0.0, 1.0, -1.0, 2.0], [2.0, 3.0, 4.0, 5.0], strict=True)
                    ]
                },
            }
        ],
    )
    assert r_good["reward"] == 1.0 and r_good["differential_ok"] is True, f"eval failed: {r_good}"

    # 2. Local reproducible benchmark harness
    b = benchmark_kernel_file(KERNELS_DIR / "swiglu.zero", warmup=1, iters=3)
    assert b["median_ms"] >= 0.0 and b["effective_gflops"] >= 0.0

    # 3. Proof-carrying bundle pack + Z3 replay verify + tamper detection
    bld = tmp_path / "pkg_build"
    assert cli_main(["build", str(KERNELS_DIR / "swiglu.zero"), "--target", "all", "--out", str(bld)]) == 0
    manifest_p = pack_bundle(KERNELS_DIR / "swiglu.zero", bld)
    assert manifest_p.is_file()
    v_ok = verify_bundle(bld)
    assert v_ok["passed"] and v_ok["replayed_smt2"] > 0

    # Tamper with emitted CUDA file -> must fail SHA-256 check
    cu_file = bld / "swiglu.sm90.cu"
    cu_file.write_text(cu_file.read_text(encoding="utf-8") + "\n// tampered\n", encoding="utf-8")
    v_tampered = verify_bundle(bld)
    assert not v_tampered["passed"] and any("swiglu.sm90.cu" in e for e in v_tampered["hash_errors"])


def test_zero_pkg_init_install_list_and_tamper_refusal(tmp_path: Path) -> None:
    from tbench_zero.pkg import init_package, install_bundle, list_installed_packages

    # 1. Scaffold zero.toml via `zero pkg init`
    proj = tmp_path / "my_kernels"
    assert cli_main(["pkg", "init", "my-attn", "--dir", str(proj)]) == 0
    toml_txt = (proj / "zero.toml").read_text(encoding="utf-8")
    assert 'name = "my-attn"' in toml_txt and 'license = "LicenseRef-Apache-2.0-NC"' in toml_txt

    # 2. Build, pack, install into isolated registry + zero.lock.json, and list
    bld = tmp_path / "swiglu_pkg"
    reg = tmp_path / ".zero_packages"
    lock = tmp_path / "zero.lock.json"
    assert cli_main(["build", str(KERNELS_DIR / "swiglu.zero"), "--target", "all", "--out", str(bld)]) == 0
    assert cli_main(["pkg", "pack", str(KERNELS_DIR / "swiglu.zero"), str(bld)]) == 0
    inst = install_bundle(bld, registry_dir=reg, lockfile_path=lock)
    assert inst["installed"] is True and inst["name"] == "swiglu" and inst["replayed_smt2"] > 0
    assert (reg / "swiglu" / "zero.pkg.json").is_file()
    assert lock.is_file()

    listed = list_installed_packages(lockfile_path=lock)
    assert listed["count"] == 1 and listed["packages"][0]["name"] == "swiglu"

    # 3. Tampered bundle MUST be refused by `install_bundle`
    bad_file = bld / "swiglu.sm90.cu"
    bad_file.write_text(bad_file.read_text(encoding="utf-8") + "\n// bad\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to install unverified"):
        install_bundle(bld, registry_dir=reg, lockfile_path=lock)


def test_soundness_regressions_nested_reduce_and_loop_widening() -> None:
    from tbench_zero.diagnostics import ZeroError

    # 1. Nested block_sum inside arithmetic expression must be rejected cleanly with Z0032
    nested_src = """
T: const = 64
@kernel(grid=(N,), block=(T,))
def bad_nested(N: dim, x: In[f32, N, T], y: Out[f32, N, T]):
    requires(N > 0 and bounded(x, 4.0))
    y[bid(0), tid(0)] = 1.0 + block_sum(x[bid(0), tid(0)])
"""
    with pytest.raises(ZeroError) as exc_info:
        parse_zero_source(nested_src)
    assert exc_info.value.diagnostic.code == "Z0032"

    # 2. Negative addend loop `acc = acc + (-1.0)` starting at 10.0 over 20 iters MUST fail Z1301 on 1.0 / acc
    neg_loop_src = """
T: const = 64
@kernel(grid=(N,), block=(T,))
def bad_neg_accum(N: dim, x: In[f32, N, T], y: Out[f32, N, T]):
    requires(N > 0 and bounded(x, 4.0))
    acc = 10.0
    for k in range(0, 20, 1):
        acc = acc + (-1.0)
    y[bid(0), tid(0)] = 1.0 / acc
"""
    res_neg = verify_module(parse_zero_source(neg_loop_src), resolve_targets("cuda:sm90"))
    assert not res_neg["passed"]
    assert "Z1301" in {d["code"] for d in res_neg["reports"][0]["diagnostics"]}

    # 3. Multiplicative exponential growth `acc = acc * 2.0` MUST widen soundly and reject `exp(acc)` with Z1302
    mul_loop_src = """
T: const = 64
@kernel(grid=(N,), block=(T,))
def bad_mul_loop(N: dim, x: In[f32, N, T], y: Out[f32, N, T]):
    requires(N > 0 and bounded(x, 4.0))
    acc = 1.0
    for k in range(0, 10, 1):
        acc = acc * 2.0
    y[bid(0), tid(0)] = exp(acc)
"""
    res_mul = verify_module(parse_zero_source(mul_loop_src), resolve_targets("cuda:sm90"))
    assert not res_mul["passed"]
    assert "Z1302" in {d["code"] for d in res_mul["reports"][0]["diagnostics"]}
