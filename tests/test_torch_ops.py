"""PyTorch `torch.library.custom_op` + `torch.compile(fullgraph=True)` parity tests for Tbench Zero."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tbench_zero.diagnostics import ZeroError
from tbench_zero.interpreter import find_c_compiler
from tbench_zero.torch_ops import load_torch_op

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(find_c_compiler() is None, reason="No C11 compiler on PATH")
def test_torch_custom_op_eager_and_compile_fullgraph(tmp_path: Path) -> None:
    torch.manual_seed(42)

    # 1. SwiGLU (f32)
    swiglu_op = load_torch_op(ROOT / "kernels" / "swiglu.zero", device="cpu", cache_dir=tmp_path / "swiglu")
    gate = torch.randn(1024, dtype=torch.float32).clamp(-4.0, 4.0)
    up = torch.randn(1024, dtype=torch.float32).clamp(-4.0, 4.0)
    ref_sw = torch.nn.functional.silu(gate) * up
    got_sw = swiglu_op(gate, up)
    assert torch.allclose(got_sw, ref_sw, atol=1e-5, rtol=1e-5)

    # 2. Vectorized BF16 SwiGLU (`load4`/`store4` + `exp(vec4)`)
    swiglu_bf16_op = load_torch_op(ROOT / "kernels" / "swiglu_bf16.zero", device="cpu", cache_dir=tmp_path / "swiglu_bf16")
    g_bf = gate.to(torch.bfloat16)
    u_bf = up.to(torch.bfloat16)
    ref_sw_bf = (torch.nn.functional.silu(g_bf.float()) * u_bf.float()).to(torch.bfloat16)
    got_sw_bf = swiglu_bf16_op(g_bf, u_bf)
    assert got_sw_bf.dtype == torch.bfloat16
    assert torch.allclose(got_sw_bf.float(), ref_sw_bf.float(), atol=2.5e-2)

    # 3. Vectorized Softmax (`load4`/`store4` + `block_max` + `block_sum`)
    sm_op = load_torch_op(ROOT / "kernels" / "softmax_vec4.zero", device="cpu", cache_dir=tmp_path / "sm4")
    x_sm = torch.randn(4, 1024, dtype=torch.float32).clamp(-6.0, 6.0)
    ref_sm = torch.softmax(x_sm, dim=-1)
    got_sm = sm_op(x_sm)
    assert torch.allclose(got_sm, ref_sm, atol=1e-5, rtol=1e-5)

    # 4. Tensor Core / Matrix Core BF16 GEMM (`mma_tile16`)
    gemm_op = load_torch_op(ROOT / "kernels" / "gemm_wmma.zero", device="cpu", cache_dir=tmp_path / "wmma")
    a_bf = torch.randn(32, 64, dtype=torch.bfloat16).clamp(-4.0, 4.0)
    b_bf = torch.randn(64, 48, dtype=torch.bfloat16).clamp(-4.0, 4.0)
    ref_c = torch.matmul(a_bf.float(), b_bf.float())
    got_c = gemm_op(a_bf, b_bf)
    assert got_c.dtype == torch.float32
    assert torch.allclose(got_c, ref_c, atol=1e-3, rtol=1e-3)

    # 5. Single-Pass Online-Softmax Causal FlashAttention-2
    fa_op = load_torch_op(ROOT / "kernels" / "flash_attn_v2.zero", device="cpu", cache_dir=tmp_path / "fa2")
    S, D = 16, 64
    scale = 1.0 / math.sqrt(D)
    q = torch.randn(S, D, dtype=torch.float32).clamp(-1.5, 1.5)
    k = torch.randn(S, D, dtype=torch.float32).clamp(-1.5, 1.5)
    v = torch.randn(S, D, dtype=torch.float32).clamp(-4.0, 4.0)
    scores = (q @ k.T) * scale
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    ref_o = torch.softmax(scores, dim=-1) @ v
    got_o = fa_op(q, k, v, scale)
    assert torch.allclose(got_o, ref_o, atol=1e-4, rtol=1e-4)

    # 6. `torch.compile(fullgraph=True)` zero-graph-break verification
    def fused_block(t_gate: torch.Tensor, t_up: torch.Tensor, t_a: torch.Tensor, t_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return swiglu_op(t_gate, t_up), gemm_op(t_a, t_b)

    compiled = torch.compile(fused_block, fullgraph=True, backend="eager")
    c_sw, c_gm = compiled(gate, up, a_bf, b_bf)
    assert torch.allclose(c_sw, ref_sw, atol=1e-5)
    assert torch.allclose(c_gm, ref_c, atol=1e-3)


def test_torch_custom_op_refuses_unverified_kernel(tmp_path: Path) -> None:
    with pytest.raises(ZeroError):
        load_torch_op(ROOT / "examples" / "unsafe_bounds.zero", device="cpu", cache_dir=tmp_path / "bad")
