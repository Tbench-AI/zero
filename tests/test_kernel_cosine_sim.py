import math, random
from pathlib import Path
from tbench_zero.frontend import parse_zero_file
from tbench_zero.interpreter import simulate_kernel
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

KERNEL_PATH = Path(__file__).resolve().parent.parent / "kernels" / "cosine_sim.zero"

def test_cosine_sim_verifies_all_targets_and_matches_ref():
    mod = parse_zero_file(KERNEL_PATH)
    res = verify_module(mod, resolve_targets("all"))
    assert res["passed"], res
    rng = random.Random(27)
    N, D, eps = 2, 1024, 1e-6
    a = [rng.uniform(-2.0, 2.0) for _ in range(N * D)]
    b = [rng.uniform(-2.0, 2.0) for _ in range(N * D)]
    out = [0.0] * N
    simulate_kernel(mod.kernels[0], {"N": N, "D": D, "eps": eps, "a": a, "b": b, "out": out}, subgroup_width=32)
    for r in range(N):
        ra = a[r * D : (r + 1) * D]
        rb = b[r * D : (r + 1) * D]
        dot = sum(x * y for x, y in zip(ra, rb))
        ref = dot / (math.sqrt(sum(x * x for x in ra) + eps) * math.sqrt(sum(y * y for y in rb) + eps))
        assert abs(out[r] - ref) < 1e-4
