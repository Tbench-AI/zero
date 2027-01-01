import math, random
from pathlib import Path
from tbench_zero.frontend import parse_zero_file
from tbench_zero.interpreter import simulate_kernel
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

KERNEL_PATH = Path(__file__).resolve().parent.parent / "kernels" / "mish.zero"

def test_mish_verifies_all_targets_and_matches_ref():
    mod = parse_zero_file(KERNEL_PATH)
    res = verify_module(mod, resolve_targets("all"))
    assert res["passed"], res
    rng = random.Random(26)
    x = [rng.uniform(-6.0, 6.0) for _ in range(300)]
    out = [0.0] * 300
    simulate_kernel(mod.kernels[0], {"N": 300, "x": x, "out": out}, subgroup_width=32)
    for xi, yi in zip(x, out):
        sp = math.log1p(math.exp(xi))
        ref = xi * math.tanh(sp)
        assert abs(yi - ref) < 1e-5
