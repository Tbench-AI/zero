import random
from pathlib import Path
from tbench_zero.frontend import parse_zero_file
from tbench_zero.interpreter import simulate_kernel
from tbench_zero.targets import resolve_targets
from tbench_zero.verify import verify_module

KERNEL_PATH = Path(__file__).resolve().parent.parent / "kernels" / "huber_loss.zero"

def test_huber_loss_verifies_all_targets_and_matches_ref():
    mod = parse_zero_file(KERNEL_PATH)
    res = verify_module(mod, resolve_targets("all"))
    assert res["passed"], res
    rng = random.Random(24)
    p = [rng.uniform(-5.0, 5.0) for _ in range(300)]
    t = [rng.uniform(-5.0, 5.0) for _ in range(300)]
    out = [0.0] * 300
    simulate_kernel(mod.kernels[0], {"N": 300, "delta": 1.0, "pred": p, "target": t, "out": out}, subgroup_width=32)
    for pi, ti, yi in zip(p, t, out):
        d = abs(pi - ti)
        ref = 0.5 * d * d if d <= 1.0 else (d - 0.5)
        assert abs(yi - ref) < 1e-5
