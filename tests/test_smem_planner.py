from pathlib import Path
from tbench_zero.smem_planner import plan_kernel_occupancy


def test_smem_planner_reports_all_targets():
    kpath = Path(__file__).resolve().parents[1] / "kernels" / "add_rms.zero"
    plan = plan_kernel_occupancy(kpath, target_spec="all")
    assert plan["all_verified"] is True
    assert len(plan["plans"]) >= 4
    for row in plan["plans"]:
        assert row["verified"] is True
        assert 0.0 < row["theoretical_occupancy"] <= 1.0
        assert row["shared_bytes"] <= row["shared_limit_bytes"]
