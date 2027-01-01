from pathlib import Path
from tbench_zero.cli import main


def test_relu2_glu_verify_and_differential():
    kpath = str(Path(__file__).resolve().parents[1] / "kernels" / "relu2_glu.zero")
    assert main(["check", kpath, "--target", "all"]) == 0
    assert main(["test", kpath]) == 0
