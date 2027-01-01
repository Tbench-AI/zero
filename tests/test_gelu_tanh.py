from pathlib import Path
from tbench_zero.cli import main


def test_gelu_tanh_verify_and_differential():
    kpath = str(Path(__file__).resolve().parents[1] / "kernels" / "gelu_tanh.zero")
    assert main(["check", kpath, "--target", "all"]) == 0
    assert main(["test", kpath]) == 0
