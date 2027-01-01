from pathlib import Path
from tbench_zero.cli import main


def test_rms_norm_bf16_verify_and_differential():
    kpath = str(Path(__file__).resolve().parents[1] / "kernels" / "rms_norm_bf16.zero")
    assert main(["check", kpath, "--target", "all"]) == 0
    assert main(["test", kpath]) == 0
