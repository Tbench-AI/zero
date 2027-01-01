# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Tests for Zero v0.7.0 consumer GPU targets, quantization proofs, and tile autotuner."""

from __future__ import annotations

import json
import math
import struct

import pytest

from tbench_zero.autotune import autotune_tiles
from tbench_zero.cli import main
from tbench_zero.quant import (
    decode_fp8_e4m3,
    decode_fp8_e5m2,
    dequant_q4_k_block,
    encode_fp8_e4m3,
    encode_fp8_e5m2,
    pack_int4_pair,
    q4_k_storage_bytes,
    unpack_int4_pair,
    verify_quant_contract,
)
from tbench_zero.targets import DEFAULT_ALL_TARGETS, resolve_targets


def test_consumer_gpu_targets_and_backward_compat() -> None:
    assert len(resolve_targets("all")) == len(DEFAULT_ALL_TARGETS) == 6
    consumer = resolve_targets("cuda:consumer")
    assert [t.id for t in consumer] == ["cuda:sm86", "cuda:sm89"]
    assert consumer[0].architecture == "sm_86"
    assert consumer[1].architecture == "sm_89"
    ext = resolve_targets("all-extended")
    assert len(ext) == 8
    assert "cuda:sm86" in [t.id for t in ext]
    assert "cuda:sm89" in [t.id for t in ext]


def test_fp8_e4m3_and_e5m2_roundtrips() -> None:
    for val in (0.0, 1.0, -2.5, 448.0, -448.0, 0.25):
        got = decode_fp8_e4m3(encode_fp8_e4m3(val))
        assert math.isclose(got, val, rel_tol=0.15, abs_tol=1e-3)
    assert decode_fp8_e4m3(encode_fp8_e4m3(1000.0)) == 448.0

    for val in (0.0, 1.0, -4.0, 512.0, 16384.0):
        got = decode_fp8_e5m2(encode_fp8_e5m2(val))
        assert math.isclose(got, val, rel_tol=0.25, abs_tol=1e-3)


def test_int4_pack_unpack_and_q4_k_block() -> None:
    for lo in (-7, -1, 0, 3, 7):
        for hi in (-7, -2, 0, 5, 7):
            assert unpack_int4_pair(pack_int4_pair(lo, hi)) == (lo, hi)
    with pytest.raises(ValueError):
        pack_int4_pair(8, 0)

    assert q4_k_storage_bytes(256) == 144
    assert q4_k_storage_bytes(1024) == 576
    with pytest.raises(ValueError):
        q4_k_storage_bytes(255)

    blk = bytearray(144)
    struct.pack_into("<ee", blk, 0, 1.0, 0.0)
    blk[4] = 2  # scale[0] = 2
    blk[16] = 0x35  # lo=5, hi=3
    vals = dequant_q4_k_block(bytes(blk))
    assert len(vals) == 256
    assert vals[0] == pytest.approx(10.0)


def test_verify_quant_contract_pass_and_reject() -> None:
    ok = verify_quant_contract("fp8_e4m3", input_bound=200.0, scale=1.0, block_k=256, target="cuda:sm89")
    assert ok["passed"] is True
    assert ok["target"] == "cuda:sm89"

    ovf = verify_quant_contract("fp8_e4m3", input_bound=900.0, scale=1.0, block_k=256, target="cuda:sm89")
    assert ovf["passed"] is False
    assert any("Q1006" in e for e in ovf["errors"])

    misalign = verify_quant_contract("q4_k", input_bound=8.0, scale=1.0, block_k=128, target="cuda:sm86")
    assert misalign["passed"] is False
    assert any("Q1004" in e for e in misalign["errors"])

    smem = verify_quant_contract("fp8_e4m3", input_bound=1.0, scale=1.0, block_k=65536, target="cuda:sm89", f32_accum_limit=1e9)
    assert smem["passed"] is False
    assert any("Q1005" in e for e in smem["errors"])


def test_autotune_tiles_and_cli(capsys) -> None:
    res = autotune_tiles("cuda:sm89", m=2048, n=2048, k=2048, dtype="fp8_e4m3")
    assert res["best"] is not None
    assert res["best"]["legal"] is True
    assert res["best"]["smem_bytes"] <= 49152
    assert len(res["legal_candidates"]) >= 1

    rc1 = main(["quant-check", "--dtype", "q4_k", "--input-bound", "8", "--scale", "1", "--block-k", "256", "--target", "cuda:sm86", "--json"])
    assert rc1 == 0
    qc_out = json.loads(capsys.readouterr().out)
    assert qc_out["passed"] is True

    rc2 = main(["autotune", "--target", "cuda:sm89", "--m", "1024", "--n", "1024", "--k", "1024", "--dtype", "bf16", "--json"])
    assert rc2 == 0
    at_out = json.loads(capsys.readouterr().out)
    assert at_out["best"] is not None
