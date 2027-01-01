# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
"""Quantized tensor profiles (FP8 E4M3/E5M2, INT4, Q4_K) and interval/Z3 safety proofs.

Strictly additive module for Tbench Zero v0.7.0 (Issue #7):
- Pure-Python bit-exact encode/decode for OCP FP8 E4M3FN, IEEE/OCP FP8 E5M2,
  symmetric signed INT4 nibble packing, and GGML-layout Q4_K super-blocks.
- Formal range/alignment/SMEM/accumulator proof helper `verify_quant_contract`
  using Z3 when installed and exact analytical interval arithmetic otherwise.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Literal

from .targets import TargetSpec, resolve_targets

QuantDtype = Literal["fp8_e4m3", "fp8_e5m2", "int4", "q4_k"]


@dataclass(frozen=True)
class QuantSpec:
    dtype: QuantDtype
    bits_per_weight: float
    pack_group: int
    block_bytes: int
    max_abs: float
    has_inf: bool
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "bits_per_weight": self.bits_per_weight,
            "pack_group": self.pack_group,
            "block_bytes": self.block_bytes,
            "max_abs": self.max_abs,
            "has_inf": self.has_inf,
            "description": self.description,
        }


QUANT_SPECS: dict[str, QuantSpec] = {
    "fp8_e4m3": QuantSpec(
        dtype="fp8_e4m3",
        bits_per_weight=8.0,
        pack_group=1,
        block_bytes=1,
        max_abs=448.0,
        has_inf=False,
        description="OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mantissa, max 448.0, no Inf)",
    ),
    "fp8_e5m2": QuantSpec(
        dtype="fp8_e5m2",
        bits_per_weight=8.0,
        pack_group=1,
        block_bytes=1,
        max_abs=57344.0,
        has_inf=True,
        description="IEEE/OCP FP8 E5M2 (1 sign, 5 exp bias 15, 2 mantissa, max 57344.0)",
    ),
    "int4": QuantSpec(
        dtype="int4",
        bits_per_weight=4.0,
        pack_group=2,
        block_bytes=1,
        max_abs=7.0,
        has_inf=False,
        description="Symmetric signed INT4 [-7, 7], two values packed per byte (low nibble first)",
    ),
    "q4_k": QuantSpec(
        dtype="q4_k",
        bits_per_weight=4.5,
        pack_group=256,
        block_bytes=144,
        max_abs=15.0,
        has_inf=False,
        description="GGML Q4_K super-block: 256 4-bit weights in 144 bytes (f16 d, f16 dmin, 12B scales, 128B quants)",
    ),
}


def _encode_fp8(value: float, *, exp_bits: int, mant_bits: int, bias: int, max_abs: float, has_inf: bool) -> int:
    if math.isnan(value):
        return 0x7F if not has_inf else 0x7F
    sign = 1 if math.copysign(1.0, value) < 0 else 0
    mag = abs(value)
    if mag == 0.0:
        return sign << 7
    if math.isinf(mag):
        if has_inf:
            return (sign << 7) | (((1 << exp_bits) - 1) << mant_bits)
        mag = max_abs
    if mag > max_abs:
        mag = max_abs

    exp = math.floor(math.log2(mag))
    min_normal_exp = 1 - bias
    if exp < min_normal_exp:
        sub = round(mag / (2.0 ** (min_normal_exp - mant_bits)))
        sub = max(0, min((1 << mant_bits) - 1, sub))
        return (sign << 7) | sub

    stored_exp = exp + bias
    frac = (mag / (2.0 ** exp)) - 1.0
    mant = round(frac * (1 << mant_bits))
    if mant == (1 << mant_bits):
        mant = 0
        stored_exp += 1
    max_exp = (1 << exp_bits) - 1
    if stored_exp >= max_exp:
        if not has_inf:
            if stored_exp > max_exp or mant == ((1 << mant_bits) - 1):
                return (sign << 7) | (max_exp << mant_bits) | ((1 << mant_bits) - 2)
        else:
            return (sign << 7) | ((max_exp - 1) << mant_bits) | ((1 << mant_bits) - 1)
    return (sign << 7) | (stored_exp << mant_bits) | mant


def _decode_fp8(code: int, *, exp_bits: int, mant_bits: int, bias: int, has_inf: bool) -> float:
    b = code & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp_mask = (1 << exp_bits) - 1
    mant_mask = (1 << mant_bits) - 1
    exp = (b >> mant_bits) & exp_mask
    mant = b & mant_mask
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        return sign * (mant / (1 << mant_bits)) * (2.0 ** (1 - bias))
    if exp == exp_mask:
        if not has_inf and mant == mant_mask:
            return float("nan")
        if has_inf:
            return float("nan") if mant != 0 else sign * float("inf")
    return sign * (1.0 + mant / (1 << mant_bits)) * (2.0 ** (exp - bias))


def encode_fp8_e4m3(value: float) -> int:
    return _encode_fp8(value, exp_bits=4, mant_bits=3, bias=7, max_abs=448.0, has_inf=False)


def decode_fp8_e4m3(code: int) -> float:
    return _decode_fp8(code, exp_bits=4, mant_bits=3, bias=7, has_inf=False)


def encode_fp8_e5m2(value: float) -> int:
    return _encode_fp8(value, exp_bits=5, mant_bits=2, bias=15, max_abs=57344.0, has_inf=True)


def decode_fp8_e5m2(code: int) -> float:
    return _decode_fp8(code, exp_bits=5, mant_bits=2, bias=15, has_inf=True)


def pack_int4_pair(lo: int, hi: int) -> int:
    """Pack two signed INT4 values in [-7, 7] into one byte (two's-complement nibbles)."""
    if not (-7 <= lo <= 7 and -7 <= hi <= 7):
        raise ValueError(f"INT4 values must be in [-7, 7], got ({lo}, {hi}).")
    return (lo & 0x0F) | ((hi & 0x0F) << 4)


def unpack_int4_pair(byte: int) -> tuple[int, int]:
    """Unpack one byte into two signed INT4 values."""
    def _s4(n: int) -> int:
        n &= 0x0F
        return n - 16 if n >= 8 else n
    b = byte & 0xFF
    return _s4(b & 0x0F), _s4((b >> 4) & 0x0F)


def q4_k_storage_bytes(num_elements: int) -> int:
    """Compute exact byte count for GGML Q4_K super-blocks (256 weights = 144 bytes)."""
    if num_elements <= 0 or num_elements % 256 != 0:
        raise ValueError(f"Q4_K requires a positive multiple of 256 elements, got {num_elements}.")
    return (num_elements // 256) * 144


def dequant_q4_k_block(block: bytes) -> list[float]:
    """Decode one 144-byte Q4_K super-block into 256 FP32 values (pure Python)."""
    if len(block) != 144:
        raise ValueError(f"Q4_K block must be exactly 144 bytes, got {len(block)}.")
    d, dmin = struct.unpack_from("<ee", block, 0)
    scales_raw = block[4:16]
    qs = block[16:144]

    scales: list[int] = []
    mins: list[int] = []
    for j in range(8):
        if j < 4:
            scales.append(scales_raw[j] & 63)
            mins.append(scales_raw[j + 4] & 63)
        else:
            scales.append((scales_raw[j + 4] & 0x0F) | ((scales_raw[j - 4] >> 6) << 4))
            mins.append((scales_raw[j + 4] >> 4) | ((scales_raw[j] >> 6) << 4))

    out: list[float] = []
    for group in range(4):
        sc_lo, mn_lo = d * scales[2 * group], dmin * mins[2 * group]
        sc_hi, mn_hi = d * scales[2 * group + 1], dmin * mins[2 * group + 1]
        base = group * 32
        for i in range(32):
            out.append(sc_lo * (qs[base + i] & 0x0F) - mn_lo)
        for i in range(32):
            out.append(sc_hi * ((qs[base + i] >> 4) & 0x0F) - mn_hi)
    return out


def verify_quant_contract(
    dtype: str,
    *,
    input_bound: float,
    scale: float,
    block_k: int = 256,
    target: str | TargetSpec = "cuda:sm89",
    f32_accum_limit: float = 1e6,
) -> dict[str, Any]:
    """Verify overflow, pack alignment, shared-memory footprint, and F32 accumulator safety.

    Uses Z3 `Real`/`Int` SMT proof when `z3-solver` is importable, otherwise falls
    back transparently to exact analytical interval verification.
    """
    key = dtype.strip().lower()
    if key not in QUANT_SPECS:
        known = ", ".join(QUANT_SPECS.keys())
        raise ValueError(f"Unsupported quant dtype `{dtype}`. Supported: {known}.")
    spec = QUANT_SPECS[key]
    tspec = target if isinstance(target, TargetSpec) else resolve_targets(target)[0]

    errors: list[str] = []
    if input_bound < 0 or not math.isfinite(input_bound):
        errors.append(f"Q1001: input_bound must be finite and >= 0, got {input_bound!r}.")
    if scale <= 0 or not math.isfinite(scale):
        errors.append(f"Q1002: scale must be finite and > 0, got {scale!r}.")
    if block_k <= 0:
        errors.append(f"Q1003: block_k must be > 0, got {block_k!r}.")

    solver_name = "interval-exact"
    scaled_peak = (input_bound / scale) if (scale > 0 and math.isfinite(scale) and math.isfinite(input_bound)) else float("inf")
    accum_peak = input_bound * block_k

    # Packed staging bytes for one block_k tile (rounded up only for reporting)
    staging_bytes = (block_k * spec.block_bytes + spec.pack_group - 1) // spec.pack_group
    if block_k % spec.pack_group != 0:
        errors.append(
            f"Q1004: block_k={block_k} is not divisible by {spec.dtype} pack_group={spec.pack_group}."
        )
    if staging_bytes > tspec.static_shared_limit:
        errors.append(
            f"Q1005: staged {spec.dtype} tile ({staging_bytes} B) exceeds {tspec.id} static shared limit ({tspec.static_shared_limit} B)."
        )

    if not errors:
        try:
            import z3  # type: ignore[import-not-found]

            solver_name = "z3"
            x = z3.Real("x")
            s = z3.RealVal(str(scale))
            b = z3.RealVal(str(input_bound))
            m = z3.RealVal(str(spec.max_abs))

            s_rng = z3.Solver()
            s_rng.add(x >= -b, x <= b)
            s_rng.add(z3.Or(x / s > m, x / s < -m))
            if s_rng.check() == z3.sat:
                ce = s_rng.model()[x]
                errors.append(
                    f"Q1006: scaled value exceeds {spec.dtype} max_abs={spec.max_abs} (counterexample x={ce})."
                )

            s_acc = z3.Solver()
            k_val = z3.IntVal(block_k)
            acc = z3.Real("acc")
            s_acc.add(acc >= 0, acc <= b * z3.ToReal(k_val))
            s_acc.add(acc > z3.RealVal(str(f32_accum_limit)))
            if s_acc.check() == z3.sat:
                errors.append(
                    f"Q1007: F32 dot-product accumulator upper bound ({accum_peak:.3g}) exceeds limit {f32_accum_limit:.3g}."
                )
        except ImportError:
            if scaled_peak > spec.max_abs:
                errors.append(
                    f"Q1006: scaled peak {scaled_peak:.4g} exceeds {spec.dtype} max_abs={spec.max_abs}."
                )
            if accum_peak > f32_accum_limit:
                errors.append(
                    f"Q1007: F32 dot-product accumulator upper bound ({accum_peak:.3g}) exceeds limit {f32_accum_limit:.3g}."
                )

    return {
        "passed": len(errors) == 0,
        "dtype": spec.dtype,
        "target": tspec.id,
        "solver": solver_name,
        "input_bound": input_bound,
        "scale": scale,
        "scaled_peak": round(scaled_peak, 6) if math.isfinite(scaled_peak) else None,
        "max_abs": spec.max_abs,
        "block_k": block_k,
        "staging_bytes": staging_bytes,
        "shared_limit_bytes": tspec.static_shared_limit,
        "accum_upper_bound": round(accum_peak, 6) if math.isfinite(accum_peak) else None,
        "errors": errors,
    }
