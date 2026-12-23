"""Tbench Zero: formally verified multi-vendor GPU kernel language & AI compute stack."""

from __future__ import annotations

__version__ = "0.5.0"
ZERO_VERIFY_SCHEMA = "zero.verify/0.1"
ZERO_ABI_SCHEMA = "zero.abi/0.1"

from .torch_ops import load_torch_op  # noqa: E402

__all__ = [
    "__version__",
    "ZERO_ABI_SCHEMA",
    "ZERO_VERIFY_SCHEMA",
    "load_torch_op",
]
