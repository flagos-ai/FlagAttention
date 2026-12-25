# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""SageAttention output normalization and optional 910B TLE support."""

import hashlib
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from .._tle import _ascendc_include_dirs


@triton.jit
def normalize_output(value, norm, FP16: tl.constexpr):
    result = value / norm[:, None]
    if FP16:
        # Rounded FP16 weights can push a finite weighted average just beyond FP16 range.
        result = tl.where(tl.abs(result) < float("inf"), tl.clamp(result, -65504.0, 65504.0), result)
    return result


@cache
def include_dirs():
    try:
        from triton.backends.ascend import compiler
        from triton.experimental.tle.language.raw import call
        from triton.experimental.tle.raw.cann.runtime import _find_ccec, _find_llvm_link
        from triton.experimental.tle.raw.runtime import registry
        from triton.runtime.jit import JITFunction
    except ImportError:
        return []
    if not (
        "cann" in registry
        and callable(call)
        and hasattr(JITFunction, "_do_compile")
        and hasattr(compiler, "_parse_linalg_metadata")
    ):
        return []

    try:
        _find_llvm_link(_find_ccec())
    except (RuntimeError, OSError):
        return []
    return _ascendc_include_dirs()


def source_key(filename):
    # Include the AscendC source in the Triton specialization key.
    return int.from_bytes(hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).digest()[:7], "big")


def device_properties(device):
    if device.type != "npu":
        return None
    props = torch.npu.get_device_properties(device)
    if not getattr(props, "name", "").startswith("Ascend910B"):
        return None
    cubes = getattr(props, "cube_core_num", 0)
    if cubes <= 0 or getattr(props, "vector_core_num", 0) != 2 * cubes:
        return None
    return props if include_dirs() else None
