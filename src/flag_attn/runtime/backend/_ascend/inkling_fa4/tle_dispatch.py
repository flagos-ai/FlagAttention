# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Guarded Ascend TLE execution path."""

import math
import os
import warnings
from functools import lru_cache

import torch
from triton.errors import TritonError

from . import tle_plan

# Set before importing the package. "0" selects the original path.
_MODE = os.getenv("FLAG_ATTN_INKLING_TLE", "auto").lower()


@lru_cache(maxsize=None)
def _is_910b(device_index: int) -> bool:
    return torch.npu.get_device_name(device_index).startswith("Ascend910B")


def _eligible(inputs, max_q, scale, causal, window, extent, splits):
    q, k, v, rel, out, table, lengths, cu = inputs
    if (
        _MODE not in ("auto", "python")
        or causal is not True
        or type(splits) is not int
        or splits != 1
        or type(max_q) is not int
        or type(window) is not tuple
        or len(window) != 2
        or type(window[0]) is not int
        or type(window[1]) is not int
        or type(extent) is not int
        or type(scale) is not float
        or not math.isfinite(scale)
        or abs(scale) > 3.402823466e38
    ):
        return False
    if (
        q.dtype != torch.bfloat16
        or k.shape != v.shape
        or q.shape[2] not in (32, 64, 128)
        or k.shape[1] != 16
        or not table.shape[1]
    ):
        return False
    dev_idx = q.device.index
    if not _is_910b(dev_idx):
        return False
    # DSA copies into the final output require alignment.
    if out.data_ptr() % 16:
        return False
    if not (
        q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and rel.is_contiguous()
        and out.is_contiguous()
        and table.is_contiguous()
        and lengths.is_contiguous()
        and cu.is_contiguous()
    ):
        return False
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        return False
    return True


def try_launch(inputs, max_q, scale, causal, window, extent, splits, prechecked=False):
    """Launch TLE stages without retaining compiled Python runners."""
    if prechecked:
        q, k, v, rel, out, table, _, _ = inputs
        if (
            _MODE not in ("auto", "python")
            or causal is not True
            or splits != 1
            or type(scale) is not float
            or not math.isfinite(scale)
            or abs(scale) > 3.402823466e38
            or q.dtype != torch.bfloat16
            or k.shape != v.shape
            or q.shape[2] not in (32, 64, 128)
            or k.shape[1] != 16
            or not table.shape[1]
            or not _is_910b(q.device.index)
            or (out.data_ptr() & 15)
            or not (
                q.is_contiguous()
                and k.is_contiguous()
                and v.is_contiguous()
                and rel.is_contiguous()
                and out.is_contiguous()
                and table.is_contiguous()
            )
            or (
                torch.is_grad_enabled()
                and (q.requires_grad or k.requires_grad or v.requires_grad or rel.requires_grad or out.requires_grad)
            )
        ):
            return False
    elif not _eligible(inputs, max_q, scale, causal, window, extent, splits):
        return False
    q, k, _, _, _, table, _, _ = inputs
    if max_q == 1:
        try:
            return tle_plan.launch_decode(inputs, scale, window[0])
        except (TritonError, RuntimeError, OSError) as exc:
            reason = f"{type(exc).__name__}: {str(exc)[-380:]}"
            warnings.warn(
                f"Inkling TLE compilation unavailable, using the original path. {reason}",
                stacklevel=2,
            )
            return False
    if not tle_plan.in_tile_budget(q.shape[0], max_q, k.shape[1], *table.shape):
        return False
    steps = tle_plan.make(inputs, max_q, scale, window[0])
    if steps is None:
        return False
    try:
        for kernel, grid, args, constants in steps:
            kernel[grid](*args, *constants, num_warps=4, num_stages=1)
    except (TritonError, RuntimeError, OSError) as exc:
        reason = f"{type(exc).__name__}: {str(exc)[-380:]}"
        warnings.warn(
            f"Inkling TLE compilation unavailable, using the original path. {reason}",
            stacklevel=2,
        )
        return False
    return True
