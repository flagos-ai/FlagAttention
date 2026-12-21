# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Guarded Ascend TLE execution path."""

import math
import os
import threading
import warnings

import torch

# Set before importing the package. "0" selects the original path.
_MODE = os.getenv("FLAG_ATTN_INKLING_TLE", "auto").lower()
_LOCK = threading.RLock()
_COMPILED = {}
_COMPILE_ERRORS = {}


def _launch_steps(runners, steps):
    for runner, (_, _, args, constants) in zip(runners, steps):
        runner(*args, *constants)


def _eligible(inputs, max_q, scale, causal, window, extent, splits):
    q, k, v, _, out, table, _, _ = inputs
    if (
        _MODE not in ("auto", "python")
        or causal is not True
        or type(splits) is not int
        or splits != 1
        or type(max_q) is not int
        or type(window) is not tuple
        or any(type(x) is not int for x in window)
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
        or len({id(x) for x in inputs}) != len(inputs)
    ):
        return False
    if (
        torch.npu.current_device() != q.device.index
        or not torch.npu.get_device_properties(q.device.index).name.startswith("Ascend910B")
    ):
        return False
    out_start = out.data_ptr()
    out_end = out_start + out.nbytes
    for x in inputs:
        if type(x) is not torch.Tensor:
            return False
        start = x.data_ptr()
        if (
            not x.is_contiguous()
            or not 0 < x.numel() < 2**31
            or x.is_neg()
            or x.is_conj()
            or start % 16
            or (torch.is_grad_enabled() and x.requires_grad)
        ):
            return False
        if x is not out and start < out_end and out_start < start + x.nbytes:
            return False
    return True


def try_launch(inputs, max_q, scale, causal, window, extent, splits):
    """Compile every stage before submitting any TLE kernel on this shape."""
    if not _eligible(inputs, max_q, scale, causal, window, extent, splits):
        return False
    q, k, _, _, _, table, _, _ = inputs
    key = (
        q.device.index,
        q.shape[0],
        q.shape[1],
        k.shape[2],
        q.shape[2],
        k.shape[1],
        table.shape[0],
        table.shape[1],
        max_q,
        extent,
        *window,
    )
    if key in _COMPILE_ERRORS:
        return False

    try:
        from triton.errors import TritonError

        from . import tle_plan
    except ImportError:
        return False
    if not tle_plan.in_tile_budget(q.shape[0], max_q, k.shape[1], *table.shape):
        return False
    steps = tle_plan.make(inputs, max_q, scale, window[0])
    if steps is None:
        return False
    if key not in _COMPILED:
        with _LOCK:
            if key not in _COMPILED:
                try:
                    runners = []
                    for kernel, grid, args, constants in steps:
                        compiled = kernel.warmup(
                            *args, *constants, grid=grid, num_warps=4, num_stages=1
                        )
                        if hasattr(compiled, "result"):
                            compiled = compiled.result()
                        grid3 = grid + (1,) * (3 - len(grid))
                        runners.append(compiled[grid3])
                except (TritonError, RuntimeError, OSError) as exc:
                    reason = f"{type(exc).__name__}: {str(exc)[-380:]}"
                    _COMPILE_ERRORS[key] = reason
                    warnings.warn(
                        f"Inkling TLE compilation unavailable, using the original path. {reason}",
                        stacklevel=2,
                    )
                    return False
                _COMPILED[key] = runners
    _launch_steps(_COMPILED[key], steps)
    return True
