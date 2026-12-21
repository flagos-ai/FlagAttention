# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Guarded Ascend TLE path with bounded graph reuse for stable buffers."""

import math
import os
import threading
import warnings
from collections import OrderedDict

import torch

# Set before importing the package. "0" selects the original path.
_MODE = os.getenv("FLAG_ATTN_INKLING_TLE", "auto").lower()
_LOCK = threading.RLock()
_COMPILED = {}
_COMPILE_ERRORS = {}
_GRAPH_SEEN = OrderedDict()
_GRAPHS = OrderedDict()
_GRAPH_ERRORS = OrderedDict()
_GRAPH_LIMIT = 8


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
        not hasattr(torch.npu, "is_current_stream_capturing")
        or torch.npu.current_device() != q.device.index
        or not torch.npu.get_device_properties(q.device.index).name.startswith("Ascend910B")
    ):
        return False
    for x in inputs:
        if (
            type(x) is not torch.Tensor
            or not x.is_contiguous()
            or not 0 < x.numel() < 2**31
            or x.is_neg()
            or x.is_conj()
            or x.data_ptr() % 16
            or (torch.is_grad_enabled() and x.requires_grad)
        ):
            return False
        if x is not out and x.data_ptr() < out.data_ptr() + out.nbytes and out.data_ptr() < x.data_ptr() + x.nbytes:
            return False
    return True


def try_launch(inputs, max_q, scale, causal, window, extent, splits, graph_allowed=False):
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

    capture = torch.npu.is_current_stream_capturing()
    graph_key = None
    if graph_allowed and not capture and hasattr(torch.npu, "NPUGraph"):
        stream = torch.npu.current_stream()
        graph_key = (
            key,
            scale,
            stream.npu_stream,
            tuple((x.data_ptr(), tuple(x.shape), tuple(x.stride())) for x in inputs),
        )
        with _LOCK:
            entry = _GRAPHS.get(graph_key)
            if entry is not None:
                _GRAPHS.move_to_end(graph_key)
                entry[0].replay()
                return True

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
    if graph_key is not None and graph_key not in _GRAPH_ERRORS:
        with _LOCK:
            if graph_key in _GRAPH_SEEN:
                try:
                    graph = torch.npu.NPUGraph()
                    torch.npu.synchronize()
                    with torch.npu.stream(torch.npu.Stream()):
                        graph.capture_begin()
                        _launch_steps(_COMPILED[key], steps)
                        graph.capture_end()
                    torch.npu.synchronize()
                except (RuntimeError, OSError) as exc:
                    _GRAPH_ERRORS[graph_key] = str(exc)
                    if len(_GRAPH_ERRORS) > _GRAPH_LIMIT:
                        _GRAPH_ERRORS.popitem(last=False)
                else:
                    # Keep captured tensor addresses and temporary buffers alive.
                    _GRAPHS[graph_key] = (graph, inputs, steps)
                    _GRAPHS.move_to_end(graph_key)
                    if len(_GRAPHS) > _GRAPH_LIMIT:
                        _GRAPHS.popitem(last=False)
                    graph.replay()
                    return True
            _GRAPH_SEEN[graph_key] = None
            _GRAPH_SEEN.move_to_end(graph_key)
            if len(_GRAPH_SEEN) > _GRAPH_LIMIT:
                _GRAPH_SEEN.popitem(last=False)
    _launch_steps(_COMPILED[key], steps)
    return True
