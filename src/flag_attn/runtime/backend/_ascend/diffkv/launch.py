# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse compiled Ascend launch metadata for repeated DiffKV calls."""

import torch
import triton

try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait as _get_raw_stream
except ImportError:
    _get_raw_stream = None


_LAUNCHERS = {}


def cached_launch(fn, grid, values, constants, options=None):
    args = (*values, *constants)
    options = {} if options is None else options
    if _get_raw_stream is None:
        return fn[grid](*args, **options)
    try:
        runtime = triton.knobs.runtime
        hooks = (
            getattr(runtime.launch_enter_hook, "calls", None)
            or getattr(runtime.launch_exit_hook, "calls", None)
            or getattr(runtime, "debug", False)
        )
    except AttributeError:
        return fn[grid](*args, **options)
    if hooks:
        return fn[grid](*args, **options)

    device = values[0].device.index
    signature = tuple(
        (arg.dtype, arg.device, arg.data_ptr() & 15)
        if isinstance(arg, torch.Tensor) else arg
        for arg in args
    )
    key = (id(fn), device, grid, signature, tuple(sorted(options.items())))
    entry = _LAUNCHERS.get(key)
    if entry is None:
        kernel = fn[grid](*args, **options)
        if hasattr(kernel, "result"):
            kernel = kernel.result()
        try:
            entry = (kernel, kernel.run.launch, kernel.function, kernel.packed_metadata)
        except AttributeError:
            return kernel
        if len(_LAUNCHERS) >= 256:
            _LAUNCHERS.clear()
        _LAUNCHERS[key] = entry
        return kernel

    kernel, launch, function, packed = entry
    launch(
        grid[0], grid[1] if len(grid) > 1 else 1,
        grid[2] if len(grid) > 2 else 1,
        _get_raw_stream(device), function, packed, None, None, None, *args,
    )
    return kernel
