# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse compiled Ascend launch metadata for repeated HY3 decode calls."""

import torch
import triton

try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait as _get_raw_stream
except ImportError:
    _get_raw_stream = None


_LAUNCHERS = {}
try:
    _RUNTIME_KNOBS = triton.knobs.runtime
    _ENTER_CALLS = _RUNTIME_KNOBS.launch_enter_hook.calls
    _EXIT_CALLS = _RUNTIME_KNOBS.launch_exit_hook.calls
    _HAS_FAST_HOOKS = True
except AttributeError:
    _RUNTIME_KNOBS = None
    _ENTER_CALLS = None
    _EXIT_CALLS = None
    _HAS_FAST_HOOKS = False


def cached_launch(fn, grid, values, constants, options=None, cache_key=None):
    options = {} if options is None else options
    if _get_raw_stream is None:
        return fn[grid](*values, *constants, **options)
    if _HAS_FAST_HOOKS:
        if _ENTER_CALLS or _EXIT_CALLS or _RUNTIME_KNOBS.debug:
            return fn[grid](*values, *constants, **options)
    else:
        return fn[grid](*values, *constants, **options)

    device = values[0].device.index
    if cache_key is not None:
        key = (id(fn), device, grid, cache_key)
    else:
        sig = []
        for arg in values:
            if isinstance(arg, torch.Tensor):
                sig.append((arg.dtype, arg.device, arg.data_ptr() & 15))
            else:
                sig.append(arg)
        opt_key = tuple(sorted(options.items())) if options else ()
        key = (id(fn), device, grid, tuple(sig), constants, opt_key)
    entry = _LAUNCHERS.get(key)
    if entry is None:
        args = (*values, *constants)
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
        grid[0],
        grid[1] if len(grid) > 1 else 1,
        grid[2] if len(grid) > 2 else 1,
        _get_raw_stream(device),
        function,
        packed,
        None,
        None,
        None,
        *values,
        *constants,
    )
    return kernel


def resolve_launcher(fn, grid, values, constants, options=None, cache_key=None):
    """Launch via cached_launch and return (launch, function, packed, device) or None."""
    cached_launch(fn, grid, values, constants, options, cache_key=cache_key)
    if _get_raw_stream is None or not _HAS_FAST_HOOKS or _ENTER_CALLS or _EXIT_CALLS or _RUNTIME_KNOBS.debug:
        return None
    device = values[0].device.index
    key = (id(fn), device, grid, cache_key) if cache_key is not None else None
    entry = _LAUNCHERS.get(key) if key is not None else None
    if entry is None:
        return None
    _, launch, function, packed = entry
    return (launch, function, packed, device)
