"""Host-side scheduling helpers shared by Parallax backward implementations."""

from contextlib import contextmanager, nullcontext

import torch


def supports_staged(q, window_size_left):
    """Check staged-kernel length, dtype, and launch-grid limits."""
    batch, time, heads, dim = q.shape
    if not 128 <= time <= 4096:
        return False
    if q.dtype != torch.bfloat16 or dim not in (64, 128):
        return False
    if dim == 64 and window_size_left >= 0:
        return False

    padded_time = 1 << (time - 1).bit_length()
    row_block = min(8, 8192 // padded_time)
    head_programs = batch * heads
    softmax_programs = head_programs * ((time + row_block - 1) // row_block)

    if dim == 64:
        tiles = (time + 127) // 128
        score_tiles = tiles * (tiles + 1) // 2
    elif window_size_left < 0:
        tiles = (time + 127) // 128
        score_tiles = tiles * (tiles + 1) // 2 * 2
    else:
        query_tiles = (time + 63) // 64
        key_tiles = (window_size_left + 64 + 128 - 2 + 127) // 128
        score_tiles = query_tiles * key_tiles

    # Bound softmax and score grids; this also limits the four BF16
    # intermediates to less than 4 GiB.
    return softmax_programs <= 65535 and score_tiles * head_programs <= 65535


@contextmanager
def backward_streams(device, concurrent=True):
    """Join independent derivatives before returning to the caller's stream."""
    if not concurrent or torch.npu.is_current_stream_capturing():
        yield nullcontext(), nullcontext()
        return

    current = torch.npu.current_stream(device)
    dqr = torch.npu.Stream(device=device)
    dkv = torch.npu.Stream(device=device)
    dqr.wait_stream(current)
    dkv.wait_stream(current)
    try:
        yield torch.npu.stream(dqr), torch.npu.stream(dkv)
    finally:
        current.wait_stream(dqr)
        current.wait_stream(dkv)


# Cache executable metadata only; every invocation receives current tensors.
import triton as _launch_triton

_LAUNCH_CACHE = {}
try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait as _launch_stream
except ImportError:
    _launch_stream = None


def _launch_cached(fn, grid, args, **options):
    """Reuse the standard compiled launcher with its complete specialization key."""
    if _launch_stream is None:
        return fn[grid](*args, **options)
    try:
        runtime = _launch_triton.knobs.runtime
        hooks = (getattr(runtime.launch_enter_hook, "calls", None)
                 or getattr(runtime.launch_exit_hook, "calls", None)
                 or getattr(runtime, "debug", False))
    except AttributeError:
        return fn[grid](*args, **options)
    if hooks or callable(grid):
        return fn[grid](*args, **options)
    device = args[0].device.index
    if torch.npu.current_device() != device:
        with torch.npu.device(device):
            return _launch_cached(fn, grid, args, **options)
    grid = tuple(grid)
    signature = tuple((a.dtype, a.data_ptr() & 15) if isinstance(a, torch.Tensor) else a
                      for a in args)
    key = (id(fn), device, grid, signature, tuple(sorted(options.items())))
    try:
        entry = _LAUNCH_CACHE.get(key)
    except TypeError:
        return fn[grid](*args, **options)
    if entry is None:
        kernel = fn[grid](*args, **options)
        if hasattr(kernel, "result"):
            kernel = kernel.result()
        try:
            entry = (kernel, kernel.run.launch, kernel.function, kernel.packed_metadata)
        except AttributeError:
            return kernel
        if len(_LAUNCH_CACHE) >= 256:
            _LAUNCH_CACHE.clear()
        _LAUNCH_CACHE[key] = entry
        return kernel
    kernel, launch, function, packed = entry
    return launch(grid[0], grid[1] if len(grid) > 1 else 1,
                  grid[2] if len(grid) > 2 else 1, _launch_stream(device),
                  function, packed, None, None, None, *args)
