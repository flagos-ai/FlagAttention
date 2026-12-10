# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend Triton implementation of fused Attention Residuals.

triton-ascend has no tuple-of-tensor kernel arguments, so the residual sources
stay separate tensors: a small int64 table of their base addresses is cast back
to pointers in the kernel (a single source is read directly). The single-row
kernel rotates two residual buffers to overlap the next source's load with the
current arithmetic and folds the trailing RMSNorm into the softmax denominator.
Wide row counts use the row-batched score and mixture kernels below, with
separate passes for better memory access.
"""

from __future__ import annotations

import ctypes as _native_ctypes
import hashlib as _native_hashlib
import json as _native_json
import math as _native_math
import os as _native_os
import shutil as _native_shutil
import subprocess as _native_subprocess
import tempfile as _native_tempfile
import threading as _native_threading
from collections.abc import Sequence
from pathlib import Path as _NativePath

import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language as tle_language
import triton.language as tl

try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait as _raw_stream
except ImportError:
    _raw_stream = None

try:
    from torch_npu._C import _npu_getCurrentRawStream as _sync_raw_stream
except ImportError:
    _sync_raw_stream = None

_INT32_MAX = 2**31 - 1

# Two passes trade another launch and source read for larger vector tiles;
# smaller row counts stay on the single-pass kernel.
_TWO_PASS_MIN_ROWS = 1024

_BD_CACHE: dict = {}

# Reuse immutable address tables only on their allocation stream. On eviction,
# the allocator then keeps the table alive until that stream's reads finish;
# callers never need to manage the lifetime of this internal tensor.
_PTR_TABLE_CACHE: dict = {}
_MAX_PTR_TABLES = 64


def _flat_rows(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    """Return a ``(rows, hidden)`` view without copying when already in layout."""
    if tensor.ndim == 2 and tensor.is_contiguous():
        return tensor
    return tensor.reshape(-1, hidden).contiguous()


def _flat_1d(tensor: torch.Tensor) -> torch.Tensor:
    """Return a flat contiguous view without copying when already in layout."""
    if tensor.ndim == 1 and tensor.is_contiguous():
        return tensor
    return tensor.reshape(-1).contiguous()


def _residual_ptr_table(flat_residuals: Sequence[torch.Tensor]) -> torch.Tensor:
    ptrs = tuple(residual.data_ptr() for residual in flat_residuals)
    device = flat_residuals[0].device
    stream_key = (_raw_stream(device.index) if _raw_stream is not None
                  else torch.npu.current_stream(device).npu_stream)
    key = (device, stream_key, ptrs)
    table = _PTR_TABLE_CACHE.get(key)
    if table is None:
        table = torch.tensor(list(ptrs), dtype=torch.int64, device=device)
        if len(_PTR_TABLE_CACHE) >= _MAX_PTR_TABLES:
            _PTR_TABLE_CACHE.clear()
        _PTR_TABLE_CACHE[key] = table
    return table


_PLANS: dict = {}


_LAUNCHERS: dict = {}


def _cached_launch(fn, grid, values, constants):
    """Reuse compiled launch metadata, never tensor values or computed output.

    Dtypes, scalar specializations, pointer alignment and device remain in the
    key. Profiling/debug hooks and unsupported launchers use Triton's path.
    """
    args = (*values, *constants)
    if _raw_stream is None:
        return fn[grid](*args)
    try:
        runtime = triton.knobs.runtime
        hooks = (getattr(runtime.launch_enter_hook, "calls", None)
                 or getattr(runtime.launch_exit_hook, "calls", None)
                 or getattr(runtime, "debug", False))
    except AttributeError:
        return fn[grid](*args)
    if hooks:
        return fn[grid](*args)
    device = values[0].device.index
    signature = tuple((a.dtype, a.data_ptr() & 15) if isinstance(a, torch.Tensor) else a
                      for a in args)
    key = (id(fn), device, grid, signature)
    entry = _LAUNCHERS.get(key)
    if entry is None:
        kernel = fn[grid](*args)
        if hasattr(kernel, "result"):
            kernel = kernel.result()
        try:
            entry = (kernel.run.launch, kernel.function, kernel.packed_metadata)
        except AttributeError:
            return kernel
        if len(_LAUNCHERS) >= 256:
            _LAUNCHERS.clear()
        _LAUNCHERS[key] = entry
        return kernel
    launch, function, packed = entry
    launch(grid[0], grid[1] if len(grid) > 1 else 1,
           grid[2] if len(grid) > 2 else 1, _raw_stream(device),
           function, packed, None, None, None, *args)


@triton.jit
def _score_kernel(
    query,
    residual0,
    residual_ptrs,
    rms_weight,
    logit,
    N,
    D: tl.constexpr,
    BR: tl.constexpr,
    BDB: tl.constexpr,
    eps: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    groups = tl.cdiv(N, BR)
    source = pid // groups
    rows = (pid % groups) * BR + tl.arange(0, BR)
    blocks = tl.arange(0, BDB)
    residual_ptr = tl.cast(tl.load(residual_ptrs + source), residual0.dtype)
    # Two [BR, BDB] tiles accumulate the products over the whole row and are
    # reduced once per source; reducing per block instead costs one extra
    # full-width op per block.
    acc_square = tl.zeros([BR, BDB], tl.float32)
    acc_dot = tl.zeros([BR, BDB], tl.float32)
    for block in tl.range(0, D // BDB, num_stages=2):
        cols = block * BDB + blocks
        query_values = tl.load(query + cols).to(tl.float32)
        weight_values = tl.load(rms_weight + cols).to(tl.float32)
        query_weight = query_values * weight_values
        offsets = rows[:, None] * D + cols[None, :]
        if EVEN:
            residual_values = tle_language.load(residual_ptr + offsets, is_async=True)
        else:
            residual_values = tle_language.load(
                residual_ptr + offsets, mask=rows[:, None] < N, other=0.0, is_async=True
            )
        residual_values = residual_values.to(tl.float32)
        acc_square = tl.fma(residual_values, residual_values, acc_square)
        acc_dot = tl.fma(residual_values, query_weight[None, :], acc_dot)
    source_logit = tl.sum(acc_dot, axis=1) * tl.rsqrt(tl.sum(acc_square, axis=1) / D + eps)
    if EVEN:
        tl.store(logit + source * N + rows, source_logit)
    else:
        tl.store(logit + source * N + rows, source_logit, mask=rows < N)


@triton.jit
def _mix_kernel(
    residual0,
    residual_ptrs,
    logit,
    lse,
    output_rms_weight,
    output,
    N,
    L: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
    BDB: tl.constexpr,
    TB: tl.constexpr,
    scale: tl.constexpr,
    eps: tl.constexpr,
    HAS_ONORM: tl.constexpr,
    LP: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    blocks = tl.arange(0, BDB)
    sources = tl.arange(0, LP)
    logits = tl.load(logit + sources[:, None] * N + rows[None, :],
                     (sources[:, None] < L) & (rows[None, :] < N), other=0.0)
    scores = tl.where(sources[:, None] < L, logits * scale, -float("inf"))
    maximum = tl.max(scores, axis=0)
    p = tl.exp(scores - maximum[None, :])
    p /= tl.sum(p, axis=0)[None, :]
    # The weights are the normalised softmax, so the mixture needs no further
    # division and the fused RMSNorm reduces to rsqrt(mean(out^2) + eps).
    squared_norm = tl.zeros([BR], tl.float32)
    for block in tl.range(0, D // BDB, num_stages=2):
        cols = block * BDB + blocks
        accumulator = tl.zeros([BR, BDB], tl.float32)
        for source in tl.range(0, L, num_stages=2):
            probability = tl.gather(p, tl.full((1, BR), source, tl.int32), axis=0).reshape((BR,))
            residual_ptr = tl.cast(tl.load(residual_ptrs + source), residual0.dtype)
            offsets = rows[:, None] * D + cols[None, :]
            if EVEN:
                residual_values = tle_language.load(residual_ptr + offsets, is_async=True)
            else:
                residual_values = tle_language.load(
                    residual_ptr + offsets, mask=rows[:, None] < N, other=0.0, is_async=True
                )
            accumulator = tl.fma(probability[:, None], residual_values.to(tl.float32), accumulator)
        output_offsets = rows[:, None] * D + cols[None, :]
        if HAS_ONORM:
            squared_norm += tl.sum(accumulator * accumulator, axis=1)
        if EVEN:
            tl.store(output + output_offsets, accumulator.to(output.dtype.element_ty))
        else:
            tl.store(
                output + output_offsets,
                accumulator.to(output.dtype.element_ty),
                mask=rows[:, None] < N,
            )

    if HAS_ONORM:
        # Reuse the stored mixture rather than allocating a separate scratch.
        row_scale = tl.rsqrt(squared_norm / D + eps)
        tail = tl.arange(0, TB)
        for block in tl.range(0, D // TB):
            cols = block * TB + tail
            output_values = tl.load(output_rms_weight + cols).to(tl.float32)
            offsets = rows[:, None] * D + cols[None, :]
            if EVEN:
                accumulated = tl.load(output + offsets).to(tl.float32)
            else:
                accumulated = tl.load(
                    output + offsets, mask=rows[:, None] < N, other=0.0
                ).to(tl.float32)
            normalized = accumulated * row_scale[:, None] * output_values[None, :]
            if EVEN:
                tl.store(output + offsets, normalized.to(output.dtype.element_ty))
            else:
                tl.store(
                    output + offsets,
                    normalized.to(output.dtype.element_ty),
                    mask=rows[:, None] < N,
                )


def _power_of_two_divisor(hidden_size: int) -> int:
    """Largest power of two dividing ``hidden_size`` (block widths must divide it)."""
    return hidden_size & -hidden_size


def _two_pass_plan(hidden_size: int, num_rows: int, num_sources: int, has_onorm: bool) -> dict | None:
    """Pick the row batches and block widths for one shape."""
    key = (hidden_size, num_rows, num_sources, has_onorm)
    cached = _PLANS.get(key)
    if cached is not None:
        return cached

    lowbit = _power_of_two_divisor(hidden_size)
    if lowbit < 128 or not 2 <= num_sources <= 16:
        # A single source has no softmax to batch over, and hidden sizes without
        # a large power-of-two divisor leave the DMA too little to stream.
        return None

    # Pass 1 reduces once per source, after the column-block loop, and keeps
    # two [BR, BDB] fp32 accumulators plus one residual tile live.  A 128-wide
    # block keeps that footprint under the UB budget with 32 rows per program.
    row_batch = 32
    block_b = min(128, lowbit)
    config = dict(
        L=num_sources,
        D=hidden_size,
        BR1=row_batch,
        BDB1=block_b,
        EVEN1=num_rows % row_batch == 0,
        # Pass 2 needs an accumulator and a source tile live; BR=8/BDB=1024
        # leaves the tail room.
        BR2=8,
        BDB2=min(1024, lowbit),
        EVEN2=num_rows % 8 == 0,
        TB=min(1024, lowbit),
        LP=1 << (num_sources - 1).bit_length(),
    )
    if len(_PLANS) > 64:
        _PLANS.clear()
    _PLANS[key] = config
    return config


def _launch_two_pass(values, config, *, eps: float, scale: float, has_onorm: bool, residuals_aligned: bool = False) -> None:
    """Launch both passes with the standard Triton launch interface.

    ``values`` contains query, residual0, residual_ptrs, rms_weight,
    output_rms_weight, output, logit, lse, and num_rows.
    """
    num_rows = values[8]
    score_values = [values[i] for i in (0, 1, 2, 3, 6, 8)]
    mix_values = [values[i] for i in (1, 2, 6, 7, 4, 5, 8)]
    if not _launch_native_score(values, config, eps, residuals_aligned):
        _cached_launch(_score_kernel, (config["L"] * triton.cdiv(num_rows, config["BR1"]),),
                      score_values, (config["D"], config["BR1"], config["BDB1"], eps, config["EVEN1"]))
    _cached_launch(_mix_kernel, (triton.cdiv(num_rows, config["BR2"]),), mix_values,
                  (config["L"], config["D"], config["BR2"], config["BDB2"], config["TB"],
                   scale, eps, has_onorm, config["LP"], config["EVEN2"]))





_NATIVE_SCORE_ROWS = 64
_NATIVE_SCORE_COLS = 128
_NATIVE_SCORE_SCRATCH = 512

# Standalone native score launch support. No installed package is modified.

_NATIVE_SCORE_CACHE: dict = {}
_NATIVE_SCORE_FAILURES: dict = {}
_NATIVE_SCORE_LOCK = _native_threading.RLock()
_NATIVE_ENV = None

class _NativeScoreArgs(_native_ctypes.Structure):
    _fields_ = [("query", _native_ctypes.c_uint64), ("weight", _native_ctypes.c_uint64),
                ("pointers", _native_ctypes.c_uint64), ("logits", _native_ctypes.c_uint64),
                ("rows", _native_ctypes.c_int32), ("sources", _native_ctypes.c_int32),
                ("eps", _native_ctypes.c_float)]

def _native_environment():
    global _NATIVE_ENV
    if _NATIVE_ENV is False:
        return None
    if _NATIVE_ENV is not None:
        return _NATIVE_ENV
    from triton.backends.ascend import driver as native_driver
    loader = _NativePath(native_driver.__file__).with_name("npu_utils.cpp").read_text()
    from triton.backends.ascend import utils as native_utils
    get_cann_version = getattr(native_utils, "get_cann_version", None)
    cann_version = get_cann_version() if get_cann_version is not None else None
    executable = _native_shutil.which("ccec")
    if executable is None:
        _NATIVE_ENV = False
        return None
    compiler = _NativePath(executable).resolve()
    root = compiler.parents[3]
    include = next((p for p in (root / "aarch64-linux/tikcpp/tikcfw",
                               root / "tikcpp/tikcfw", root / "include/ascendc")
                    if (p / "kernel_operator.h").is_file()), None)
    if include is None:
        _NATIVE_ENV = False
        return None
    version = _native_subprocess.run([str(compiler), "--version"], capture_output=True,
                                     text=True, check=True, timeout=30).stdout
    if cann_version is not None and cann_version >= (9, 1, 0):
        if "aclrtBinaryLoadFromData" not in loader:
            _NATIVE_ENV = False
            return None
        library = _native_ctypes.CDLL("libascendcl.so")
        acl_launch = library.aclrtLaunchKernelWithHostArgs
        acl_launch.argtypes = [_native_ctypes.c_void_p, _native_ctypes.c_uint32,
                               _native_ctypes.c_void_p, _native_ctypes.c_void_p,
                               _native_ctypes.c_void_p, _native_ctypes.c_size_t,
                               _native_ctypes.c_void_p, _native_ctypes.c_size_t]
        acl_launch.restype = _native_ctypes.c_int

        def launch(function, blocks, args, size, unused, stream):
            return acl_launch(function, blocks, stream, None, args, size, None, 0)
    else:
        if "rtDevBinaryRegister" not in loader or "aclrtBinaryLoadFromData" in loader:
            _NATIVE_ENV = False
            return None
        library = _native_ctypes.CDLL("libruntime.so")
        launch = library.rtKernelLaunch
        launch.argtypes = [_native_ctypes.c_void_p, _native_ctypes.c_uint32,
                           _native_ctypes.c_void_p, _native_ctypes.c_uint32,
                           _native_ctypes.c_void_p, _native_ctypes.c_void_p]
        launch.restype = _native_ctypes.c_int
    _NATIVE_ENV = dict(compiler=str(compiler), include=include, version=version,
                       loader_hash=_native_hashlib.sha256(loader.encode()).hexdigest(),
                       header_stamp=(include / "kernel_operator.h").stat().st_mtime_ns,
                       library=library, launch=launch)
    return _NATIVE_ENV

def _get_native_score(hidden, dtype, device):
    key = (hidden, dtype, device)
    with _NATIVE_SCORE_LOCK:
        if key in _NATIVE_SCORE_CACHE:
            return _NATIVE_SCORE_CACHE[key]
        try:
            env = _native_environment()
            target = triton.runtime.driver.active.get_current_target()
            if env is None or not str(target.arch).startswith("Ascend910B"):
                _NATIVE_SCORE_CACHE[key] = None
                return None
            utils = triton.runtime.driver.active.utils
            cores = int(utils.get_device_properties(device)["num_vectorcore"])
            if cores <= 0:
                raise RuntimeError("No vector-core count reported")
            flags = ["-O2", "--cce-auto-sync=off", "-x", "cce", "--cce-aicore-only",
                     "--cce-aicore-arch=dav-c220-vec", "-std=c++17", f"-DHD={hidden}"]
            if dtype == torch.float16:
                flags.append("-DINPUT_HALF=1")
            for path in (env["include"], env["include"] / "interface", env["include"] / "impl"):
                flags += ["-I", str(path)]
            source_path = _NativePath(__file__).with_name("native_score.cpp")
            source_text = source_path.read_text()
            payload = _native_json.dumps([source_text, env["compiler"], env["version"],
                                          env["header_stamp"], env["loader_hash"], flags])
            digest = _native_hashlib.sha256(payload.encode()).hexdigest()
            cache = _NativePath(_native_os.environ.get("TRITON_CACHE_DIR",
                                str(_NativePath.home() / ".triton/cache"))) / "attnres_native" / digest
            cache.mkdir(parents=True, exist_ok=True)
            binary_path = cache / "kernel.o"
            if not binary_path.is_file():
                with _native_tempfile.TemporaryDirectory(dir=cache) as temporary:
                    object_path = _NativePath(temporary) / "kernel.o"
                    build = _native_subprocess.run([env["compiler"], *flags, str(source_path),
                                                    "-c", "-o", str(object_path)],
                                                   capture_output=True, text=True, timeout=180)
                    if build.returncode or not object_path.is_file():
                        raise RuntimeError("Native score compilation failed: " + build.stderr)
                    if not object_path.read_bytes().startswith(b"\x7fELF"):
                        raise RuntimeError("Native score compiler did not emit ELF")
                    _native_os.replace(object_path, binary_path)
                    (cache / "kernel.cpp").write_text(source_text)
            binary = binary_path.read_bytes()
            loaded = utils.load_binary("native_attnres_score", binary, 0, device, "aiv")
            if not loaded[0] or not loaded[1]:
                raise RuntimeError("Native score binary registration failed")
            record = dict(module=loaded[0], function=loaded[1], binary=binary,
                          launch=env["launch"], cores=cores, path=str(binary_path))
            _NATIVE_SCORE_CACHE[key] = record
            return record
        except (OSError, RuntimeError, ValueError, KeyError, AttributeError,
                _native_subprocess.SubprocessError) as error:
            _NATIVE_SCORE_FAILURES[key] = str(error)
            _NATIVE_SCORE_CACHE[key] = None
            return None

def _native_score_on_device(values, config, eps):
    device = values[0].device.index
    record = _get_native_score(config["D"], values[0].dtype, device)
    if record is None:
        return False
    args = _NativeScoreArgs(values[0].data_ptr(), values[3].data_ptr(),
                            values[2].data_ptr(), values[6].data_ptr(),
                            values[8], config["L"], eps)
    # Public stream access submits pending Torch work before the raw launch.
    stream = torch.npu.current_stream(device).npu_stream
    blocks = min(record["cores"], config["L"] * (values[8] // _NATIVE_SCORE_ROWS))
    status = record["launch"](record["function"], blocks, _native_ctypes.byref(args),
                               _native_ctypes.sizeof(args), None, stream)
    if status:
        raise RuntimeError(f"Native AttnRes score launch failed: {status}")
    return True

def _launch_native_score(values, config, eps, residuals_aligned):
    hidden = config["D"]
    if not residuals_aligned or values[8] % _NATIVE_SCORE_ROWS or hidden % _NATIVE_SCORE_COLS:
        return False
    # Account for the four fp32 tiles, two bf16/fp16 staging tiles, query cache,
    # reduction workspace, row scalars and the output queue.
    required = 20 * _NATIVE_SCORE_ROWS * _NATIVE_SCORE_COLS + 4 * hidden
    required += 4 * _NATIVE_SCORE_SCRATCH + 12 * _NATIVE_SCORE_ROWS
    if required > 192 * 1024 or not isinstance(eps, (float, int)):
        return False
    if not _native_math.isfinite(eps) or not 1.1754943508222875e-38 <= eps <= 3.4028234663852886e38:
        return False
    if any(values[i].data_ptr() & 31 for i in (0, 2, 3, 6)):
        return False
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    if runtime is not None and (getattr(runtime, "debug", False)
            or getattr(getattr(runtime, "launch_enter_hook", None), "calls", None)
            or getattr(getattr(runtime, "launch_exit_hook", None), "calls", None)):
        return False
    device = values[0].device.index
    if torch.npu.current_device() != device:
        with torch.npu.device(device):
            return _native_score_on_device(values, config, eps)
    return _native_score_on_device(values, config, eps)


_NATIVE_CACHED_CACHE: dict = {}
_NATIVE_CACHED_FAILURES: dict = {}
_NATIVE_CACHED_LOCK = _native_threading.RLock()


class _NativeCachedArgs(_native_ctypes.Structure):
    _fields_ = [(name, _native_ctypes.c_uint64) for name in
                ("query", "weight", "pointers", "output_weight", "output", "logits")]
    _fields_ += [("rows", _native_ctypes.c_int32), ("sources", _native_ctypes.c_int32),
                 ("eps", _native_ctypes.c_float), ("scale", _native_ctypes.c_float),
                 ("want_logits", _native_ctypes.c_int32)]


def _get_native_cached(hidden: int, sources: int, has_onorm: bool, dtype, device: int):
    key = (hidden, sources, has_onorm, dtype, device)
    with _NATIVE_CACHED_LOCK:
        if key in _NATIVE_CACHED_CACHE:
            return _NATIVE_CACHED_CACHE[key]
        try:
            env = _native_environment()
            target = triton.runtime.driver.active.get_current_target()
            if env is None or not str(target.arch).startswith("Ascend910B"):
                _NATIVE_CACHED_CACHE[key] = None
                return None
            utils = triton.runtime.driver.active.utils
            cores = int(utils.get_device_properties(device)["num_vectorcore"])
            if cores <= 0:
                raise RuntimeError("No vector-core count reported")
            flags = ["-O2", "--cce-auto-sync=off", "-x", "cce", "--cce-aicore-only",
                     "--cce-aicore-arch=dav-c220-vec", "-std=c++17", f"-DHD={hidden}",
                     f"-DSOURCES={sources}", f"-DHAS_NORM={int(has_onorm)}",
                     f"-DKEEP_QUERY={int(sources < 9)}"]
            if dtype == torch.float16:
                flags.append("-DINPUT_HALF=1")
            for path in (env["include"], env["include"] / "interface", env["include"] / "impl"):
                flags += ["-I", str(path)]
            source_path = _NativePath(__file__).with_name("native_cached.cpp")
            source_text = source_path.read_text()
            payload = _native_json.dumps([source_text, env["compiler"], env["version"],
                                          env["header_stamp"], env["loader_hash"], flags])
            digest = _native_hashlib.sha256(payload.encode()).hexdigest()
            cache = _NativePath(_native_os.environ.get("TRITON_CACHE_DIR",
                                str(_NativePath.home() / ".triton/cache"))) / "attnres_cached" / digest
            cache.mkdir(parents=True, exist_ok=True)
            binary_path = cache / "kernel.o"
            if not binary_path.is_file():
                with _native_tempfile.TemporaryDirectory(dir=cache) as temporary:
                    object_path = _NativePath(temporary) / "kernel.o"
                    build = _native_subprocess.run([env["compiler"], *flags, str(source_path),
                                                    "-c", "-o", str(object_path)],
                                                   capture_output=True, text=True, timeout=180)
                    if build.returncode or not object_path.is_file():
                        raise RuntimeError("Native cached compilation failed: " + build.stderr)
                    if not object_path.read_bytes().startswith(b"\x7fELF"):
                        raise RuntimeError("Native cached compiler did not emit ELF")
                    _native_os.replace(object_path, binary_path)
                    (cache / "kernel.cpp").write_text(source_text)
            binary = binary_path.read_bytes()
            loaded = utils.load_binary("native_attnres_cached", binary, 0, device, "aiv")
            if not loaded[0] or not loaded[1]:
                raise RuntimeError("Native cached binary registration failed")
            record = dict(module=loaded[0], function=loaded[1], binary=binary,
                          launch=env["launch"], cores=cores, path=str(binary_path))
            _NATIVE_CACHED_CACHE[key] = record
            return record
        except (OSError, RuntimeError, ValueError, KeyError, AttributeError,
                _native_subprocess.SubprocessError) as error:
            _NATIVE_CACHED_FAILURES[key] = str(error)
            _NATIVE_CACHED_CACHE[key] = None
            return None


def _launch_native_cached(query, weight, pointers, output_weight, output,
                          rows: int, sources: int, hidden: int, eps: float,
                          scale: float, aligned: bool) -> bool:
    has_onorm = output_weight is not None
    supported_shape = ((sources == 2 and rows == 1)
                       or (sources == 5 and rows in (128, 1024))
                       or (sources == 9 and rows == 128))
    if (not supported_shape
            or hidden != 7168 or query.dtype != torch.bfloat16
            or not aligned or not _native_math.isfinite(eps)
            or not _native_math.isfinite(scale)):
        return False
    if any(t.data_ptr() & 31 for t in (query, weight, pointers, output)):
        return False
    if has_onorm and output_weight.data_ptr() & 31:
        return False
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    if runtime is not None and (getattr(runtime, "debug", False)
            or getattr(getattr(runtime, "launch_enter_hook", None), "calls", None)
            or getattr(getattr(runtime, "launch_exit_hook", None), "calls", None)):
        return False
    device = query.device.index
    def submit():
        record = _get_native_cached(hidden, sources, has_onorm, query.dtype, device)
        if record is None:
            return False
        args = _NativeCachedArgs(query.data_ptr(), weight.data_ptr(), pointers.data_ptr(),
                                 output_weight.data_ptr() if has_onorm else 0,
                                 output.data_ptr(), 0, rows, sources, eps, scale, 0)
        stream = (_sync_raw_stream(device) if _sync_raw_stream is not None
                  else torch.npu.current_stream(device).npu_stream)
        status = record["launch"](record["function"], min(record["cores"], rows),
                                   _native_ctypes.byref(args), _native_ctypes.sizeof(args),
                                   None, stream)
        if status:
            raise RuntimeError(f"Native cached AttnRes launch failed: {status}")
        return True
    if torch.npu.current_device() != device:
        with torch.npu.device(device):
            return submit()
    return submit()


@triton.jit
def _fused_attnres_fwd_kernel(
    query,
    residual0,
    residual_ptrs,
    rms_weight,
    output_rms_weight,
    output,
    logit,
    lse,
    N,
    L: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    eps: tl.constexpr,
    scale: tl.constexpr,
    HAS_ONORM: tl.constexpr,
    RETURN_WEIGHTS: tl.constexpr,
    SINGLE: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    row = tl.program_id(0)
    offsets_d = tl.arange(0, BD)
    mask_d = offsets_d < D

    query_values = tl.load(query + offsets_d, mask=mask_d, other=0.0).to(tl.float32)
    weight_values = tl.load(rms_weight + offsets_d, mask=mask_d, other=0.0).to(tl.float32)
    query_weight = query_values * weight_values

    running_max = tl.full([], -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros([], dtype=tl.float32)
    output_values = tl.zeros([BD], dtype=tl.float32)

    if PREFETCH:
        # Rotating double buffer: the load of source s + 1 is issued before the
        # arithmetic of source s, so its DMA overlaps the fp32 vector pipeline
        # instead of serialising with it.
        next_ptr = tl.cast(tl.load(residual_ptrs), residual0.dtype)
        next_values = tl.load(next_ptr + row * D + offsets_d, mask=mask_d, other=0.0)

    for source in tl.range(0, L):
        if PREFETCH:
            residual_values = next_values.to(tl.float32)
            if source + 1 < L:
                # ``residual0`` only supplies the element pointer type; every
                # source is a separate tensor indexed through the host-built
                # address table.
                next_ptr = tl.cast(tl.load(residual_ptrs + source + 1), residual0.dtype)
                next_values = tl.load(
                    next_ptr + row * D + offsets_d, mask=mask_d, other=0.0
                )
        elif SINGLE:
            # One source: read it directly, so no address table is needed.
            residual_values = tl.load(
                residual0 + row * D + offsets_d, mask=mask_d, other=0.0
            ).to(tl.float32)
        else:
            residual_ptr = tl.cast(tl.load(residual_ptrs + source), residual0.dtype)
            residual_values = tl.load(
                residual_ptr + row * D + offsets_d, mask=mask_d, other=0.0
            ).to(tl.float32)

        rstd = tl.rsqrt(tl.sum(residual_values * residual_values) / D + eps)
        source_logit = tl.sum(residual_values * query_weight) * rstd
        source_score = source_logit * scale

        previous_max = running_max
        running_max = tl.maximum(running_max, source_score)
        rescale = tl.exp(previous_max - running_max)
        probability = tl.exp(source_score - running_max)
        running_sum = running_sum * rescale + probability
        output_values = output_values * rescale + probability * residual_values

        if RETURN_WEIGHTS:
            tl.store(logit + source * N + row, source_logit)

    if HAS_ONORM:
        # Fold the trailing RMSNorm into the softmax denominator:
        # (out / denom) * rsqrt(sum((out / denom)^2) / D + eps) * ow
        #   == out * ow * rsqrt(sum(out^2) / D + eps * denom^2),
        # which saves the full-width division by ``running_sum`` and its
        # temporary.
        squared_norm = tl.sum(tl.where(mask_d, output_values * output_values, 0.0)) / D
        output_weight = tl.load(output_rms_weight + offsets_d, mask=mask_d, other=0.0).to(tl.float32)
        output_values = output_values * output_weight * tl.rsqrt(
            squared_norm + eps * running_sum * running_sum
        )
    else:
        output_values = output_values / running_sum

    tl.store(output + row * D + offsets_d, output_values.to(output.dtype.element_ty), mask=mask_d)



def _validate_inputs(
    query: torch.Tensor,
    residuals: Sequence[torch.Tensor],
    rms_weight: torch.Tensor,
    output_rms_weight: torch.Tensor | None,
) -> None:
    if not residuals:
        raise ValueError("residuals must contain at least one tensor")
    if len(residuals) > 16:
        raise ValueError(f"fused_attnres supports at most 16 residual sources, got {len(residuals)}")

    reference = residuals[0]
    if reference.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"fused_attnres supports float16 and bfloat16 residuals, got {reference.dtype}")
    if reference.ndim == 0:
        raise ValueError("residual tensors must have at least one dimension")
    hidden_size = reference.shape[-1]
    if hidden_size > 8192:
        raise ValueError(f"fused_attnres supports hidden_size <= 8192, got {hidden_size}")

    for index, residual in enumerate(residuals):
        if residual.shape != reference.shape:
            raise ValueError(
                f"residual {index} has shape {tuple(residual.shape)}, expected {tuple(reference.shape)}"
            )
        if residual.device != reference.device or residual.dtype != reference.dtype:
            raise ValueError("all residual tensors must have the same device and dtype")

    for name, tensor in (("query", query), ("rms_weight", rms_weight)):
        if tensor.device != reference.device or tensor.dtype != reference.dtype:
            raise ValueError(f"{name} must have the same device and dtype as residuals")
        if tensor.numel() != hidden_size:
            raise ValueError(f"{name} must contain {hidden_size} elements, got {tensor.numel()}")
    if output_rms_weight is not None:
        if output_rms_weight.device != reference.device or output_rms_weight.dtype != reference.dtype:
            raise ValueError("output_rms_weight must have the same device and dtype as residuals")
        if output_rms_weight.numel() != hidden_size:
            raise ValueError(
                f"output_rms_weight must contain {hidden_size} elements, got {output_rms_weight.numel()}"
            )


def _prefetch_enabled(num_sources: int, has_output_norm: bool) -> bool:
    """Prefetch overlaps a source read with the current one.

    The double buffer does not fit in UB together with the output-norm weight
    tile on this device, so output-norm specializations keep the plain loop.
    """
    return num_sources > 1 and not has_output_norm


def fused_attnres(
    query: torch.Tensor,
    residuals: Sequence[torch.Tensor],
    rms_weight: torch.Tensor,
    output_rms_weight: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    scale: float = 1.0,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply forward-only Attention Residuals aggregation on Ascend NPUs.

    Semantics follow ``flag_attn.FLA.attnres.fused.fused_attnres``: each residual
    source is RMS-normalized for scoring against ``query``, a softmax over the
    source axis mixes the original residuals with an online (streaming) softmax,
    and ``output_rms_weight`` optionally fuses the following RMSNorm.
    """
    _validate_inputs(query, residuals, rms_weight, output_rms_weight)

    output_shape = residuals[0].shape
    hidden_size = output_shape[-1]
    flat_residuals = [_flat_rows(residual, hidden_size) for residual in residuals]
    num_rows = flat_residuals[0].shape[0]

    if num_rows * hidden_size > _INT32_MAX:
        raise ValueError(
            f"fused_attnres on Ascend indexes residuals with int32 offsets, got "
            f"{num_rows * hidden_size} elements per source"
        )

    # triton-ascend has no tuple-of-tensor kernel args; either pass the source
    # base addresses through a small int64 table (and cast them back in the
    # kernel) or, for a single source, let the kernel read ``residual0``.
    single = len(flat_residuals) == 1
    residual_ptrs = flat_residuals[0] if single else _residual_ptr_table(flat_residuals)

    plan = None
    if num_rows >= _TWO_PASS_MIN_ROWS and not single:
        plan = _two_pass_plan(
            hidden_size, num_rows, len(residuals), output_rms_weight is not None
        )

    output = torch.empty_like(flat_residuals[0])
    if (num_rows and not return_weights and _launch_native_cached(
            _flat_1d(query), _flat_1d(rms_weight), residual_ptrs,
            None if output_rms_weight is None else _flat_1d(output_rms_weight),
            output, num_rows, len(residuals), hidden_size, rms_eps, scale,
            all((tensor.data_ptr() & 31) == 0 for tensor in flat_residuals))):
        return output if output.shape == output_shape else output.view(output_shape)
    if return_weights or plan is not None:
        # The row-batched path keeps the weights out of the unified buffer, so
        # it always materialises the logits; they are also what
        # ``return_weights=True`` hands back.
        logit = torch.empty((len(residuals), num_rows), device=output.device, dtype=torch.float32)
        lse = None
    else:
        logit = lse = None

    if num_rows > 0:
        bd = _BD_CACHE.get(hidden_size)
        if bd is None:
            bd = triton.next_power_of_2(hidden_size)
            _BD_CACHE[hidden_size] = bd
        values = [
            _flat_1d(query),
            flat_residuals[0],
            residual_ptrs,
            _flat_1d(rms_weight),
            None if output_rms_weight is None else _flat_1d(output_rms_weight),
            output,
            logit,
            lse,
            num_rows,
        ]
        # The rotating buffer costs one more residual tile of unified buffer,
        # which does not fit beside the output-norm tile (208KB > 192KB), so
        # prefetching stays off when the RMSNorm epilogue is fused in. ``single``
        # never prefetches: ``residual_ptrs`` is the residual itself there.
        constexprs = dict(
            L=len(residuals),
            D=hidden_size,
            BD=bd,
            eps=rms_eps,
            scale=scale,
            HAS_ONORM=output_rms_weight is not None,
            RETURN_WEIGHTS=return_weights,
            SINGLE=single,
            PREFETCH=_prefetch_enabled(len(residuals), output_rms_weight is not None),
        )
        if plan is not None:
            _launch_two_pass(
                values,
                plan,
                eps=rms_eps,
                scale=scale,
                has_onorm=output_rms_weight is not None,
                residuals_aligned=all((tensor.data_ptr() & 31) == 0 for tensor in flat_residuals),
            )
        else:
            _cached_launch(_fused_attnres_fwd_kernel, (num_rows,), values, tuple(constexprs.values()))

    if output.shape != output_shape:
        output = output.view(output_shape)
    if return_weights:
        # A stable softmax preserves the normalization even when a large logit
        # makes the fp32 LSE unable to represent its small log-normalizer.
        probability = (logit * scale).softmax(dim=0)
        return output, probability.view(len(residuals), *output_shape[:-1])
    return output


__all__ = ["fused_attnres"]
