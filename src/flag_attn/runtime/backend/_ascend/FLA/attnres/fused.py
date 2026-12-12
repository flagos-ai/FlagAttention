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

import hashlib
import math
import os
import subprocess
import tempfile
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language as tle_language
import triton.language as tl
from triton.experimental.tle.language import raw

_INT32_MAX = 2**31 - 1

# Two passes trade another launch and source read for larger vector tiles;
# smaller row counts stay on the single-pass kernel.
_TWO_PASS_MIN_ROWS = 1024
_PTR_TABLE_CACHE: dict[tuple, torch.Tensor] = {}
_MAX_PTR_TABLES = 64

def _flat_rows(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    """Return contiguous rows without copying an already flat tensor."""
    if tensor.ndim == 2 and tensor.is_contiguous():
        return tensor
    return tensor.reshape(-1, hidden).contiguous()


def _flat_1d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1 and tensor.is_contiguous():
        return tensor
    return tensor.reshape(-1).contiguous()


def _residual_ptr_table(flat_residuals: Sequence[torch.Tensor]) -> torch.Tensor:
    pointers = tuple(residual.data_ptr() for residual in flat_residuals)
    device = flat_residuals[0].device
    if device.type != "npu":
        return torch.tensor(pointers, dtype=torch.int64, device=device)
    stream = torch.npu.current_stream(device).npu_stream
    key = (device, stream, pointers)
    table = _PTR_TABLE_CACHE.get(key)
    if table is None:
        table = torch.tensor(pointers, dtype=torch.int64, device=device)
        if len(_PTR_TABLE_CACHE) >= _MAX_PTR_TABLES:
            _PTR_TABLE_CACHE.clear()
        _PTR_TABLE_CACHE[key] = table
    return table


_PLANS: dict = {}
_RAW_LAUNCHERS: dict[tuple, tuple] = {}


def _launch_raw(kernel, grid: tuple[int, ...], args: tuple) -> None:
    """Reuse a compiled Raw launch while retaining tensor and scalar arguments."""
    runtime = triton.knobs.runtime
    if (getattr(runtime, "debug", False)
            or getattr(runtime.launch_enter_hook, "calls", None)
            or getattr(runtime.launch_exit_hook, "calls", None)):
        kernel[grid](*args, multibuffer=False)
        return
    device = args[0].device.index
    signature = tuple(
        (arg.dtype, arg.data_ptr() & 15) if isinstance(arg, torch.Tensor) else arg
        for arg in args
    )
    key = (id(kernel), device, grid, signature)
    launcher = _RAW_LAUNCHERS.get(key)
    if launcher is None:
        compiled = kernel[grid](*args, multibuffer=False)
        if hasattr(compiled, "result"):
            compiled = compiled.result()
        try:
            launcher = (compiled.run.launch, compiled.function, compiled.packed_metadata)
        except AttributeError:
            return
        if len(_RAW_LAUNCHERS) >= 64:
            _RAW_LAUNCHERS.clear()
        _RAW_LAUNCHERS[key] = launcher
        return
    launch, function, metadata = launcher
    stream = torch.npu.current_stream(device).npu_stream
    launch(grid[0], grid[1] if len(grid) > 1 else 1,
           grid[2] if len(grid) > 2 else 1, stream,
           function, metadata, None, None, None, *args)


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
    if not try_raw_score(values, config, eps, residuals_aligned):
        _score_kernel[(config["L"] * triton.cdiv(num_rows, config["BR1"]),)](
            *score_values, config["D"], config["BR1"], config["BDB1"], eps, config["EVEN1"]
        )
    _mix_kernel[(triton.cdiv(num_rows, config["BR2"]),)](
        *mix_values, config["L"], config["D"], config["BR2"], config["BDB2"],
        config["TB"], scale, eps, has_onorm, config["LP"], config["EVEN2"]
    )





_DIRECT_SHAPES = {(2, 1), (5, 128), (5, 1024), (9, 128)}
_SOURCE_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _raw_toolchain():
    try:
        from triton.experimental.tle.raw import dialect
        from triton.experimental.tle.raw.cann.runtime import _find_ccec, _find_llvm_link
    except ImportError:
        return None

    try:
        compiler = Path(_find_ccec()).resolve()
        _find_llvm_link(str(compiler))
    except RuntimeError:
        return None

    root = compiler.parents[3]
    include = next(
        (path for path in (
            root / "aarch64-linux/tikcpp/tikcfw",
            root / "tikcpp/tikcfw",
            root / "include/ascendc",
        ) if (path / "kernel_operator.h").is_file()),
        None,
    )
    if include is None:
        return None
    return dialect, compiler, (include, include / "interface", include / "impl")


@lru_cache(maxsize=6)
def _cached_source(sources: int, has_norm: bool) -> Path:
    source = (_SOURCE_DIR / "native_cached.cpp").read_text()
    definitions = (
        f"#define SOURCES {sources}\n"
        f"#define HAS_NORM {int(has_norm)}\n"
        f"#define KEEP_QUERY {int(sources < 9)}\n"
    )
    content = definitions + source
    digest = hashlib.sha256(content.encode()).hexdigest()
    directory = Path(tempfile.gettempdir()) / "flag_attn_attnres_raw"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"cached_{digest}.cpp"
    if not destination.is_file():
        with tempfile.NamedTemporaryFile(mode="w", suffix=".cpp", dir=directory,
                                         delete=False) as temporary:
            temporary.write(content)
            temporary_name = temporary.name
        os.replace(temporary_name, destination)
    return destination


@lru_cache(maxsize=7)
def _raw_bitcode(source: Path, compiler: Path, includes: tuple[Path, ...]) -> Path:
    version = subprocess.run(
        [str(compiler), "--version"], capture_output=True, check=True
    ).stdout
    payload = source.read_bytes() + str(compiler).encode() + version
    payload += "\0".join(map(str, includes)).encode()
    digest = hashlib.sha256(payload).hexdigest()
    directory = Path(tempfile.gettempdir()) / "flag_attn_attnres_raw"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"attnres_{digest}.bc"
    if destination.is_file():
        return destination

    command = [
        str(compiler), "-O2", "-x", "cce", "--cce-auto-sync=off",
        "--cce-aicore-only", "--cce-generic-addrspace=off",
        "-mllvm", "-disable-llvm-optzns",
        "--cce-aicore-arch=dav-c220-vec", "--cce-enable-print",
        "--cce-enable-sanitizer", "-std=c++17",
    ]
    for include in includes:
        command.extend(("-I", str(include)))
    with tempfile.NamedTemporaryFile(suffix=".bc", dir=directory,
                                     delete=False) as temporary:
        temporary_name = temporary.name
    try:
        build = subprocess.run(
            [*command, str(source), "-emit-llvm", "-c", "-o", temporary_name],
            capture_output=True, text=True,
        )
        if build.returncode:
            raise RuntimeError(f"AscendC bitcode compilation failed: {build.stderr}")
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


@lru_cache(maxsize=7)
def _raw_function(kind: str, sources: int = 0, has_norm: bool = False):
    toolchain = _raw_toolchain()
    if toolchain is None:
        return None
    dialect, compiler, includes = toolchain
    if kind == "cached":
        source = _cached_source(sources, has_norm)
        symbol = "native_attnres_cached"
    else:
        source = _SOURCE_DIR / "native_score.cpp"
        symbol = "native_attnres_score"

    bitcode = _raw_bitcode(source, compiler, includes)

    @dialect(
        name="cann",
        file=str(bitcode),
        format="bitcode",
        extern_func_name=symbol,
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        extra_buffers=(tl.uint8, 0),
    )
    def ascendc_function(*args):
        ...

    return ascendc_function


@lru_cache(maxsize=8)
def _vector_cores(device: int) -> int:
    properties = triton.runtime.driver.active.utils.get_device_properties(device)
    return max(1, int(properties["num_vectorcore"]))


@triton.jit
def _cached_kernel(query, weight, pointers, output_weight, output,
                   N: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
                   EPS: tl.constexpr, SCALE: tl.constexpr,
                   RAW_IMPL: tl.constexpr, GRID_SIZE: tl.constexpr,
                   BD: tl.constexpr, LP: tl.constexpr,
                   AUX_WORDS: tl.constexpr):
    raw.call(
        RAW_IMPL,
        [query.to(tl.uint64), weight.to(tl.uint64), pointers.to(tl.uint64),
         output_weight.to(tl.uint64), output.to(tl.uint64),
         tl.full((), N, tl.int64), tl.full((), L, tl.int64),
         tl.full((), EPS, tl.float32), tl.full((), SCALE, tl.float32),
         tl.program_id(0).to(tl.int64), tl.full((), GRID_SIZE, tl.int64),
         tl.full((32768,), 0, tl.int32),
         tl.full((AUX_WORDS,), 0, tl.int32)],
        output_indices=[11, 12],
    )


@triton.jit
def _raw_score_kernel(query, weight, pointers, logits,
                  N: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
                  EPS: tl.constexpr, RAW_IMPL: tl.constexpr,
                  GRID_SIZE: tl.constexpr, BD: tl.constexpr,
                  LP: tl.constexpr):
    raw.call(
        RAW_IMPL,
        [query.to(tl.uint64), weight.to(tl.uint64), pointers.to(tl.uint64),
         logits.to(tl.uint64),
         tl.full((), N, tl.int64), tl.full((), L, tl.int64),
         tl.full((), EPS, tl.float32), tl.program_id(0).to(tl.int64),
         tl.full((), GRID_SIZE, tl.int64),
         tl.full((32768,), 0, tl.int32),
         tl.full((16384,), 0, tl.int32)],
        output_indices=[9, 10],
    )


def try_raw_cached(query, weight, pointers, output_weight, output,
                   rows: int, sources: int, hidden: int, eps: float,
                   scale: float, aligned: bool) -> bool:
    if ((sources, rows) not in _DIRECT_SHAPES or hidden != 7168
            or query.dtype != torch.bfloat16 or not aligned
            or not math.isfinite(eps) or not math.isfinite(scale)):
        return False
    tensors = (query, weight, pointers, output)
    if any(tensor.data_ptr() & 31 for tensor in tensors):
        return False
    if output_weight is not None and output_weight.data_ptr() & 31:
        return False
    implementation = _raw_function("cached", sources, output_weight is not None)
    if implementation is None:
        return False
    grid_size = min(rows, _vector_cores(query.device.index))
    _launch_raw(
        _cached_kernel, (grid_size,),
        (query, weight, pointers, output_weight if output_weight is not None else query,
         output, rows, sources, hidden, eps, scale, implementation, grid_size,
         triton.next_power_of_2(hidden), triton.next_power_of_2(sources),
         16384 if sources == 9 else 8192),
    )
    return True


def try_raw_score(values, config: dict, eps: float, aligned: bool) -> bool:
    rows = values[8]
    hidden = config["D"]
    if (not aligned or hidden != 7168 or rows % 64 or hidden % 128
            or values[0].dtype != torch.bfloat16 or not math.isfinite(eps)
            or not 1.1754943508222875e-38 <= eps <= 3.4028234663852886e38):
        return False
    if any(values[index].data_ptr() & 31 for index in (0, 2, 3, 6)):
        return False
    implementation = _raw_function("score")
    if implementation is None:
        return False
    jobs = config["L"] * triton.cdiv(rows, 64)
    grid_size = min(jobs, _vector_cores(values[0].device.index))
    _launch_raw(
        _raw_score_kernel, (grid_size,),
        (values[0], values[3], values[2], values[6],
         rows, config["L"], hidden, eps, implementation, grid_size,
         triton.next_power_of_2(hidden), triton.next_power_of_2(config["L"])),
    )
    return True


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
    if (num_rows and not return_weights and try_raw_cached(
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
        bd = triton.next_power_of_2(hidden_size)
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
            _fused_attnres_fwd_kernel[(num_rows,)](*values, *constexprs.values())

    if output.shape != output_shape:
        output = output.view(output_shape)
    if return_weights:
        # A stable softmax preserves the normalization even when a large logit
        # makes the fp32 LSE unable to represent its small log-normalizer.
        probability = (logit * scale).softmax(dim=0)
        return output, probability.view(len(residuals), *output_shape[:-1])
    return output


__all__ = ["fused_attnres"]
