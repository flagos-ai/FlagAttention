# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Raw inverse and wavefront stitch for 64x64 tiles.

The C++ translation unit documents the RawMemRef layout and mailbox
protocol. All entry points receive element offsets and strides. Rank-two
UB subviews have 32 columns and are passed as writable only when mutated.
The inverse entries return a packed FP32 prefix followed by working storage.
"""

from __future__ import annotations

from pathlib import Path

import torch
import triton
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
from triton.experimental import tle
from triton.experimental.tle.language.dsa import extract_slice
from triton.experimental.tle.raw import dialect

from .fast_launch import fast_launch
from .kernel_opt_ascend import _WAVE_DIAG_FLOATS

try:
    from triton.experimental.tle.language.dsa.ascend import (
        PIPE,
        sub_vec_id,
        sync_block_set,
        sync_block_wait,
    )
except ImportError:
    # Standalone Raw inverse does not require MIX synchronization.
    PIPE = sub_vec_id = sync_block_set = sync_block_wait = None

_CPP = str(Path(__file__).resolve().with_name("raw_inverse_outer_dual.cpp"))


@dialect(name="cann", file=_CPP,
         extern_func_name="raw_inverse32_outer_octo",
         pipeline={"core": "vector", "pipe": "PIPE_V"})
def _raw_inverse32_outer_octo(*args, **kwargs):
    ...


@triton.jit
def _octo_inverse_quad(L, job0, BT: tl.constexpr,
                       L_NEGATED: tl.constexpr = False):
    # The two dense [job,row,column] inputs form one [256,32] stack.
    # VMLA at column i-1 uses rows i..31 only; earlier lanes are dead.
    r = tl.arange(0, 32)
    idx = ((job0 + tl.arange(0, 4)[:, None, None]) * (BT * BT)
           + r[None, :, None] * BT + r[None, None, :])
    arena = tle.dsa.alloc([872, 32], dtype=tl.uint32, mem_addr_space=tle.dsa.ascend.UB)
    av = tle.dsa.subview(arena, [0, 0], [128, 32], [1, 1])
    dv = tle.dsa.subview(arena, [128, 0], [128, 32], [1, 1])
    iv = tle.dsa.subview(arena, [256, 0], [32, 32], [1, 1])
    # Include both broadcast banks and the transposed columns in the
    # writable operand. Only the 264 result rows may escape the Raw call.
    ov = tle.dsa.subview(arena, [288, 0], [584, 32], [1, 1])
    a = tl.reshape(tl.load(L + idx), (128, 32))
    if not L_NEGATED:
        a = -a
    tle.dsa.to_buffer(tl.cast(a, tl.uint32, bitcast=True), tle.dsa.ascend.UB, bind_buffer=av)
    d = tl.reshape(tl.load(L + idx + 32 * BT + 32), (128, 32))
    if not L_NEGATED:
        d = -d
    tle.dsa.to_buffer(tl.cast(d, tl.uint32, bitcast=True), tle.dsa.ascend.UB, bind_buffer=dv)
    eye = (r[:, None] == r[None, :]).to(tl.float32)
    tle.dsa.to_buffer(tl.cast(eye, tl.uint32, bitcast=True), tle.dsa.ascend.UB, bind_buffer=iv)
    out = tle_raw.call(_raw_inverse32_outer_octo,
        [tle.dsa.to_tensor(av, writable=False), tle.dsa.to_tensor(dv, writable=False),
         tle.dsa.to_tensor(iv, writable=False), tle.dsa.to_tensor(ov, writable=True)],
        output_indices=[3])
    result = extract_slice(out, [0, 0], [264, 32], [1, 1])
    return tl.reshape(tl.cast(result, tl.float32, bitcast=True), (4, 2, 33, 32))


@triton.jit
def _inverse64_rawdiag_octo_kernel(L, OUT, JOBS: tl.constexpr,
                                   BT: tl.constexpr):
    job0 = tl.program_id(0) * 4
    quad = _octo_inverse_quad(L, job0, BT)
    tile = tl.arange(0, 4)[:, None, None, None]
    ad = tl.arange(0, 2)[None, :, None, None]
    row = tl.arange(0, 33)[None, None, :, None]
    col = tl.arange(0, 32)[None, None, None, :]
    out = (OUT + job0 * 2 * 33 * 32
           + tile * (2 * 33 * 32) + ad * (33 * 32) + row * 32 + col)
    tl.store(out, quad)


@triton.jit
def _inverse64_rawdiag_octo_ad_kernel(
    L, OUT, DIAG, JOBS: tl.constexpr, BT: tl.constexpr,
    L_NEGATED: tl.constexpr = False,
):
    """Octa inverse writing both diagonal blocks into DIAG and OUT."""
    job0 = tl.program_id(0) * 4
    quad = _octo_inverse_quad(L, job0, BT, L_NEGATED)
    tile = tl.arange(0, 4)[:, None, None, None]
    ad = tl.arange(0, 2)[None, :, None, None]
    row = tl.arange(0, 33)[None, None, :, None]
    col = tl.arange(0, 32)[None, None, None, :]
    out = (DIAG + job0 * 2 * 33 * 32
           + tile * (2 * 33 * 32) + ad * (33 * 32) + row * 32 + col)
    tl.store(out, quad)
    dst = (job0 + tile) * 4096 + (row + ad * 32) * 64 + (col + ad * 32)
    tl.store(OUT + dst, quad.to(OUT.dtype.element_ty), mask=row < 32)


def launch_inverse64_rawdiag_dual(
    L: torch.Tensor, diag: torch.Tensor, out: torch.Tensor | None = None,
    neg_l: bool = False,
) -> bool:
    """Invert both diagonal 32x32 blocks with one CTA and one Raw call.

    If ``out`` is provided, the two FP32 diagonal blocks are also cast and
    stored directly into the diagonal quadrants of each 64x64 inverse tile,
    so the stitch kernel only has to write the Schur complement and zeros.
    Returns True when ``out`` diagonal quadrants were written.
    """
    if L.ndim != 3:
        raise ValueError("dual Raw inverse requires L shaped [jobs,64,64]")
    jobs, bt, _ = L.shape
    if jobs <= 0 or jobs % 4 or bt != 64 or tuple(L.shape[1:]) != (64, 64):
        raise ValueError("dual Raw inverse requires [jobs,64,64] with a positive multiple of four jobs")
    if (diag.device != L.device or L.dtype != torch.float32 or not L.is_contiguous()
            or diag.dtype != torch.float32 or not diag.is_contiguous()
            or tuple(diag.shape) != (jobs, 2, 33, 32)):
        raise ValueError("dual Raw inverse requires contiguous float32 "
                         "L and diag [jobs,2,33,32]")
    if out is not None and (
        tuple(out.shape) != (jobs, 64, 64) or not out.is_contiguous()
        or not out.is_floating_point() or out.device != L.device
    ):
        raise ValueError("dual Raw inverse out must be contiguous "
                         "floating [jobs,64,64] on the input device")
    if neg_l and out is None:
        raise ValueError("neg_l requires output tile")
    if out is not None:
        _inverse64_rawdiag_octo_ad_kernel[(jobs // 4,)](
            L, out, diag, jobs, bt, neg_l, num_warps=4, num_stages=1,
        )
        return True
    _inverse64_rawdiag_octo_kernel[(jobs // 4,)](
        L, diag, jobs, bt, num_warps=4, num_stages=1,
    )
    return False


# Dual-AIV wavefront inverse+stitch for contiguous 64x64 tiles.

# The generic `_pipe_group` supports BF16/FP16 output: the vector scope stores
# the Raw results into DIAG (FP32) and OUT (output dtype) for four jobs per
# vector subblock (eight per wave), while the cube scope computes the two Schur
# dots for those eight jobs. The cube reuses the top-left 32x32 quadrant of
# each job's 64x64 L tile as temporary scratch for D@C: the vector finishes
# reading the diagonal blocks before token 0 releases the cube, and the cube
# reads the bottom-left C block before overwriting it. The cube stores
# D@C@(-A) directly into the bottom-left OUT quadrant.

# The W64 BF16 late-sign variant `_raw_pipe_group` keeps its own kernel because
# its vector scope writes the lower-left sign in the vector tail and the cube
# only updates L; it is exported separately as `launch_raw_pipe_group`.

@dialect(name="cann", file=_CPP, extern_func_name="wave_bf",
         pipeline={"core": "vector", "pipe": "PIPE_V"})
def _bf(*args, **kwargs):
    ...


@dialect(name="cann", file=_CPP, extern_func_name="wave_fp",
         pipeline={"core": "vector", "pipe": "PIPE_V"})
def _fp(*args, **kwargs):
    ...


@dialect(name="cann", file=_CPP, extern_func_name="wave_late_bf",
         pipeline={"core": "vector", "pipe": "PIPE_V"})
def _bf_late(*args, **kwargs):
    ...


@triton.jit
def _store_wave(result, diag, out_bits, sub, BASE: tl.constexpr):
    # Each AIV owns four consecutive jobs. The 129-block UB pitch includes
    # eight padding words; GM uses a 33-row pitch. Extract every block's
    # first 128 rows as one [8,32,32] view so each store keeps its stride.
    words = tl.reshape(result, (result.numel // 8, 8))
    big = tle.dsa.extract_slice(words, [BASE // 8, 0], [8 * 129, 8], [1, 1])
    big3 = tl.reshape(big, (8, 129, 8))
    blocks = tle.dsa.extract_slice(big3, [0, 0, 0], [8, 128, 8], [1, 1, 1])
    tiles = tl.reshape(tl.cast(blocks, tl.float32, bitcast=True), (8, 32, 32))
    j = tl.arange(0, 8)[:, None, None]
    r = tl.arange(0, 32)[None, :, None]
    c = tl.arange(0, 32)[None, None, :]
    tl.store(diag + (sub * 8 + j) * 1056 + r * 32 + c, tiles)
    if out_bits is not None:
        # The first eight 512-word blocks hold the exact VCONV halfword pairs.
        pairs = tle.dsa.extract_slice(words, [0, 0], [512, 8], [1, 1])
        packed = tl.cast(tl.reshape(pairs, (8, 32, 16)), tl.int32, bitcast=True)
        cc = tl.arange(0, 16)[None, None, :]
        dst = (out_bits + (sub * 4 + j // 2) * 2048 + (j % 2) * 1040
               + r * 32 + cc)
        tl.store(dst, packed)


@triton.jit
def _pipe_group(L, DIAG, OUT, OUT_BITS, WAVES: tl.constexpr, EXTRA: tl.constexpr = 0):
    # Both cores own exactly the same nonempty contiguous interval. Distribute
    # the remainder at the front, without a padded wave or a second launch.
    pid = tl.program_id(0)
    start = (pid * WAVES + tl.minimum(pid, EXTRA)) * 8
    count = WAVES + (pid < EXTRA).to(tl.int32)
    r = tl.arange(0, 32)
    off = r[:, None] * 32 + r[None, :]
    cb = (r[:, None] + 32) * 64 + r[None, :]
    with tle.scope(core_mode="vector"):
        eye = tl.reshape((tl.arange(0, 1024) % 33 == 0).to(tl.float32), (32, 32))
        for g in tl.range(0, count, loop_unroll_factor=1):
            first = start + g * 8
            pl = tl.make_block_ptr(L + first*4096, (512,64), (64,1), (0,0), (512,64), (1,0))
            # Two slots per program. WAIT1 in g-1 retired the last cube
            # consumer of slot g-2 before the producer reuses it in g.
            slot = pid * 16 + (g & 1) * 8
            arena = tle.dsa.alloc([872,32], dtype=tl.uint32, mem_addr_space=tle.dsa.ascend.UB)
            mem = tle.dsa.to_tensor(arena, writable=True)
            if OUT.dtype.element_ty == tl.bfloat16:
                result = tle_raw.call(_bf, [pl, eye, mem], output_indices=[2])
            else:
                result = tle_raw.call(_fp, [pl, eye, mem], output_indices=[2])
            _store_wave(result, DIAG + slot * 2112, OUT_BITS + first * 2048, sub_vec_id(), 9216)
            if g > 0:
                sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    with tle.scope(core_mode="cube"):
        for g in tl.range(0, count, loop_unroll_factor=1):
            first = start + g * 8
            slot = pid * 16 + (g & 1) * 8
            sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            for j in tl.static_range(8):
                job = first + j
                d = tl.load(DIAG + (slot + j) * 2112 + 1056 + off)
                c = tl.load(L + job * 4096 + cb)
                tl.store(L + job * 4096 + off, tl.dot(d, c))
            for j in tl.static_range(8):
                job = first + j
                a = tl.load(DIAG + (slot + j) * 2112 + off)
                dc = tl.load(L + job * 4096 + off)
                tl.store(OUT + job * 4096 + cb,
                         tl.dot(dc, a).to(OUT.dtype.element_ty))
            sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


def _launch_wave(kernel, L, DIAG, OUT, jobs, waves, allowed_dtypes):
    if waves <= 0 or jobs <= 0 or jobs % (8 * waves) != 0:
        raise ValueError("pipe wave requires jobs divisible by 8*WAVES")
    if DIAG.device != L.device or OUT.device != L.device:
        raise ValueError("pipe wave operands must share a device")
    if (L.dtype != torch.float32 or not L.is_contiguous()
            or tuple(L.shape) != (jobs, 64, 64)):
        raise ValueError("pipe wave L must be contiguous float32 [jobs,64,64]")
    if (DIAG.dtype != torch.float32 or not DIAG.is_contiguous()
            or DIAG.numel() < _WAVE_DIAG_FLOATS):
        raise ValueError("pipe wave DIAG must be contiguous float32 scratch")
    if OUT.dtype not in allowed_dtypes or not OUT.is_contiguous() or tuple(OUT.shape) != (jobs, 64, 64):
        raise ValueError("pipe wave OUT requires a supported contiguous [jobs,64,64] tensor")
    # One persistent program per 910B4 cube, one prologue and drain per core.
    grid = min(20, jobs // 8)
    count, extra = divmod(jobs // 8, grid)
    fast_launch(
        kernel, (grid,), 4, 1,
        extra_options={
            "disable_auto_inject_block_sync": True,
            "enable_legacy_insert_load_store_for_mix_cv": True,
        },
    )(L, DIAG, OUT, OUT.view(torch.int32), count, extra)


def launch_pipe_group(L, DIAG, OUT, jobs: int, waves: int = 8):
    """Launch the guarded wavefront inverse+stitch (no extra allocations)."""
    _launch_wave(_pipe_group, L, DIAG, OUT, jobs, waves, (torch.float16, torch.bfloat16))


@triton.jit
def _raw_pipe_group(L, DIAG, OUT, OUT_BITS, WAVES: tl.constexpr, EXTRA: tl.constexpr = 0):
    # Both cores own exactly the same nonempty contiguous interval. Distribute
    # the remainder at the front, without a padded wave or a second launch.
    pid = tl.program_id(0)
    start = (pid * WAVES + tl.minimum(pid, EXTRA)) * 8
    count = WAVES + (pid < EXTRA).to(tl.int32)
    r = tl.arange(0, 32)
    off = r[:, None] * 32 + r[None, :]
    cb = (r[:, None] + 32) * 64 + r[None, :]
    with tle.scope(core_mode="vector"):
        jobs = tl.arange(0, 8)[:, None, None]
        eye = tl.reshape((tl.arange(0, 1024) % 33 == 0).to(tl.float32), (32, 32))
        for g in tl.range(0, count, loop_unroll_factor=1):
            first = start + g * 8
            pl = tl.make_block_ptr(L + first*4096, (512,64), (64,1), (0,0), (512,64), (1,0))
            # Two slots per program. WAIT1 in g-1 retired the last cube
            # consumer of slot g-2 before the producer reuses it in g.
            slot = pid * 16 + (g & 1) * 8
            arena = tle.dsa.alloc([872,32], dtype=tl.uint32, mem_addr_space=tle.dsa.ascend.UB)
            mem = tle.dsa.to_tensor(arena, writable=True)
            tl.static_assert(OUT.dtype.element_ty == tl.bfloat16)
            result = tle_raw.call(_bf_late, [pl, eye, mem], output_indices=[2])
            _store_wave(result, DIAG + slot * 2112, OUT_BITS + first * 2048, sub_vec_id(), 9216)
            if g > 0:
                sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            if g > 0:  # noqa: SIM102 - keep the AIV predicate inside the drain guard
                if sub_vec_id() == 0:
                    prev = first - 8 + jobs
                    lo = -tl.load(L + prev * 4096 + 1024 + off[None, :, :])
                    tl.store(OUT + prev * 4096 + cb[None, :, :], lo.to(OUT.dtype.element_ty))
        sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        if sub_vec_id() == 0:
            last = start + (count - 1) * 8 + jobs
            z = -tl.load(L + last * 4096 + 1024 + off[None, :, :])
            tl.store(OUT + last * 4096 + cb[None, :, :], z.to(OUT.dtype.element_ty))
    with tle.scope(core_mode="cube"):
        for g in tl.range(0, count, loop_unroll_factor=1):
            first = start + g * 8
            slot = pid * 16 + (g & 1) * 8
            sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            for j in tl.static_range(8):
                job = first + j
                d = tl.load(DIAG + (slot + j) * 2112 + 1056 + off)
                c = tl.load(L + job * 4096 + cb)
                tl.store(L + job * 4096 + off, tl.dot(d, c))
            for j in tl.static_range(8):
                job = first + j
                a = tl.load(DIAG + (slot + j) * 2112 + off)
                dc = tl.load(L + job * 4096 + off)
                tl.store(L + job * 4096 + 1024 + off, tl.dot(dc, a))
            sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


def launch_raw_pipe_group(L, DIAG, OUT, jobs: int, waves: int = 8):
    """Launch the guarded W64 BF16 late-sign inverse+stitch."""
    _launch_wave(_raw_pipe_group, L, DIAG, OUT, jobs, waves, (torch.bfloat16,))


__all__ = ["launch_inverse64_rawdiag_dual", "launch_pipe_group", "launch_raw_pipe_group"]
