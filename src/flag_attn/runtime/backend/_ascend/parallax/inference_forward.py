"""Forward-only Parallax paths with short vector reductions and bounded Cube tiles."""
from __future__ import annotations

import subprocess

import torch
import triton
import triton.language as tl
import triton.compiler.errors as compiler_errors

_COMPILE_ERRORS = (subprocess.CalledProcessError,) + tuple(getattr(compiler_errors, name) for name in ("CompilationError", "MLIRCompilationError") if hasattr(compiler_errors, name))

from ._utils import _launch_cached
from . import native_softmax as _native_softmax

_COMPILE_FAILURES = {}
_SCRATCH_LIMITS = {}


@triton.jit
def _short_vector_inference(Q, R, K, V, O, ScaleLog2,
                            T: tl.constexpr, HQ: tl.constexpr, H: tl.constexpr,
                            D: tl.constexpr, BD: tl.constexpr, NK: tl.constexpr):
    row = tl.program_id(0)
    bh = tl.program_id(1)
    batch, hq = bh // HQ, bh % HQ
    hk = hq // (HQ // H)
    col = tl.arange(0, NK)
    dim = tl.arange(0, BD)
    qo = ((batch * T + row) * HQ + hq) * D + dim
    ko = ((batch * T + col[:, None]) * H + hk) * D + dim[None, :]
    q = tl.load(Q + qo, dim < D, other=0).to(tl.float32)
    r = tl.load(R + qo, dim < D, other=0).to(tl.float32)
    k = tl.load(K + ko, (col[:, None] <= row) & (dim[None, :] < D), other=0).to(tl.float32)
    score = tl.sum(k * q[None, :], 1) * ScaleLog2
    rk = tl.sum(k * r[None, :], 1)
    score = tl.where(col <= row, score, -float('inf'))
    weight = tl.exp2(score - tl.max(score, 0))
    probability = weight / tl.sum(weight, 0)
    mean_rk = tl.sum(probability * rk, 0)
    corrected = probability * (1. + mean_rk - rk)
    v = tl.load(V + ko, (col[:, None] <= row) & (dim[None, :] < D), other=0).to(tl.float32)
    output = tl.sum(corrected[:, None] * v, 0)
    tl.store(O + qo, output, dim < D)


@triton.jit
def _full_key_inference(Q, R, K, V, O, ScaleLog2,
                        T: tl.constexpr, HQ: tl.constexpr, H: tl.constexpr,
                        D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr,
                        NK: tl.constexpr):
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    batch, hq = bh // HQ, bh % HQ
    hk = hq // (HQ // H)
    row = tile * BM + tl.arange(0, BM)
    col = tl.arange(0, NK)
    dim = tl.arange(0, BD)
    qo = ((batch * T + row[:, None]) * HQ + hq) * D + dim[None, :]
    ko = ((batch * T + col[:, None]) * H + hk) * D + dim[None, :]
    q = tl.load(Q + qo, (row[:, None] < T) & (dim[None, :] < D), other=0)
    r = tl.load(R + qo, (row[:, None] < T) & (dim[None, :] < D), other=0)
    k = tl.load(K + ko, (col[:, None] < T) & (dim[None, :] < D), other=0)
    v = tl.load(V + ko, (col[:, None] < T) & (dim[None, :] < D), other=0)
    score = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * ScaleLog2
    rk = tl.dot(r, tl.trans(k), out_dtype=tl.float32)
    valid = (row[:, None] < T) & (col[None, :] < T) & (row[:, None] >= col[None, :])
    score = tl.where(valid, score, -float('inf'))
    maximum = tl.max(score, 1, keep_dims=True)
    safe = tl.where(maximum == -float('inf'), 0., maximum)
    weight = tl.exp2(score - safe)
    inv = tl.where(row[:, None] < T, 1. / tl.sum(weight, 1, keep_dims=True), 0.)
    probability = weight * inv
    mean_rk = tl.sum(probability * rk, 1, keep_dims=True)
    corrected = probability * (1. + mean_rk - rk)
    result = tl.dot(corrected.to(v.dtype), v, out_dtype=tl.float32)
    tl.store(O + qo, result, (row[:, None] < T) & (dim[None, :] < D))


@triton.jit
def _rect_scores(Q, R, K, Scores, Projection, ScaleLog2,
                 T: tl.constexpr, HQ: tl.constexpr, H: tl.constexpr,
                 D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr,
                 BN: tl.constexpr, NK: tl.constexpr, HEAD_START: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh + HEAD_START
    batch, hq = head // HQ, head % HQ
    hk = hq // (HQ // H)
    rows = pid * BM + tl.arange(0, BM)
    dims = tl.arange(0, BD)
    qo = ((batch * T + rows[:, None]) * HQ + hq) * D + dims[None, :]
    q = tl.load(Q + qo, (rows[:, None] < T) & (dims[None, :] < D), other=0.)
    r = tl.load(R + qo, (rows[:, None] < T) & (dims[None, :] < D), other=0.)
    end = tl.minimum(T, tl.cdiv(pid * BM + BM, BN) * BN)
    for start in range(0, end, BN):
        cols = start + tl.arange(0, BN)
        ko = ((batch * T + cols[:, None]) * H + hk) * D + dims[None, :]
        k = tl.load(K + ko, (cols[:, None] < T) & (dims[None, :] < D), other=0.)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * ScaleLog2
        offset = (bh * T + rows[:, None]) * NK + cols[None, :]
        mask = (rows[:, None] < T) & (cols[None, :] < T)
        tl.store(Scores + offset, score, mask)
        rk = tl.dot(r, tl.trans(k), out_dtype=tl.float32)
        tl.store(Projection + offset, rk, mask)


@triton.jit
def _rect_softmax(Scores, Projection, Probability,
                  T: tl.constexpr, BR: tl.constexpr, NK: tl.constexpr,
                  ROW_TILES: tl.constexpr, GRID: tl.constexpr,
                  REPEATS: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    rr = tl.arange(0, BR)
    col = tl.arange(0, NK)
    for repeat in range(REPEATS):
        job = pid + repeat * GRID
        if job < ROW_TILES:
            row = job * BR + rr
            offset = (bh * T + row[:, None]) * NK + col[None, :]
            valid = (row[:, None] < T) & (col[None, :] < T) & (col[None, :] <= row[:, None])
            score = tl.load(Scores + offset, valid, other=-float('inf')).to(tl.float32)
            rk = tl.load(Projection + offset, valid, other=0.).to(tl.float32)
            maximum = tl.max(score, 1, keep_dims=True)
            safe = tl.where(maximum == -float('inf'), 0., maximum)
            weight = tl.exp2(score - safe)
            denom = tl.sum(weight, 1, keep_dims=True)
            weighted_rk = weight * rk
            inv = tl.where(row[:, None] < T, 1. / denom, 0.)
            mean_rk = tl.sum(weighted_rk, 1, keep_dims=True) * inv
            corrected = (weight * (1. + mean_rk) - weighted_rk) * inv
            # Zero future entries only through the consumer key-tile boundary.
            # BR divides128 and PV M is128, so every read is initialized.
            prefix_end = tl.cdiv(job * BR + BR, 128) * 128
            tl.store(Probability + offset, corrected, (row[:, None] < T) & (col[None, :] < prefix_end))


@triton.jit
def _rect_pv(Probability, V, O,
             T: tl.constexpr, HQ: tl.constexpr, H: tl.constexpr,
             D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr,
             BN: tl.constexpr, NK: tl.constexpr, HEAD_START: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh + HEAD_START
    batch, hq = head // HQ, head % HQ
    hk = hq // (HQ // H)
    row_start = pid * BM
    row = row_start + tl.arange(0, BM)
    dim = tl.arange(0, BD)
    end = tl.minimum(T, tl.cdiv(row_start + BM, BN) * BN)
    accum = tl.zeros((BM, BD), tl.float32)
    for start in range(0, end, BN):
        col = start + tl.arange(0, BN)
        po = (bh * T + row[:, None]) * NK + col[None, :]
        p = tl.load(Probability + po, (row[:, None] < T) & (col[None, :] < T), other=0.)
        vo = ((batch * T + col[:, None]) * H + hk) * D + dim[None, :]
        v = tl.load(V + vo, (col[:, None] < T) & (dim[None, :] < D), other=0.)
        accum = tl.dot(p, v, out_dtype=tl.float32, acc=accum)
    oo = ((batch * T + row[:, None]) * HQ + hq) * D + dim[None, :]
    tl.store(O + oo, accum, (row[:, None] < T) & (dim[None, :] < D))


def _host_cdiv(n, divisor):
    return (n + divisor - 1) // divisor


def _fold_grid(programs, heads):
    repeats = max(1, _host_cdiv(programs * heads, 65535))
    return _host_cdiv(programs, repeats), repeats


def _record_compile_failure(key, error):
    if len(_COMPILE_FAILURES) >= 128:
        _COMPILE_FAILURES.clear()
    stderr = getattr(error, "stderr", None) or str(error)
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    _COMPILE_FAILURES[key] = stderr[-8192:]


def inference_forward(q, r, k, v, scale):
    """Forward-only paths bounded by UB, L1 and signed byte-offset limits."""
    B, T, HQ, D = q.shape
    H = k.shape[2]
    BD = 1 << (D - 1).bit_length()
    NK = 1 << (T - 1).bit_length()
    key = (B, T, HQ, H, D, q.dtype, q.device.index)
    if key in _COMPILE_FAILURES:
        return None
    # Small dense problems avoid preparing the multi-pass scratch schedule.
    # Bound repeated vector KV reads to 8 MiB; larger work retains Cube reuse.
    if T <= 128 and BD <= 128 and _host_cdiv(T, 16) * B * HQ <= 65535:
        output = torch.empty_like(q)
        try:
            if BD <= 64 and T * B * HQ <= 65535 and B * HQ * T * NK * BD <= 2 * 1024 * 1024:
                _launch_cached(_short_vector_inference, (T, B * HQ),
                               (q, r, k, v, output, float(scale) * 1.4426950216,
                                T, HQ, H, D, BD, NK), num_warps=4, num_stages=1)
            else:
                _launch_cached(_full_key_inference, (_host_cdiv(T, 16), B * HQ),
                               (q, r, k, v, output, float(scale) * 1.4426950216,
                                T, HQ, H, D, BD, 16, NK), num_warps=4, num_stages=1)
            return output
        except _COMPILE_ERRORS as error:
            _record_compile_failure(key, error)
            return None
    if q.numel() >= (1 << 29) or k.numel() >= (1 << 29):
        return None
    full_key_tile = 16 * NK <= 8192 and (2 * NK + 32) * BD * 2 <= 448 * 1024
    full_key_tile = full_key_tile and _host_cdiv(T, 16) * B * HQ <= 65535
    full_key = full_key_tile and NK * BD * 2 <= 32 * 1024
    if full_key_tile and not full_key:
        return None
    if not full_key and D not in (64, 128):
        return None
    # Bound every FP32 plane below 2 GiB, including its final byte offset.
    # Head chunks reuse the same scratch on the caller's ordered stream.
    head_size = T * NK
    chunk_heads = min(B * HQ, ((1 << 31) - 1) // (head_size * 4))
    if not full_key and chunk_heads < 1:
        return None
    output = torch.empty_like(q)
    try:
        if full_key:
            _launch_cached(_full_key_inference, (_host_cdiv(T, 16), B * HQ),
                           (q, r, k, v, output, float(scale) * 1.4426950216,
                            T, HQ, H, D, BD, 16, NK), num_warps=4, num_stages=1)
            return output
        elements = chunk_heads * head_size
        scores = torch.empty(elements, device=q.device, dtype=torch.float32)
        projection = torch.empty_like(scores)
        probability = torch.empty(elements, device=q.device, dtype=q.dtype)
        BN = 128
        score_m = 128 if D == 64 else 64
        pv_m = 128
        score_tiles = _host_cdiv(T, score_m)
        row_block = min(8, max(1, 8192 // NK))
        rows = _host_cdiv(T, row_block)
        for head_start in range(0, B * HQ, chunk_heads):
            heads = min(chunk_heads, B * HQ - head_start)
            _launch_cached(_rect_scores, (score_tiles, heads),
                           (q, r, k, scores, projection, float(scale) * 1.4426950216,
                            T, HQ, H, D, BD, score_m, BN, NK, head_start),
                           num_warps=4, num_stages=1)
            grid, repeats = _fold_grid(rows, heads)
            if not _native_softmax.launch(scores, projection, probability, T, NK, heads):
                _launch_cached(_rect_softmax, (grid, heads),
                               (scores, projection, probability, T, row_block, NK,
                                rows, grid, repeats), num_warps=4, num_stages=1)
            _launch_cached(_rect_pv, (_host_cdiv(T, pv_m), heads),
                           (probability, v, output, T, HQ, H, D, BD, pv_m,
                            BN, NK, head_start), num_warps=4, num_stages=1)
        return output
    except _COMPILE_ERRORS as error:
        _record_compile_failure(key, error)
        return None
