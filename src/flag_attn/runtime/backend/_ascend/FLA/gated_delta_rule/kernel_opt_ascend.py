# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Aligned fold, inverse and affine kernels for fixed-size chunks."""
from __future__ import annotations

import heapq
from functools import lru_cache

import triton
import triton.language as tl

# Two 33x32 FP32 diagonal tiles per job, 16 jobs per AIC.
_WAVE_DIAG_FLOATS = 20 * 16 * 2 * 33 * 32


@triton.jit
def _decay_split(gc):
    """Represent exp(gc) as mantissa * 2**exponent without underflow.

    ``gc`` is the non-positive chunk-local cumulative gate.  Keeping the
    mantissa in [1, 2) and an integer exponent lets causal ratios
    ``exp(gc_i - gc_j)`` stay accurate even when ``exp(gc_i)`` itself
    underflows to zero (long or strong decay within a chunk).
    """
    y = gc * 1.4426950408889634
    y = tl.minimum(tl.maximum(y, -1000000000.0), 1000000000.0)
    kf = tl.floor(y)
    mantissa = tl.exp2(y - kf)
    return mantissa, kf.to(tl.int32)



@triton.jit
def _decay_pow2(d):
    dc = tl.minimum(tl.maximum(d, -127), 127)
    bits = (dc + 127) << 23
    return bits.to(tl.float32, bitcast=True)



@triton.jit
def _decay_ratio_from_split(gi, ki, gj, kj):
    """Return exp(gi_i - gj_j) from precomputed split parts."""
    return gi[:, None] * (1.0 / gj)[None, :] * _decay_pow2(
        ki[:, None] - kj[None, :]
    )



def _inverse_waves(jobs):
    waves = 64 if jobs < 12288 else 16
    return waves if jobs >= 8192 and jobs % (8 * waves) == 0 else 0


def _pick_pow2_batch(n: int, req: int) -> int:
    b = 1
    while b * 2 <= req and b * 2 <= n and n % (b * 2) == 0:
        b *= 2
    return b


@lru_cache(maxsize=512)
def _pick_dual_blocks(n_heads, f):
    """Choose dual-head block count balancing waves on 20 AIC cores."""
    if n_heads <= 1:
        ans = 0
    else:
        max_x = n_heads // 2
        if n_heads <= 512:
            cands = list(range(max_x + 1))
        else:
            cands = sorted(set([0, max_x] + list(range(20, max_x + 1, 20))))

        def makespan(x):
            y = n_heads - 2 * x
            heap = [0.0] * 20
            for _ in range(x):
                t = heapq.heappop(heap)
                heapq.heappush(heap, t + 2.0 * f)
            for _ in range(y):
                t = heapq.heappop(heap)
                heapq.heappush(heap, t + 1.0)
            return max(heap)

        ans = min(cands, key=lambda x: (makespan(x), x))
    return ans


# ---------------------------------------------------------------------------
# Stitch: aligned 2-D batched 64x64 inverse assembly
# ---------------------------------------------------------------------------


@triton.jit
def _stitch_lo(L, off32, d, cb, a):
    # The inverse has consumed L's diagonal. Its first 32 rows now provide
    # two contiguous FP32 slots, disjoint from C in rows 32..63.
    tl.store(L + off32, tl.dot(d, cb))
    dc = tl.load(L + off32)
    tl.store(L + 1024 + off32, tl.dot(dc, a))
    return -tl.load(L + 1024 + off32)


@triton.jit
def _stitch_aligned_kernel(
    L_FULL, DIAG, INVERSE,
    H: tl.constexpr, NT: tl.constexpr, BATCH: tl.constexpr,
    WRITE_TOP: tl.constexpr = True,
):
    i_g, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    r = tl.arange(0, 32)
    c = tl.arange(0, 32)
    off32 = r[:, None] * 32 + c[None, :]
    off_cb = (r[:, None] + 32) * 64 + c[None, :]
    off_shift_same = r[:, None] * 64 + c[None, :]
    odt = INVERSE.dtype.element_ty
    zeros = tl.full((32, 32), 0.0, odt)

    tile0 = (i_b * NT + i_g * BATCH) * H + i_h
    diag_base0 = tile0 * 2112
    mat_base0 = tile0 * 4096
    diag_step = H * 2112
    mat_step = H * 4096

    db = diag_base0
    mb = mat_base0
    a = tl.load(DIAG + db + off32)
    d = tl.load(DIAG + db + 1056 + off32)
    cb = tl.load(L_FULL + mb + off_cb)
    for j in tl.static_range(0, BATCH):
        if j + 1 < BATCH:
            db_n = db + diag_step
            mb_n = mb + mat_step
            a_n = tl.load(DIAG + db_n + off32)
            d_n = tl.load(DIAG + db_n + 1056 + off32)
            cb_n = tl.load(L_FULL + mb_n + off_cb)
        lo = _stitch_lo(L_FULL + mb, off32, d, cb, a)
        out_b = INVERSE + mb
        if WRITE_TOP:
            tl.store(out_b + off_shift_same, a.to(odt))
        tl.store(out_b + 32 * 64 + off_shift_same, lo.to(odt))
        tl.store(out_b + 32 + off_shift_same, zeros)
        if WRITE_TOP:
            tl.store(out_b + 32 * 64 + 32 + off_shift_same, d.to(odt))
        if j + 1 < BATCH:
            db = db_n
            mb = mb_n
            a = a_n
            d = d_n
            cb = cb_n


@triton.jit
def _stitch_aligned_prezeroed_kernel(
    L_FULL, DIAG, INVERSE,
    H: tl.constexpr, NT: tl.constexpr, BATCH: tl.constexpr,
    WRITE_TOP: tl.constexpr = True,
):
    """Assemble the three nonzero 32x32 blocks; the caller pre-zeroes the
    top-right block once for the lifetime of its persistent inverse buffer."""
    i_g, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    r = tl.arange(0, 32)
    c = tl.arange(0, 32)
    off32 = r[:, None] * 32 + c[None, :]
    off_cb = (r[:, None] + 32) * 64 + c[None, :]
    off_shift_same = r[:, None] * 64 + c[None, :]
    odt = INVERSE.dtype.element_ty

    tile0 = (i_b * NT + i_g * BATCH) * H + i_h
    diag_base0 = tile0 * 2112
    mat_base0 = tile0 * 4096
    diag_step = H * 2112
    mat_step = H * 4096

    db = diag_base0
    mb = mat_base0
    a = tl.load(DIAG + db + off32)
    d = tl.load(DIAG + db + 1056 + off32)
    cb = tl.load(L_FULL + mb + off_cb)
    for j in tl.static_range(0, BATCH):
        if j + 1 < BATCH:
            db_n = db + diag_step
            mb_n = mb + mat_step
            a_n = tl.load(DIAG + db_n + off32)
            d_n = tl.load(DIAG + db_n + 1056 + off32)
            cb_n = tl.load(L_FULL + mb_n + off_cb)
        lo = _stitch_lo(L_FULL + mb, off32, d, cb, a)
        out_b = INVERSE + mb
        if WRITE_TOP:
            tl.store(out_b + off_shift_same, a.to(odt))
        tl.store(out_b + 32 * 64 + off_shift_same, lo.to(odt))
        if WRITE_TOP:
            tl.store(out_b + 32 * 64 + 32 + off_shift_same, d.to(odt))
        if j + 1 < BATCH:
            db = db_n
            mb = mb_n
            a = a_n
            d = d_n
            cb = cb_n


# ---------------------------------------------------------------------------
# Fold trim: aligned k_e / k_r materialisation
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T"])
def _fold_headfirst_stride_trim_aligned_kernel(
    k, r1, be1, ke, kr, T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, FACTOR_T: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    BATCH: tl.constexpr, CHUNK_MAJOR: tl.constexpr = False,
    NEG_KE: tl.constexpr = False,
):
    i_g, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    rep: tl.constexpr = H // Hg
    i_hg = i_h // rep

    rt = tl.arange(0, BT)
    rk = tl.arange(0, K)
    t0 = i_g * BATCH * BT

    factor_base = i_b * H * FACTOR_T + i_h * FACTOR_T + t0
    k_base = i_b * SKB + i_hg * SKH + t0 * SKT
    off_k = rt[:, None] * SKT + rk[None, :] * SKK
    if CHUNK_MAJOR:
        # [B,H,T,K] contiguous: each chunk tile is a row-major [BT,K] block
        # and BATCH chunks of the same head are adjacent in memory.
        out_base = i_bh * T * K + t0 * K
        out_step = BT * K
        off_out = rt[:, None] * K + rk[None, :]
    else:
        out_base = (i_b * T * H + i_h) * K + t0 * (H * K)
        out_step = BT * H * K
        off_out = rt[:, None] * (H * K) + rk[None, :]

    fj = factor_base + rt
    kb = k_base
    out_j = out_base + off_out
    b_r = tl.load(r1 + fj).to(tl.float32)
    b_be = tl.load(be1 + fj).to(tl.float32)
    if NEG_KE:
        b_be = -b_be
    b_k = tl.load(k + kb + off_k)
    for j in tl.static_range(0, BATCH):
        if j + 1 < BATCH:
            fj_n = fj + BT
            kb_n = kb + BT * SKT
            out_n = out_j + out_step
            b_r_n = tl.load(r1 + fj_n).to(tl.float32)
            b_be_n = tl.load(be1 + fj_n).to(tl.float32)
            if NEG_KE:
                b_be_n = -b_be_n
            b_k_n = tl.load(k + kb_n + off_k)
        tl.store(ke + out_j,
                 (b_k.to(tl.float32) * b_be[:, None]).to(ke.dtype.element_ty))
        tl.store(kr + out_j,
                 (b_k.to(tl.float32) * b_r[:, None]).to(kr.dtype.element_ty))
        if j + 1 < BATCH:
            fj = fj_n
            kb = kb_n
            out_j = out_n
            b_r = b_r_n
            b_be = b_be_n
            b_k = b_k_n


@triton.jit(do_not_specialize=["T", "BH0"])
def _fold_headfirst_stride_trim_aligned_slice_kernel(
    k, r1, be1, ke, kr, T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, FACTOR_T: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    BH0, BATCH: tl.constexpr, CHUNK_MAJOR: tl.constexpr = False,
    NEG_KE: tl.constexpr = False,
    HEAD_FAST: tl.constexpr = False,
):
    if HEAD_FAST:
        i_bh, i_g = tl.program_id(0), tl.program_id(1)
    else:
        i_g, i_bh = tl.program_id(0), tl.program_id(1)
    i_bh = i_bh + BH0
    i_b, i_h = i_bh // H, i_bh % H
    rep: tl.constexpr = H // Hg
    i_hg = i_h // rep

    rt = tl.arange(0, BT)
    rk = tl.arange(0, K)
    t0 = i_g * BATCH * BT

    factor_base = i_b * H * FACTOR_T + i_h * FACTOR_T + t0
    k_base = i_b * SKB + i_hg * SKH + t0 * SKT
    off_k = rt[:, None] * SKT + rk[None, :] * SKK
    if CHUNK_MAJOR:
        # [B,H,T,K] contiguous: each chunk tile is a row-major [BT,K] block
        # and BATCH chunks of the same head are adjacent in memory.
        out_base = i_bh * T * K + t0 * K
        out_step = BT * K
        off_out = rt[:, None] * K + rk[None, :]
    else:
        out_base = (i_b * T * H + i_h) * K + t0 * (H * K)
        out_step = BT * H * K
        off_out = rt[:, None] * (H * K) + rk[None, :]

    fj = factor_base + rt
    kb = k_base
    out_j = out_base + off_out
    b_r = tl.load(r1 + fj).to(tl.float32)
    b_be = tl.load(be1 + fj).to(tl.float32)
    if NEG_KE:
        b_be = -b_be
    b_k = tl.load(k + kb + off_k)
    for j in tl.static_range(0, BATCH):
        if j + 1 < BATCH:
            fj_n = fj + BT
            kb_n = kb + BT * SKT
            out_n = out_j + out_step
            b_r_n = tl.load(r1 + fj_n).to(tl.float32)
            b_be_n = tl.load(be1 + fj_n).to(tl.float32)
            if NEG_KE:
                b_be_n = -b_be_n
            b_k_n = tl.load(k + kb_n + off_k)
        tl.store(ke + out_j,
                 (b_k.to(tl.float32) * b_be[:, None]).to(ke.dtype.element_ty))
        tl.store(kr + out_j,
                 (b_k.to(tl.float32) * b_r[:, None]).to(kr.dtype.element_ty))
        if j + 1 < BATCH:
            fj = fj_n
            kb = kb_n
            out_j = out_n
            b_r = b_r_n
            b_be = b_be_n
            b_k = b_k_n
