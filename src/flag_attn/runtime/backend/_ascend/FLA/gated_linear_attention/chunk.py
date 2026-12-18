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

"""Fixed-length chunked GLA forward for Ascend."""

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cann.extension import extract_slice
except ImportError:
    extract_slice = None

# Without row extraction, use 64 keys to fit the gate tile in UB.
PREP_BK = 128 if extract_slice is not None else 64
GATE_BK = tl.constexpr(PREP_BK)

RCP_LN2 = tl.constexpr(1.4426950216)
BT = 64
BC = 16
# Cap the log2 exponent for masked query rows to avoid overflow.
PANEL_LOG_MAX = tl.constexpr(100.0)
WIDE_LOG_SPAN_MAX = tl.constexpr(60.0)
BK = 64
BK_W = 256
BV = 256
STATE_BK = 128
STATE_BV = 128
MAX_HEAD_DIM = 512
MAX_PROGRAMS = 1024
# Limit scratch space for fixed-length launches.
FIXED_MAX_PROGRAMS = 512


def _chunks_per_launch(
    programs: int,
    nt: int,
    max_programs: int | None = None,
) -> int:
    budget = MAX_PROGRAMS if max_programs is None else max_programs
    groups = max(1, triton.cdiv(programs, budget))
    return triton.cdiv(nt, groups)


@triton.jit
def exp2(x):
    return tl.exp2(x.to(tl.float32))


def _state_tiles(
    K: int,
    V: int,
) -> tuple[int, int]:
    return min(STATE_BK, triton.next_power_of_2(K)), min(STATE_BV, triton.next_power_of_2(V))


@triton.jit(do_not_specialize=["T"])
def chunk_gla_fwd_cumsum_kernel(
    g,
    g_cum,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    """Compute the inclusive per-chunk gate sum in log2 units."""
    i_t = tl.program_id(0)
    i_k = tl.program_id(1)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    m = (o_t[:, None] < T) & (o_k[None, :] < K)

    off = i_b * T * H * K + i_h * K
    b_g = tl.load(g + off + o_t[:, None] * (H * K) + o_k[None, :], mask=m, other=0.0)
    b_g = tl.cumsum(b_g.to(tl.float32) * RCP_LN2, axis=0)
    tl.store(g_cum + off + o_t[:, None] * (H * K) + o_k[None, :], b_g, mask=m)


@triton.jit
def _wide_operand_safe(x):
    """Biased exponents 67 and 187 encode the bounds for [2^-60, 2^60)."""
    if x.dtype == tl.float16:
        magnitude = x.to(tl.uint16, bitcast=True) & 0x7fff
        return magnitude < 0x7c00
    elif x.dtype == tl.bfloat16:
        magnitude = x.to(tl.uint16, bitcast=True) & 0x7fff
        return (magnitude == 0) | ((magnitude >= (67 << 7)) & (magnitude < (187 << 7)))
    else:
        magnitude = x.to(tl.int32, bitcast=True) & 0x7fffffff
        return (magnitude == 0) | ((magnitude >= (67 << 23)) & (magnitude < (187 << 23)))


@triton.jit
def _wide_block_unsafe(
    q,
    k,
    offsets,
    mask,
):
    b_q = tl.load(q + offsets, mask=mask, other=0.0)
    b_k = tl.load(k + offsets, mask=mask, other=0.0)
    unsafe = mask & ~(_wide_operand_safe(b_q) & _wide_operand_safe(b_k))
    return tl.max(tl.max(unsafe.to(tl.float32), axis=0), axis=0).to(tl.int32)


@triton.jit(do_not_specialize=["T"])
def chunk_gla_fwd_cumsum_wide_kernel(
    q,
    k,
    g,
    g_cum,
    wide_ok,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    FULL: tl.constexpr = False,
):
    """Compute cumulative gates and whole-chunk dot eligibility per head."""
    i_t = tl.program_id(1)
    i_bh = tl.program_id(0).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    o_t = i_t * BT + tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    if FULL:
        m = tl.full((BT, BK), True, tl.int1)
    else:
        m = (o_t[:, None] < T) & (o_k[None, :] < K)
    off = i_b * T * H * K + i_h * K + o_t[:, None] * (H * K) + o_k[None, :]
    b_g = tl.load(g + off, mask=m, other=0.0).to(tl.float32)
    b_g = tl.cumsum(b_g * RCP_LN2, axis=0)
    tl.store(g_cum + off, b_g, mask=m)

    if FULL:
        b_ref = tl.reshape(extract_slice(b_g, [BT // 2, 0], [1, BK], [1, 1]), (BK,))
        span = tl.max(tl.max(tl.abs(b_g - b_ref[None, :]), axis=0), axis=0)
    else:
        mid = tl.minimum(BT // 2, T - 1 - i_t * BT)
        b_ref = tl.sum(tl.where(tl.arange(0, BT)[:, None] == mid, b_g, 0.0), axis=0)
        span = tl.max(tl.max(tl.where(m, tl.abs(b_g - b_ref[None, :]), 0.0), axis=0), axis=0)
    p_flag = wide_ok + (i_b * tl.cdiv(T, BT) + i_t) * H + i_h
    if span <= WIDE_LOG_SPAN_MAX:
        # Nonzero BF16 and FP32 operands need exponent headroom for gate scaling.
        if q.dtype.element_ty == tl.float32 or k.dtype.element_ty == tl.float32:
            # Scan 64 FP32 keys at a time to fit alongside the cumulative gates in UB.
            any_unsafe = tl.full((), 0, tl.int32)
            for i_k in range(tl.cdiv(K, 64)):
                cols = i_k * 64 + tl.arange(0, 64)
                op_mask = (o_t[:, None] < T) & (cols[None, :] < K)
                offsets = i_b * T * H * K + i_h * K + o_t[:, None] * (H * K) + cols[None, :]
                any_unsafe = tl.maximum(any_unsafe, _wide_block_unsafe(q, k, offsets, op_mask))
        else:
            any_unsafe = _wide_block_unsafe(q, k, off, m)
        tl.store(p_flag, any_unsafe == 0)
        return
    tl.store(p_flag, False)


@triton.jit(do_not_specialize=["T"])
def _prepare_gates(
    q,
    k,
    g,
    g_cum,
    qg,
    kg,
    ok,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    """Prepare gated keys for the state scan and optional queries for the output."""
    ik = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    it = tl.program_id(2)
    t = it * BT + tl.arange(0, BT)
    j = ik * BK + tl.arange(0, BK)
    off = ((bh // H * T + t[:, None]) * H + bh % H) * K + j[None, :]
    bg = tl.load(g + off).to(tl.float32)
    cg = tl.cumsum(bg * RCP_LN2, axis=0)
    tl.store(g_cum + off, cg)
    bq = tl.load(q + off)
    if qg is not None:
        tl.store(qg + off, (bq * exp2(cg) * scale).to(tl.bfloat16))
    if BK == 128:
        last = tl.reshape(extract_slice(cg, [BT - 1, 0], [1, BK], [1, 1]), (BK,))
    else:
        last = tl.sum(tl.where(tl.arange(0, BT)[:, None] == BT - 1, cg, 0.0), axis=0)
    bk = tl.load(k + off)
    tl.store(kg + off, (bk * exp2(last[None, :] - cg)).to(tl.bfloat16))

    if BK == 128:
        mid = tl.reshape(extract_slice(cg, [BT // 2, 0], [1, BK], [1, 1]), (BK,))
    else:
        mid = tl.sum(tl.where(tl.arange(0, BT)[:, None] == BT // 2, cg, 0.0), axis=0)
    span = tl.max(tl.max(tl.abs(cg - mid[None, :]), axis=0), axis=0)
    bad = ~(_wide_operand_safe(bq) & _wide_operand_safe(bk))
    safe = (span <= WIDE_LOG_SPAN_MAX) & (tl.max(tl.max(bad.to(tl.float32), axis=0), axis=0) == 0)
    if K == BK:
        tl.store(ok + (bh // H * (T // BT) + it) * H + bh % H, safe)
    else:
        tl.store(ok + (bh * (T // BT) + it) * tl.cdiv(K, BK) + ik, safe)


@triton.jit(do_not_specialize=["T", "NT"])
def chunk_gla_fwd_h_kernel(
    k,
    v,
    g_cum,
    h,
    h0,
    ht,
    T,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    FAST_BF16: tl.constexpr,
    PREPARED: tl.constexpr,
):
    """Store the state entering each chunk."""
    i_k = tl.program_id(0)
    i_v = tl.program_id(1)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_h = m_k[:, None] & m_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        p_h0 = h0 + i_bh * K * V
        if STATE_V_FIRST:
            b_h = tl.trans(
                tl.load(p_h0 + o_v[:, None].to(tl.int64) * K + o_k[None, :], mask=m_v[:, None] & m_k[None, :],
                        other=0.0))
        else:
            b_h = tl.load(p_h0 + o_k[:, None].to(tl.int64) * V + o_v[None, :], mask=m_h, other=0.0)
        b_h = b_h.to(tl.float32)

    base_k = i_b * T * H * K + i_h * K
    base_v = i_b * T * H * V + i_h * V
    # Only the incoming state of the last chunk is needed for stateless inference.
    for i_t in range(NT - (1 if FAST_BF16 else 0)):
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_kt = m_k[:, None] & m_t[None, :]
        m_tv = m_t[:, None] & m_v[None, :]

        o_h = ((i_b * NT + i_t) * H + i_h) * K * V
        if STATE_V_FIRST:
            p_h = h + o_h + o_v[:, None].to(tl.int64) * K + o_k[None, :]
            tl.store(p_h, tl.trans(b_h).to(h.dtype.element_ty),
                     mask=m_v[:, None] & m_k[None, :])
        else:
            p_h = h + o_h + o_k[:, None].to(tl.int64) * V + o_v[None, :]
            tl.store(p_h, b_h.to(h.dtype.element_ty), mask=m_h)

        last_idx = i_t * BT + BT - 1
        last_idx = tl.where(last_idx < T, last_idx, T - 1)
        b_gl = tl.load(g_cum + base_k + last_idx * (H * K) + o_k, mask=m_k, other=0.0)
        b_k = tl.load(k + base_k + o_t[None, :] * (H * K) + o_k[:, None], mask=m_kt, other=0.0)
        b_v = tl.load(v + base_v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
        if PREPARED:
            b_h = tl.dot(b_k, b_v) + b_h * exp2(b_gl)[:, None]
        else:
            b_g = tl.load(g_cum + base_k + o_t[None, :] * (H * K) + o_k[:, None], mask=m_kt, other=0.0)
            b_h = b_h * exp2(b_gl)[:, None]
            b_ke = b_k.to(tl.float32) * exp2(b_gl[:, None] - b_g)
            if FAST_BF16:
                b_h = tl.dot(b_ke.to(tl.bfloat16), b_v, b_h)
            else:
                b_h = tl.dot(b_ke, b_v.to(tl.float32), b_h)

    if FAST_BF16:
        last_h = ((i_b * NT + NT - 1) * H + i_h) * K * V
        tl.store(h + last_h + o_k[:, None].to(tl.int64) * V + o_v[None, :],
                 b_h.to(h.dtype.element_ty), mask=m_h)
    if STORE_FINAL_STATE:
        p_ht = ht + i_bh * K * V
        if STATE_V_FIRST:
            tl.store(p_ht + o_v[:, None].to(tl.int64) * K + o_k[None, :], tl.trans(b_h),
                     mask=m_v[:, None] & m_k[None, :])
        else:
            tl.store(p_ht + o_k[:, None].to(tl.int64) * V + o_v[None, :], b_h, mask=m_h)


@triton.jit(do_not_specialize=["T", "I_T_LO"])
def chunk_gla_fwd_A_kernel(
    wide_tiles,
    q,
    k,
    g_cum,
    A,
    scale,
    T,
    I_T_LO,
    BH: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
):
    if BH:
        for task in range(tl.program_id(0), (T // BT) * BH, tl.num_programs(0)):
            i_t = task // BH
            i_bh = (task % BH).to(tl.int64)
            _chunk_gla_A_tile(wide_tiles, q, k, g_cum, A, scale, T, i_t, i_bh, H, K, BT, BC, BK)
    else:
        i_t = tl.program_id(1) + I_T_LO
        i_bh = tl.program_id(0).to(tl.int64)
        _chunk_gla_A_tile(wide_tiles, q, k, g_cum, A, scale, T, i_t, i_bh, H, K, BT, BC, BK)


@triton.jit
def _chunk_gla_A_tile(
    wide_tiles,
    q,
    k,
    g_cum,
    A,
    scale,
    T,
    i_t,
    i_bh,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
):
    """Use the chunk or panel midpoint as the common exponent reference for Q and K."""
    i_b, i_h = i_bh // H, i_bh % H

    o_j = tl.arange(0, BT)
    o_t = i_t * BT + o_j
    o_r = tl.arange(0, BC)
    m_t = o_t < T
    base_k = i_b * T * H * K + i_h * K

    if wide_tiles is not None:
        # A whole-chunk dot requires every key tile to pass the range check.
        valid = tl.full((), 1, tl.int32)
        for j in tl.static_range(K // GATE_BK):
            valid = tl.minimum(valid, tl.load(wide_tiles + (i_bh * (T // BT) + i_t) * (K // GATE_BK) + j))
    else:
        valid = tl.full((), 0, tl.int32)
    if valid != 0:
        acc = tl.zeros([BT, BT], tl.float32)
        for block in range(tl.cdiv(K, 128)):
            cols = block * 128 + tl.arange(0, 128)
            offsets = base_k + o_t[:, None] * (H * K) + cols[None, :]
            mask = m_t[:, None] & (cols[None, :] < K)
            q0 = tl.load(q + offsets, mask, 0.0)
            k0 = tl.load(k + offsets, mask, 0.0)
            g0 = tl.load(g_cum + offsets, mask, 0.0)
            mid = tl.minimum(i_t * BT + BT // 2, T - 1)
            ref = tl.load(g_cum + base_k + mid * (H * K) + cols, cols < K, 0.0)
            diff = g0 - ref[None, :]
            q1 = q0.to(tl.float32) * exp2(diff)
            k1 = k0.to(tl.float32) * exp2(-diff)
            acc = tl.dot(q1, tl.trans(k1), acc)
        acc = tl.where(o_j[:, None] >= o_j[None, :], acc * scale, 0.0)
        dst = A + (i_b * T + o_t)[:, None] * (H * BT) + i_h * BT + o_j[None, :]
        tl.store(dst, acc, mask=m_t[:, None])
    else:
        for i_p in tl.static_range(BT // BC):
            c0 = i_t * BT + i_p * BC
            if c0 < T:
                o_c = c0 + o_r
                m_c = o_c < T
                c_last = tl.minimum(c0 + BC - 1, T - 1)
                # Mask earlier queries before exponentiation to avoid overflow above the panel.
                m_q = m_t & (o_t >= c0)
                b_A = tl.zeros([BT, BC], dtype=tl.float32)
                for i_k in range(tl.cdiv(K, BK)):
                    o_k = i_k * BK + tl.arange(0, BK)
                    m_k = o_k < K
                    # Center the log range even when a single gate drops sharply.
                    first = tl.load(g_cum + base_k + c0 * (H * K) + o_k, mask=m_k, other=0.0)
                    last = tl.load(g_cum + base_k + c_last * (H * K) + o_k, mask=m_k, other=0.0)
                    b_ref = (first + last) * 0.5
                    b_q = tl.load(q + base_k + o_t[:, None] * (H * K) + o_k[None, :],
                                  mask=m_q[:, None] & m_k[None, :], other=0.0)
                    b_g = tl.load(g_cum + base_k + o_t[:, None] * (H * K) + o_k[None, :],
                                  mask=m_q[:, None] & m_k[None, :], other=0.0)
                    b_qg = b_q.to(tl.float32) * exp2(tl.minimum(b_g - b_ref[None, :], PANEL_LOG_MAX))
                    b_kt = tl.load(k + base_k + o_c[None, :] * (H * K) + o_k[:, None],
                                   mask=m_k[:, None] & m_c[None, :], other=0.0)
                    b_gt = tl.load(g_cum + base_k + o_c[None, :] * (H * K) + o_k[:, None],
                                   mask=m_k[:, None] & m_c[None, :], other=0.0)
                    b_kg = b_kt.to(tl.float32) * exp2(b_ref[:, None] - b_gt)
                    b_A = tl.dot(b_qg, b_kg, b_A)
                b_A = tl.where(o_t[:, None] >= o_c[None, :], b_A * scale, 0.0)
                p_A = A + (i_b * T + o_t)[:, None] * (H * BT) + i_h * BT + (o_c - i_t * BT)[None, :]
                tl.store(p_A, b_A, mask=m_t[:, None])


@triton.jit(do_not_specialize=["T", "NT", "I_T_LO"])
def chunk_gla_fwd_o_kernel(
    q,
    v,
    g_cum,
    h,
    A,
    o,
    scale,
    T,
    NT,
    I_T_LO,
    BH: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    PREPARED: tl.constexpr,
):
    if BH:
        NV: tl.constexpr = V // BV
        for task in range(tl.program_id(0), NT * BH * NV, tl.num_programs(0)):
            i_v = task % NV
            i_t = task // (BH * NV)
            i_bh = (task // NV % BH).to(tl.int64)
            _chunk_gla_o_tile(
                q, v, g_cum, h, A, o, scale, T, NT, i_t, i_bh,
                i_v, H, K, V, BT, BK, BV, STATE_V_FIRST, PREPARED,
            )
    else:
        i_v = tl.program_id(0)
        i_t = tl.program_id(2) + I_T_LO
        i_bh = tl.program_id(1).to(tl.int64)
        _chunk_gla_o_tile(
            q, v, g_cum, h, A, o, scale, T, NT, i_t, i_bh,
            i_v, H, K, V, BT, BK, BV, STATE_V_FIRST, PREPARED,
        )


@triton.jit
def _chunk_gla_o_tile(
    q,
    v,
    g_cum,
    h,
    A,
    o,
    scale,
    T,
    NT,
    i_t,
    i_bh,
    i_v,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    PREPARED: tl.constexpr,
):
    """o = scale * (q * exp2(g_cum)) @ h_prev + A @ v."""
    i_b, i_h = i_bh // H, i_bh % H

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]

    base_q = i_b * T * H * K + i_h * K
    base_v = i_b * T * H * V + i_h * V
    o_h = ((i_b * NT + i_t) * H + i_h) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        b_q = tl.load(q + base_q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        if PREPARED:
            b_qg = b_q
        else:
            b_g = tl.load(g_cum + base_q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
            b_qg = b_q * exp2(b_g) * scale
        if STATE_V_FIRST:
            b_h = tl.load(h + o_h + o_v[:, None].to(tl.int64) * K + o_k[None, :],
                          mask=m_v[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_o = tl.dot(b_qg, tl.trans(b_h), b_o)
        else:
            b_h = tl.load(h + o_h + o_k[:, None].to(tl.int64) * V + o_v[None, :],
                          mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            if PREPARED:
                b_o = tl.dot(b_qg, b_h.to(tl.bfloat16), b_o)
            else:
                b_o = tl.dot(b_qg, b_h, b_o)

    m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
    b_A = tl.load(A + (i_b * T + o_t)[:, None] * (H * BT) + i_h * BT + tl.arange(0, BT)[None, :],
                  mask=m_t[:, None] & m_s, other=0.0)
    b_v = tl.load(v + base_v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
    b_o = tl.dot(tl.where(m_s, b_A, 0.0), b_v.to(tl.float32), b_o)
    tl.store(o + base_v + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_tv)


@triton.jit
def _chunk_gla_A_panel(
    q,
    k,
    g_cum,
    scale,
    T,
    base_k,
    i_t,
    i_p,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
):
    o_t = i_t * BT + tl.arange(0, BT)
    o_r = tl.arange(0, BC)
    m_t = o_t < T
    c0 = i_t * BT + i_p * BC
    o_c = c0 + o_r
    m_c = o_c < T
    c_last = tl.minimum(c0 + BC - 1, T - 1)
    # Mask earlier queries before exponentiation to avoid overflow above the panel.
    m_q = m_t & (o_t >= c0)
    b_A = tl.zeros([BT, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        # Center the log range even when a single gate drops sharply.
        first = tl.load(g_cum + base_k + c0 * (H * K) + o_k, mask=m_k, other=0.0)
        last = tl.load(g_cum + base_k + c_last * (H * K) + o_k, mask=m_k, other=0.0)
        b_ref = (first + last) * 0.5
        b_q = tl.load(q + base_k + o_t[:, None] * (H * K) + o_k[None, :],
                      mask=m_q[:, None] & m_k[None, :], other=0.0)
        b_g = tl.load(g_cum + base_k + o_t[:, None] * (H * K) + o_k[None, :],
                      mask=m_q[:, None] & m_k[None, :], other=0.0)
        b_qg = b_q.to(tl.float32) * exp2(tl.minimum(b_g - b_ref[None, :], PANEL_LOG_MAX))
        b_kt = tl.load(k + base_k + o_c[None, :] * (H * K) + o_k[:, None],
                       mask=m_k[:, None] & m_c[None, :], other=0.0)
        b_gt = tl.load(g_cum + base_k + o_c[None, :] * (H * K) + o_k[:, None],
                       mask=m_k[:, None] & m_c[None, :], other=0.0)
        b_kg = b_kt.to(tl.float32) * exp2(b_ref[:, None] - b_gt)
        b_A = tl.dot(b_qg, b_kg, b_A)
    b_A = tl.where(o_t[:, None] >= o_c[None, :], b_A * scale, 0.0)
    return b_A


@triton.jit
def _chunk_gla_wide_output(
    q,
    k,
    v,
    g_cum,
    A,
    scale,
    T,
    i_t,
    i_bh,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BKA: tl.constexpr,
    BV: tl.constexpr,
    SAVE_A: tl.constexpr,
):
    i_b, i_h = i_bh // H, i_bh % H
    o_t = i_t * BT + tl.arange(0, BT)
    o_v = tl.arange(0, BV)
    m_t = o_t < T
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    base_k = i_b * T * H * K + i_h * K
    base_v = i_b * T * H * V + i_h * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    o_k = tl.arange(0, BKA)
    mk = o_k < K
    mt = m_t[:, None] & mk[None, :]
    b_ref = tl.load(g_cum + base_k + tl.minimum(i_t * BT + BT // 2, T - 1) * (H * K) + o_k, mask=mk, other=0.0)
    bg = tl.load(g_cum + base_k + o_t[:, None] * (H * K) + o_k[None, :], mask=mt, other=0.0)
    qq = tl.load(q + base_k + o_t[:, None] * (H * K) + o_k[None, :], mask=mt, other=0.0).to(tl.float32)
    kk = tl.load(k + base_k + o_t[:, None] * (H * K) + o_k[None, :], mask=mt, other=0.0).to(tl.float32)
    qg = qq * exp2(bg - b_ref[None, :])
    kg = kk * exp2(b_ref[None, :] - bg)
    b_A = tl.dot(qg, tl.trans(kg))
    rr = tl.arange(0, BT)
    b_A = tl.where(rr[:, None] >= rr[None, :], b_A * scale, 0.0)
    if SAVE_A:
        p_A = A + (i_b * T + o_t)[:, None] * (H * BT) + i_h * BT + rr[None, :]
        tl.store(p_A, b_A, mask=m_t[:, None])
    vv = tl.load(v + base_v + o_t[:, None] * (H * V) + o_v[None, :],
                 mask=m_tv, other=0.0).to(tl.float32)
    b_o = tl.dot(b_A, vv, b_o)
    return b_o


@triton.jit
def _chunk_gla_panel_output(
    q,
    k,
    v,
    g_cum,
    A,
    scale,
    T,
    i_t,
    i_bh,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BKA: tl.constexpr,
    BV: tl.constexpr,
    SAVE_A: tl.constexpr,
):
    i_b, i_h = i_bh // H, i_bh % H
    o_t = i_t * BT + tl.arange(0, BT)
    o_v = tl.arange(0, BV)
    m_t = o_t < T
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    base_k = i_b * T * H * K + i_h * K
    base_v = i_b * T * H * V + i_h * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_p in range(BT // BC):
        b_A = _chunk_gla_A_panel(q, k, g_cum, scale, T, base_k, i_t, i_p, H, K, BT, BC, BKA)
        o_c = i_t * BT + i_p * BC + tl.arange(0, BC)
        if SAVE_A:
            p_A = A + (i_b * T + o_t)[:, None] * (H * BT) + i_h * BT + (o_c - i_t * BT)[None, :]
            tl.store(p_A, b_A, mask=m_t[:, None])
        b_v = tl.load(v + base_v + o_c[:, None] * (H * V) + o_v[None, :],
                      mask=(o_c[:, None] < T) & m_v[None, :], other=0.0)
        b_o = tl.dot(b_A, b_v.to(tl.float32), b_o)
    return b_o


@triton.jit
def _chunk_gla_inter_output(
    b_o,
    q,
    g_cum,
    h,
    scale,
    T,
    NT,
    i_t,
    i_bh,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    FAST_BF16: tl.constexpr,
):
    i_b, i_h = i_bh // H, i_bh % H
    o_t = i_t * BT + tl.arange(0, BT)
    o_v = tl.arange(0, BV)
    m_t = o_t < T
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    base_k = i_b * T * H * K + i_h * K
    base_q = base_k
    base_v = i_b * T * H * V + i_h * V
    o_h = ((i_b * NT + i_t) * H + i_h) * K * V

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        b_q = tl.load(q + base_q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_g = tl.load(g_cum + base_q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_qg = b_q * exp2(b_g) * scale
        if STATE_V_FIRST:
            b_h = tl.load(h + o_h + o_v[:, None].to(tl.int64) * K + o_k[None, :],
                          mask=m_v[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_o = tl.dot(b_qg, tl.trans(b_h), b_o)
        else:
            b_h = tl.load(h + o_h + o_k[:, None].to(tl.int64) * V + o_v[None, :],
                          mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            if FAST_BF16:
                b_o = tl.dot(b_qg.to(tl.bfloat16), b_h.to(tl.bfloat16), b_o)
            else:
                b_o = tl.dot(b_qg, b_h, b_o)


    return b_o


@triton.jit(do_not_specialize=["T", "NT", "I_T_LO"])
def chunk_gla_fwd_Ao_kernel(
    q,
    k,
    v,
    g_cum,
    h,
    A,
    o,
    wide_ok,
    scale,
    T,
    NT,
    I_T_LO,
    BH: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BKA: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SAVE_A: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    FAST_BF16: tl.constexpr,
):
    if BH:
        for task in range(tl.program_id(0), NT * BH, tl.num_programs(0)):
            i_t = task // BH
            i_bh = (task % BH).to(tl.int64)
            _chunk_gla_Ao_tile(
                q, k, v, g_cum, h, A, o, wide_ok, scale, T, NT, i_t, i_bh,
                H, K, V, BT, BC, BKA, BK, BV, SAVE_A, STATE_V_FIRST, FAST_BF16,
            )
    else:
        i_t = tl.program_id(1) + I_T_LO
        i_bh = tl.program_id(0).to(tl.int64)
        _chunk_gla_Ao_tile(
            q, k, v, g_cum, h, A, o, wide_ok, scale, T, NT, i_t, i_bh,
            H, K, V, BT, BC, BKA, BK, BV, SAVE_A, STATE_V_FIRST, FAST_BF16,
        )


@triton.jit
def _chunk_gla_Ao_tile(
    q,
    k,
    v,
    g_cum,
    h,
    A,
    o,
    wide_ok,
    scale,
    T,
    NT,
    i_t,
    i_bh,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BKA: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SAVE_A: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    FAST_BF16: tl.constexpr,
):
    """Keep stores separate because CANN 9.1 cannot merge the mixed-core accumulators."""
    i_b, i_h = i_bh // H, i_bh % H
    o_t = i_t * BT + tl.arange(0, BT)
    o_v = tl.arange(0, BV)
    m_t = o_t < T
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    base_v = i_b * T * H * V + i_h * V

    use_wide = tl.load(wide_ok + (i_b * NT + i_t) * H + i_h)
    if use_wide:
        b_o = _chunk_gla_wide_output(
            q, k, v, g_cum, A, scale, T, i_t, i_bh,
            H, K, V, BT, BKA, BV, SAVE_A,
        )
        b_o = _chunk_gla_inter_output(
            b_o, q, g_cum, h, scale, T, NT, i_t, i_bh,
            H, K, V, BT, BK, BV, STATE_V_FIRST, FAST_BF16,
        )
        tl.store(o + base_v + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_tv)
    else:
        b_o = _chunk_gla_panel_output(
            q, k, v, g_cum, A, scale, T, i_t, i_bh,
            H, K, V, BT, BC, BKA, BV, SAVE_A,
        )
        b_o = _chunk_gla_inter_output(
            b_o, q, g_cum, h, scale, T, NT, i_t, i_bh,
            H, K, V, BT, BK, BV, STATE_V_FIRST, FAST_BF16,
        )
        tl.store(o + base_v + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_tv)


def _use_fused_output(
    K: int,
    V: int,
    T: int,
    bt: int = BT,
) -> bool:
    return K == V == 128 and T >= 1024 and bt == BT


def chunk_gla_fwd_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int | None = None,
    return_intermediates: bool = False,
):
    """Compute fixed-length chunked GLA with per-key gates in natural log units.

    q, k and g have shape [B, T, H, K]. v and o have shape [B, T, H, V].
    States use FP32 and shape [B, H, K, V], or [B, H, V, K] with state_v_first.
    Return (o, ht), with ht=None unless output_final_state is set.
    With return_intermediates, also return g_cum and A in FP32 and h in the input dtype.
    """
    if cu_seqlens is not None or cu_seqlens_cpu is not None:
        raise NotImplementedError("chunk_gla_fwd_chunked does not support variable-length inputs yet.")
    assert q.shape == k.shape == g.shape, "q, k, g must have the same shape."
    assert v.shape[:3] == q.shape[:3], "v must share batch, sequence and head dimensions."
    B, T, H, K = q.shape
    V = v.shape[-1]
    if K > MAX_HEAD_DIM or V > MAX_HEAD_DIM:
        raise ValueError(f"chunked GLA supports K,V <= {MAX_HEAD_DIM}, got K={K}, V={V}.")
    if initial_state is not None:
        assert initial_state.dtype == torch.float32, "initial_state must be in float32."
    if scale is None:
        scale = K ** -0.5
    bt = chunk_size if chunk_size is not None else min(BT, max(BC, triton.next_power_of_2(T)))
    bt = (bt + BC - 1) // BC * BC
    assert chunk_size is None or bt == chunk_size, f"chunk_size must be a multiple of {BC}, got {chunk_size}."
    assert BC <= bt <= BT, f"chunk_size must be in [{BC}, {BT}], got {bt}."
    nt = triton.cdiv(T, bt)

    fast_bf16 = (
        not return_intermediates and not output_final_state and initial_state is None
        and not state_v_first and bt == BT and T >= BT and T % BT == 0
        and K == V and K >= BT and K == triton.next_power_of_2(K)
        and q.dtype == k.dtype == v.dtype == g.dtype == torch.bfloat16
    )
    # Narrow panels limit the exponent range under steep gate decay.
    panel = BC // 2 if fast_bf16 else BC
    prepared = fast_bf16 and (
        K > STATE_BK or (K == STATE_BK == PREP_BK and nt > 1)
    )
    bkc = min(STATE_BK if fast_bf16 else BK, triton.next_power_of_2(K))
    bkw = min(BK_W, triton.next_power_of_2(K))
    state_shape = (V, K) if state_v_first else (K, V)
    h = torch.empty((B, nt, H, *state_shape), device=q.device, dtype=q.dtype)
    g_cum = torch.empty((B, T, H, K), device=q.device, dtype=torch.float32)
    fused_output = _use_fused_output(K, V, T, bt) or (fast_bf16 and K <= STATE_BK)
    wide_ok = torch.empty((B, nt, H), device=q.device, dtype=torch.bool) if fused_output else None
    A = None
    if not fused_output or return_intermediates:
        A = torch.empty((B, T, H, bt), device=q.device, dtype=torch.float32)
    o = torch.empty_like(v)
    ht = None
    if output_final_state:
        ht = torch.empty((B, H, *state_shape), device=q.device, dtype=torch.float32)

    wide_tiles = None
    qg, kg = q, k
    if prepared:
        # Gated keys are consumed by the state scan before the output is written.
        kg = o
        qg = None if fused_output else torch.empty_like(q)
        if not fused_output:
            wide_tiles = torch.empty((B * H, nt, K // PREP_BK), device=q.device, dtype=torch.int32)
        _prepare_gates[(K // PREP_BK, B * H, nt)](
            q,
            k,
            g,
            g_cum,
            qg,
            kg,
            wide_ok if fused_output else wide_tiles,
            scale,
            T,
            H,
            K,
            bt,
            PREP_BK,
        )
    elif fused_output:
        chunk_gla_fwd_cumsum_wide_kernel[(B * H, nt)](
            q=q, k=k, g=g, g_cum=g_cum, wide_ok=wide_ok, T=T,
            H=H, K=K, BT=bt, BK=bkw,
            FULL=fast_bf16 and extract_slice is not None,
        )
    else:
        chunk_gla_fwd_cumsum_kernel[(nt, triton.cdiv(K, bkw), B * H)](
            g=g,
            g_cum=g_cum,
            T=T,
            H=H,
            K=K,
            BT=bt,
            BK=bkw,
        )


    bk, bv = _state_tiles(K, V)
    if prepared:
        bv = min(BV, V)
    chunk_gla_fwd_h_kernel[(triton.cdiv(K, bk), triton.cdiv(V, bv), B * H)](
        k=kg,
        v=v,
        g_cum=g_cum,
        h=h,
        h0=initial_state,
        ht=ht,
        T=T,
        NT=nt,
        H=H,
        K=K,
        V=V,
        BT=bt,
        BK=bk,
        BV=bv,
        USE_INITIAL_STATE=initial_state is not None,
        STORE_FINAL_STATE=ht is not None,
        FAST_BF16=fast_bf16, PREPARED=prepared,
        STATE_V_FIRST=state_v_first,
    )

    # Use one program per Cube core to process successive tiles when BH is nonzero.
    bh = B * H if fast_bf16 and K >= STATE_BK else 0
    if bh:
        cores = triton.runtime.driver.active.utils.get_device_properties(q.device.index)["num_aicore"]
    if fused_output:
        cpb = nt if bh else _chunks_per_launch(nt * B * H, nt, FIXED_MAX_PROGRAMS)
        for i_lo in range(0, nt, cpb):
            grid = (min(cores, nt * bh),) if bh else (B * H, min(cpb, nt - i_lo))
            chunk_gla_fwd_Ao_kernel[grid](
                BH=bh,
                q=q, k=k, v=v, g_cum=g_cum, h=h, A=A, o=o, wide_ok=wide_ok,
                scale=scale, T=T, NT=nt, I_T_LO=i_lo,
                H=H, K=K, V=V, BT=bt, BC=panel, BKA=bkw, BK=bkc, BV=bkw,
                FAST_BF16=fast_bf16,
                SAVE_A=return_intermediates, STATE_V_FIRST=state_v_first,
            )
    else:
        cpb = nt if bh else _chunks_per_launch(nt * B * H, nt, FIXED_MAX_PROGRAMS)
        for i_lo in range(0, nt, cpb):
            grid = (min(cores, nt * bh),) if bh else (B * H, min(cpb, nt - i_lo))
            chunk_gla_fwd_A_kernel[grid](
                BH=bh,
                wide_tiles=wide_tiles,
                q=q,
                k=k,
                g_cum=g_cum,
                A=A,
                scale=scale,
                T=T,
                I_T_LO=i_lo,
                H=H,
                K=K,
                BT=bt,
                BC=panel,
                BK=bkw,
            )

        bov = min(BV, triton.next_power_of_2(V))
        n_vo = triton.cdiv(V, bov)
        cpb = nt if bh else _chunks_per_launch(n_vo * nt * B * H, nt, FIXED_MAX_PROGRAMS)
        for i_lo in range(0, nt, cpb):
            grid = (min(cores, nt * bh * n_vo),) if bh else (n_vo, B * H, min(cpb, nt - i_lo))
            chunk_gla_fwd_o_kernel[grid](
                BH=bh,
                q=qg,
                PREPARED=prepared,
                v=v,
                g_cum=g_cum,
                h=h,
                A=A,
                o=o,
                scale=scale,
                T=T,
                NT=nt,
                I_T_LO=i_lo,
                H=H,
                K=K,
                V=V,
                BT=bt,
                BK=bkc,
                BV=bov,
                STATE_V_FIRST=state_v_first,
            )

    if return_intermediates:
        return o, ht, {"g_cum": g_cum, "h": h, "A": A}
    return o, ht
