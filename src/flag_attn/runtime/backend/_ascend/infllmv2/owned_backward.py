# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""One complete KV owner reduction, with no conflicting gradient writers.

Used for every ``max_q <= 128``; above that the split-task backward
accumulates dK/dV with FP32 atomics.
"""

import triton
import triton.language as tl


@triton.jit
def _dkdv_tile(
    Q,
    DO,
    LSE,
    Delta,
    Queries,
    k,
    v,
    dk,
    dv,
    owner,
    qs,
    k_len,
    q_len,
    hk,
    offset,
    end,
    m,
    d,
    start_token,
    pos,
    valid_n,
    HQ: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    D: tl.constexpr,
    MAX_Q: tl.constexpr,
    M: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    head = hk * G + m % GP
    slot = offset + m // GP
    multiplicity = tl.load(Queries + owner * MAX_Q + slot, slot < end, 0)
    active = (slot < end) & (m % GP < G) & (multiplicity > 0)
    visible = k_len - q_len + slot + 1
    if CAUSAL:
        active = active & (visible > start_token)
    row = qs + tl.where(active, slot, 0)
    lse = tl.load(LSE + row * HQ + head, active, other=float("-inf"))
    active = active & (lse != float("-inf"))
    delta = tl.load(Delta + row * HQ + head, active, 0)
    qoff = (row[:, None] * HQ + head[:, None]) * D + d[None, :]
    read = active[:, None] & (d[None, :] < D)
    q = tl.load(Q + qoff, read, 0)
    do = tl.load(DO + qoff, read, 0)
    valid = active[:, None] & valid_n[None, :]
    if CAUSAL:
        valid = valid & (pos[None, :] < visible[:, None])
    logits = tl.dot(q, tl.trans(k)) * SCALE
    p = tl.exp(logits - lse[:, None]) * multiplicity[:, None]
    dp = tl.dot(do, tl.trans(v))
    ds = tl.where(valid, p * (dp - delta[:, None]) * SCALE, 0.0).to(q.dtype)
    p = tl.where(valid, p, 0.0).to(do.dtype)
    if q.dtype == tl.float32:
        exponent: tl.constexpr = 0x7F800000
        bits: tl.constexpr = tl.int32
    else:
        exponent: tl.constexpr = 0x7F80 if q.dtype == tl.bfloat16 else 0x7C00
        bits: tl.constexpr = tl.int16
    nonfinite = ((q.to(bits, bitcast=True) & exponent) == exponent)
    nonfinite = nonfinite | ((do.to(bits, bitcast=True) & exponent) == exponent)
    if tl.sum(tl.sum(nonfinite.to(tl.int32), 1), 0) == 0:
        dk += tl.dot(tl.trans(ds), q)
        dv += tl.dot(tl.trans(p), do)
    else:
        # A zero in the causal mask times a nonfinite Q or dO still produces
        # NaN in a matrix product. On those tiles explicitly mask each term.
        for r in range(M):
            pair = tl.sum(((m[:, None] == r) & valid).to(tl.int32), 0) != 0
            if tl.sum(pair.to(tl.int32), 0) != 0:
                ds_row = tl.sum(tl.where(m[:, None] == r, ds.to(tl.float32), 0.0), 0)
                p_row = tl.sum(tl.where(m[:, None] == r, p.to(tl.float32), 0.0), 0)
                addr = ((qs + offset + r // GP) * HQ + hk * G + r % GP) * D + d
                q_row = tl.load(Q + addr, d < D, 0).to(tl.float32)
                do_row = tl.load(DO + addr, d < D, 0).to(tl.float32)
                dk += tl.where(pair[:, None], ds_row[:, None] * q_row[None, :], 0.0)
                dv += tl.where(pair[:, None], p_row[:, None] * do_row[None, :], 0.0)
    return dk, dv


@triton.jit
def dkdv_owned_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    CuQ,
    CuK,
    Queries,
    DK,
    DV,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    D: tl.constexpr,
    MAX_Q: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    BS: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    M: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    owner = tl.program_id(0)
    block = owner % MAX_BLOCKS
    hk = owner // MAX_BLOCKS % HKV
    batch = owner // (MAX_BLOCKS * HKV)
    qs, qe = (tl.load(CuQ + batch), tl.load(CuQ + batch + 1))
    ks, ke = (tl.load(CuK + batch), tl.load(CuK + batch + 1))
    end = qe - qs
    m, n, d = tl.arange(0, M), tl.arange(0, BN), tl.arange(0, BD)
    page_offset = tl.program_id(1) * BN
    start_token = block * BS + page_offset
    pos = start_token + n
    kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
    valid_n = (page_offset + n < BS) & (pos < ke - ks)
    kv_mask = valid_n[:, None] & (d[None, :] < D)
    k, v = (tl.load(K + kv, kv_mask, 0), tl.load(V + kv, kv_mask, 0))
    dk, dv = tl.zeros((BN, BD), tl.float32), tl.zeros((BN, BD), tl.float32)
    for offset in tl.range(0, end, M // GP):
        # Slots with zero multiplicity contribute exact zeros; skip their loads and dot tiles.
        if M == GP:
            active_tile = tl.load(Queries + owner * MAX_Q + offset) > 0
        else:
            slots = offset + m // GP
            mult = tl.load(Queries + owner * MAX_Q + slots, slots < end, 0)
            active_tile = tl.max(mult, 0) > 0
        if active_tile:
            dk, dv = _dkdv_tile(
                Q, DO, LSE, Delta, Queries, k, v, dk, dv, owner, qs, ke - ks, qe - qs, hk, offset, end,
                m, d, start_token, pos, valid_n, HQ, G, GP, D, MAX_Q, M, SCALE, CAUSAL,
            )
    tl.store(DK + kv, dk, kv_mask)
    tl.store(DV + kv, dv, kv_mask)
