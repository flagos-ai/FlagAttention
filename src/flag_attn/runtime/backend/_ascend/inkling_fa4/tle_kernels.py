# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend TLE-Struct kernels for causal paged relative attention.

The flat temporary buffers are private to one call. The table always maps
logical pages to physical ones. A head group shares the same KV copy.
"""

import triton
import triton.experimental.tle as tle
import triton.language as tl


@triton.jit
def _pack_kv(
    K,
    V,
    Table,
    Length,
    X,
    Y,
    KV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    W: tl.constexpr,
):
    page = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // KV
    h = bh % KV
    i = tl.arange(0, PAGE)
    d = tl.arange(0, D)
    length = tl.load(Length + b)
    physical = tl.load(Table + b * PAGES + page, page < PAGES, 0)
    # Unused table entries can contain arbitrary page IDs. Zero padding also
    # prevents 0 * NaN from invalid value-cache rows in the following GEMM.
    p = tl.where(page * PAGE < length, physical, 0)
    src = ((p * PAGE + i[:, None]) * KV + h) * D + d[None, :]
    valid = page * PAGE + i[:, None] < length
    k = tl.load(K + src, valid, 0.0)
    v = tl.load(V + src, valid, 0.0)
    dst = (bh * W + page * PAGE + i[:, None]) * D + d[None, :]
    with tle.dsa.hint(inter_no_alias=True):
        tle.dsa.copy(tle.dsa.to_buffer(k, tle.dsa.ascend.UB), X + dst, [PAGE, D])
        tle.dsa.copy(tle.dsa.to_buffer(v, tle.dsa.ascend.UB), Y + dst, [PAGE, D])


@triton.jit
def _qk(
    Q,
    K,
    Cu,
    S,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    W: tl.constexpr,
    DENSE: tl.constexpr,
    CLIP: tl.constexpr,
):
    bh = tl.program_id(0)
    m = T // M - 1 - tl.program_id(1)
    b = bh // H
    h = bh % H
    row = m * M + tl.arange(0, M)
    d = tl.arange(0, D)
    if DENSE:
        q = tl.load(Q + (row[:, None] * H + h) * D + d[None, :])
    else:
        base = tl.load(Cu + b)
        length = tl.load(Cu + b + 1) - base
        q = tl.load(Q + ((base + row[:, None]) * H + h) * D + d[None, :], row[:, None] < length, 0.0)
    # CLIP implies exactly T queries in this sequence. k_len <= W means
    # a row r cannot use any key at or beyond W - T + r + 1.
    if CLIP:
        stop = tl.cdiv(W - T + (m + 1) * M, N) * N
    else:
        stop = W
    for j in range(0, stop, N):
        col = j + tl.arange(0, N)
        k = tl.load(K + ((bh // G) * W + col[:, None]) * D + d[None, :])
        logits = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        tl.store(S + (bh * T + row[:, None]) * W + col[None, :], logits)


@triton.jit
def _pv(
    P,
    V,
    Cu,
    O,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    W: tl.constexpr,
    DENSE: tl.constexpr,
    CLIP: tl.constexpr,
):
    bh = tl.program_id(0)
    m = T // M - 1 - tl.program_id(1)
    b = bh // H
    h = bh % H
    row = m * M + tl.arange(0, M)
    d = tl.arange(0, D)
    if CLIP:
        stop = tl.cdiv(W - T + (m + 1) * M, N) * N
    else:
        stop = W
    acc = tl.full((M, D), 0.0, tl.float32)
    for j in range(0, stop, N):
        col = j + tl.arange(0, N)
        v = tl.load(V + ((bh // G) * W + col[:, None]) * D + d[None, :])
        weights = tl.load(P + (bh * T + row[:, None]) * W + col[None, :])
        acc = tl.dot(weights, v, acc, out_dtype=tl.float32)
    if DENSE:
        tl.store(O + (row[:, None] * H + h) * D + d[None, :], acc.to(O.dtype.element_ty))
    else:
        base = tl.load(Cu + b)
        length = tl.load(Cu + b + 1) - base
        tl.store(
            O + ((base + row[:, None]) * H + h) * D + d[None, :], acc.to(O.dtype.element_ty), row[:, None] < length
        )


@triton.jit
def _weights(
    S,
    Rel,
    Cu,
    P,
    scale,
    bh,
    first,
    length,
    H: tl.constexpr,
    W: tl.constexpr,
    T: tl.constexpr,
    E: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    DENSE: tl.constexpr,
    LEFT: tl.constexpr,
):
    row = first + tl.arange(0, M)
    col = tl.arange(0, N)
    if DENSE:
        qlen = T
        token = row
        r = row
    else:
        base = tl.load(Cu + bh // H)
        qlen = tl.load(Cu + bh // H + 1) - base
        r = tl.minimum(row, qlen - 1)
        # Even empty batches and unused query rows need a valid bias address.
        token = tl.maximum(0, base + r)
    addr = (bh * T + row[:, None]) * W + col[None, :]
    bias_addr = (token[:, None] * H + bh % H) * E + col[None, :]
    scores = tl.load(S + addr)
    if E >= N:
        bias = tl.load(Rel + bias_addr)
    else:
        bias = tl.load(Rel + bias_addr, col[None, :] < E, 0.0)
    dist = length - qlen + r[:, None] - col[None, :]
    # N covers the causal prefix, so 0 <= max(dist,0) < N. Gather in UB,
    # never from a negative or out-of-row global relative-logit address.
    z = tl.gather(bias, tl.maximum(dist, 0), 1).to(tl.float32)
    valid = dist >= 0
    if LEFT >= 0:
        valid = valid & (dist <= LEFT)
    logits = tl.where(valid, scores * scale + z, -float("inf"))
    peak = tl.max(logits, 1)
    safe_peak = tl.where(peak == -float("inf"), 0.0, peak)
    e = tl.exp(logits - safe_peak[:, None])
    den = tl.sum(e, 1)
    weights = e / tl.maximum(den, 1.0)[:, None]
    if N == W:
        buf = tle.dsa.to_buffer(weights.to(P.dtype.element_ty), tle.dsa.ascend.UB)
        tle.dsa.copy(buf, P + addr, [M, N])
    else:
        tl.store(P + addr, weights.to(P.dtype.element_ty))


@triton.jit
def _relative_softmax(
    S,
    Rel,
    Length,
    Cu,
    P,
    scale,
    H: tl.constexpr,
    W: tl.constexpr,
    T: tl.constexpr,
    E: tl.constexpr,
    M: tl.constexpr,
    DENSE: tl.constexpr,
    LEFT: tl.constexpr,
    CUT: tl.constexpr,
):
    m = tl.program_id(0)
    bh = tl.program_id(1)
    kl = tl.load(Length + bh // H)
    # Earlier query tiles can process twice the rows with the same UB budget.
    if CUT > 0:
        if m < CUT // (2 * M):
            _weights(S, Rel, Cu, P, scale, bh, m * (2 * M), kl, H, W, T, E, 2 * M, W // 2, DENSE, LEFT)
        else:
            _weights(S, Rel, Cu, P, scale, bh, m * M + CUT // 2, kl, H, W, T, E, M, W, DENSE, LEFT)
    else:
        _weights(S, Rel, Cu, P, scale, bh, m * M, kl, H, W, T, E, M, W, DENSE, LEFT)


@triton.jit
def _partial_decode(
    Q,
    K,
    V,
    Rel,
    Table,
    Length,
    P,
    scale,
    H: tl.constexpr,
    G: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    S: tl.constexpr,
    E: tl.constexpr,
    LEFT: tl.constexpr,
    C: tl.constexpr,
    NS: tl.constexpr,
):
    split = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kl = tl.load(Length + b)
    chunk_tokens: tl.constexpr = PAGE * C
    num_groups = (kl + chunk_tokens - 1) // chunk_tokens
    d = tl.arange(0, D)
    r = tl.arange(0, PAGE)
    t = tl.arange(0, chunk_tokens)
    c_idx = tl.arange(0, C)
    q = tl.load(Q + bh * D + d).to(tl.float32)

    m_i = tl.full((), -float("inf"), tl.float32)
    l_i = tl.full((), 0.0, tl.float32)
    acc = tl.zeros((D,), tl.float32)

    for group in range(split, num_groups, NS):
        page = group * C + c_idx
        ids = tl.load(Table + b * PAGES + page, page < PAGES, 0)
        phys = tl.where(page * PAGE < kl, ids, 0)
        pos = ((phys[:, None, None] * PAGE + r[None, :, None]) * KV + h // G) * D + d[None, None, :]
        k = tl.reshape(tl.load(K + pos), [chunk_tokens, D])
        v = tl.reshape(tl.load(V + pos), [chunk_tokens, D])
        dist = kl - 1 - group * chunk_tokens - t
        # The oldest groups can be entirely outside the relative-bias extent.
        if kl - (group + 1) * chunk_tokens >= E:
            bias = tl.full((chunk_tokens,), 0.0, tl.float32)
        else:
            start = tl.maximum(0, tl.minimum(kl - (group + 1) * chunk_tokens, E - chunk_tokens))
            rel = tl.load(Rel + bh * E + start + t, t < E, 0.0)
            index = tl.maximum(0, tl.minimum(dist - start, chunk_tokens - 1))
            z = tl.gather(rel, index, 0).to(tl.float32)
            bias = tl.where(dist < E, z, 0.0)
        valid = dist >= 0
        if LEFT >= 0:
            valid = valid & (dist <= LEFT)
        score = tl.sum(k.to(tl.float32) * q[None, :], 1) * scale + bias
        logits = tl.where(valid, score, -float("inf"))
        peak = tl.max(logits, 0)
        m_new = tl.maximum(m_i, peak)
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
        e = tl.exp(logits - m_safe)
        l_i = l_i * alpha + tl.sum(e, 0)
        vals = tl.where(valid[:, None], v.to(tl.float32), 0.0)
        acc = acc * alpha + tl.sum(e[:, None] * vals, 0)
        m_i = m_new

    tle.dsa.copy(tle.dsa.to_buffer(acc, tle.dsa.ascend.UB), P + (bh * S + split) * (D + 2) + d, [D])
    tl.store(P + (bh * S + split) * (D + 2) + D, m_i)
    tl.store(P + (bh * S + split) * (D + 2) + D + 1, l_i)


@triton.jit
def _partial_decode_gqa4(
    Q,
    K,
    V,
    Rel,
    Table,
    Length,
    P,
    scale,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    S: tl.constexpr,
    E: tl.constexpr,
    LEFT: tl.constexpr,
    C: tl.constexpr,
    NS: tl.constexpr,
    SINGLE: tl.constexpr = False,
):
    split = tl.program_id(0)
    bkv = tl.program_id(1)
    b = bkv // KV
    kv_h = bkv % KV
    h0 = kv_h * 4
    kl = tl.load(Length + b)
    chunk_tokens: tl.constexpr = PAGE * C
    num_groups = (kl + chunk_tokens - 1) // chunk_tokens
    d = tl.arange(0, D)
    r = tl.arange(0, PAGE)
    t = tl.arange(0, chunk_tokens)
    c_idx = tl.arange(0, C)

    q0 = tl.load(Q + (b * H + h0 + 0) * D + d).to(tl.float32)
    q1 = tl.load(Q + (b * H + h0 + 1) * D + d).to(tl.float32)
    q2 = tl.load(Q + (b * H + h0 + 2) * D + d).to(tl.float32)
    q3 = tl.load(Q + (b * H + h0 + 3) * D + d).to(tl.float32)

    m0 = tl.full((), -float("inf"), tl.float32)
    m1 = tl.full((), -float("inf"), tl.float32)
    m2 = tl.full((), -float("inf"), tl.float32)
    m3 = tl.full((), -float("inf"), tl.float32)
    l0 = tl.full((), 0.0, tl.float32)
    l1 = tl.full((), 0.0, tl.float32)
    l2 = tl.full((), 0.0, tl.float32)
    l3 = tl.full((), 0.0, tl.float32)
    acc0 = tl.zeros((D,), tl.float32)
    acc1 = tl.zeros((D,), tl.float32)
    acc2 = tl.zeros((D,), tl.float32)
    acc3 = tl.zeros((D,), tl.float32)

    for group in range(split, num_groups, NS):
        page = group * C + c_idx
        ids = tl.load(Table + b * PAGES + page, page < PAGES, 0)
        phys = tl.where(page * PAGE < kl, ids, 0)
        pos = ((phys[:, None, None] * PAGE + r[None, :, None]) * KV + kv_h) * D + d[None, None, :]
        k = tl.reshape(tl.load(K + pos), [chunk_tokens, D]).to(tl.float32)
        dist = kl - 1 - group * chunk_tokens - t
        valid = dist >= 0
        if LEFT >= 0:
            valid = valid & (dist <= LEFT)
        if kl - (group + 1) * chunk_tokens >= E:
            b0 = tl.full((chunk_tokens,), 0.0, tl.float32)
            b1 = b0
            b2 = b0
            b3 = b0
        else:
            start = tl.maximum(0, tl.minimum(kl - (group + 1) * chunk_tokens, E - chunk_tokens))
            index = tl.maximum(0, tl.minimum(dist - start, chunk_tokens - 1))
            rel0 = tl.load(Rel + (b * H + h0 + 0) * E + start + t, t < E, 0.0)
            rel1 = tl.load(Rel + (b * H + h0 + 1) * E + start + t, t < E, 0.0)
            rel2 = tl.load(Rel + (b * H + h0 + 2) * E + start + t, t < E, 0.0)
            rel3 = tl.load(Rel + (b * H + h0 + 3) * E + start + t, t < E, 0.0)
            in_e = dist < E
            b0 = tl.where(in_e, tl.gather(rel0, index, 0).to(tl.float32), 0.0)
            b1 = tl.where(in_e, tl.gather(rel1, index, 0).to(tl.float32), 0.0)
            b2 = tl.where(in_e, tl.gather(rel2, index, 0).to(tl.float32), 0.0)
            b3 = tl.where(in_e, tl.gather(rel3, index, 0).to(tl.float32), 0.0)

        log2e: tl.constexpr = 1.4426950408889634
        scale2 = scale * log2e
        lg0 = tl.where(valid, tl.sum(k * q0[None, :], 1) * scale2 + b0 * log2e, -float("inf"))
        lg1 = tl.where(valid, tl.sum(k * q1[None, :], 1) * scale2 + b1 * log2e, -float("inf"))
        lg2 = tl.where(valid, tl.sum(k * q2[None, :], 1) * scale2 + b2 * log2e, -float("inf"))
        lg3 = tl.where(valid, tl.sum(k * q3[None, :], 1) * scale2 + b3 * log2e, -float("inf"))

        v = tl.reshape(tl.load(V + pos), [chunk_tokens, D]).to(tl.float32)
        vals = tl.where(valid[:, None], v, 0.0)

        pk0 = tl.max(lg0, 0)
        mn0 = tl.maximum(m0, pk0)
        ms0 = tl.where(mn0 == -float("inf"), 0.0, mn0)
        a0 = tl.where(m0 == -float("inf"), 0.0, tl.exp2(m0 - ms0))
        e0 = tl.exp2(lg0 - ms0)
        l0 = l0 * a0 + tl.sum(e0, 0)
        acc0 = acc0 * a0 + tl.sum(e0[:, None] * vals, 0)
        m0 = mn0

        pk1 = tl.max(lg1, 0)
        mn1 = tl.maximum(m1, pk1)
        ms1 = tl.where(mn1 == -float("inf"), 0.0, mn1)
        a1 = tl.where(m1 == -float("inf"), 0.0, tl.exp2(m1 - ms1))
        e1 = tl.exp2(lg1 - ms1)
        l1 = l1 * a1 + tl.sum(e1, 0)
        acc1 = acc1 * a1 + tl.sum(e1[:, None] * vals, 0)
        m1 = mn1

        pk2 = tl.max(lg2, 0)
        mn2 = tl.maximum(m2, pk2)
        ms2 = tl.where(mn2 == -float("inf"), 0.0, mn2)
        a2 = tl.where(m2 == -float("inf"), 0.0, tl.exp2(m2 - ms2))
        e2 = tl.exp2(lg2 - ms2)
        l2 = l2 * a2 + tl.sum(e2, 0)
        acc2 = acc2 * a2 + tl.sum(e2[:, None] * vals, 0)
        m2 = mn2

        pk3 = tl.max(lg3, 0)
        mn3 = tl.maximum(m3, pk3)
        ms3 = tl.where(mn3 == -float("inf"), 0.0, mn3)
        a3 = tl.where(m3 == -float("inf"), 0.0, tl.exp2(m3 - ms3))
        e3 = tl.exp2(lg3 - ms3)
        l3 = l3 * a3 + tl.sum(e3, 0)
        acc3 = acc3 * a3 + tl.sum(e3[:, None] * vals, 0)
        m3 = mn3

    if SINGLE:
        tl.store(P + (b * H + h0 + 0) * D + d, (acc0 / tl.where(l0 > 0.0, l0, 1.0)).to(P.dtype.element_ty))
        tl.store(P + (b * H + h0 + 1) * D + d, (acc1 / tl.where(l1 > 0.0, l1, 1.0)).to(P.dtype.element_ty))
        tl.store(P + (b * H + h0 + 2) * D + d, (acc2 / tl.where(l2 > 0.0, l2, 1.0)).to(P.dtype.element_ty))
        tl.store(P + (b * H + h0 + 3) * D + d, (acc3 / tl.where(l3 > 0.0, l3, 1.0)).to(P.dtype.element_ty))
    else:
        ln2: tl.constexpr = 0.6931471805599453
        base0 = ((b * H + h0 + 0) * S + split) * (D + 2)
        base1 = ((b * H + h0 + 1) * S + split) * (D + 2)
        base2 = ((b * H + h0 + 2) * S + split) * (D + 2)
        base3 = ((b * H + h0 + 3) * S + split) * (D + 2)
        tle.dsa.copy(tle.dsa.to_buffer(acc0, tle.dsa.ascend.UB), P + base0 + d, [D])
        tl.store(P + base0 + D, m0 * ln2)
        tl.store(P + base0 + D + 1, l0)
        tle.dsa.copy(tle.dsa.to_buffer(acc1, tle.dsa.ascend.UB), P + base1 + d, [D])
        tl.store(P + base1 + D, m1 * ln2)
        tl.store(P + base1 + D + 1, l1)
        tle.dsa.copy(tle.dsa.to_buffer(acc2, tle.dsa.ascend.UB), P + base2 + d, [D])
        tl.store(P + base2 + D, m2 * ln2)
        tl.store(P + base2 + D + 1, l2)
        tle.dsa.copy(tle.dsa.to_buffer(acc3, tle.dsa.ascend.UB), P + base3 + d, [D])
        tl.store(P + base3 + D, m3 * ln2)
        tl.store(P + base3 + D + 1, l3)


@triton.jit
def _merge_decode(P, O, D: tl.constexpr, NS: tl.constexpr, S: tl.constexpr, N: tl.constexpr):
    bh = tl.program_id(1)
    d = tl.program_id(0) * N + tl.arange(0, N)
    s = tl.arange(0, S)
    m = tl.load(P + (bh * S + s) * (D + 2) + D, s < NS, -float("inf"))
    den = tl.load(P + (bh * S + s) * (D + 2) + D + 1, s < NS, 0.0)
    x = tl.load(P + (bh * S + s[:, None]) * (D + 2) + d[None, :], s[:, None] < NS, 0.0)
    mx = tl.max(m, 0)
    a = tl.exp(m - tl.where(mx == -float("inf"), 0.0, mx))
    total = tl.sum(a * den, 0)
    out = tl.sum(a[:, None] * x, 0) / tl.maximum(total, 1.0)
    dst = O + bh * D + d
    tle.dsa.copy(tle.dsa.to_buffer(out.to(O.dtype.element_ty), tle.dsa.ascend.UB), dst, [N])
