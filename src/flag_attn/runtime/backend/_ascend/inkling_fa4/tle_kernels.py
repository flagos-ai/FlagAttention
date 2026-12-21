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
    Stats,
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
):
    group = tl.program_id(0)
    page = group * C + tl.arange(0, C)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kl = tl.load(Length + b)
    ids = tl.load(Table + b * PAGES + page, page < PAGES, 0)
    phys = tl.where(page * PAGE < kl, ids, 0)
    d = tl.arange(0, D)
    r = tl.arange(0, PAGE)
    pos = ((phys[:, None, None] * PAGE + r[None, :, None]) * KV + h // G) * D + d[None, None, :]
    q = tl.load(Q + bh * D + d).to(tl.float32)
    k = tl.reshape(tl.load(K + pos), [PAGE * C, D])
    v = tl.reshape(tl.load(V + pos), [PAGE * C, D])
    t = tl.arange(0, PAGE * C)
    dist = kl - 1 - group * PAGE * C - t
    # Read a bounded interval of one row and reverse only the UB indices.
    start = tl.maximum(0, tl.minimum(kl - (group + 1) * PAGE * C, E - PAGE * C))
    rel = tl.load(Rel + bh * E + start + t, t < E, 0.0)
    index = tl.maximum(0, tl.minimum(dist - start, PAGE * C - 1))
    z = tl.gather(rel, index, 0).to(tl.float32)
    bias = tl.where(dist < E, z, 0.0)
    valid = dist >= 0
    if LEFT >= 0:
        valid = valid & (dist <= LEFT)
    score = tl.sum(k.to(tl.float32) * q[None, :], 1) * scale + bias
    logits = tl.where(valid, score, -float("inf"))
    peak = tl.max(logits, 0)
    e = tl.exp(logits - tl.where(peak == -float("inf"), 0.0, peak))
    den = tl.sum(e, 0)
    vals = tl.where(valid[:, None], v.to(tl.float32), 0.0)
    part = tl.sum(e[:, None] * vals, 0)
    tle.dsa.copy(tle.dsa.to_buffer(part, tle.dsa.ascend.UB), P + (bh * S + group) * D + d, [D])
    tl.store(Stats + bh * 2 * S + group, peak)
    tl.store(Stats + bh * 2 * S + S + group, den)


@triton.jit
def _merge_decode(P, Stats, O, D: tl.constexpr, NS: tl.constexpr, S: tl.constexpr, N: tl.constexpr):
    bh = tl.program_id(1)
    d = tl.program_id(0) * N + tl.arange(0, N)
    s = tl.arange(0, S)
    m = tl.load(Stats + bh * 2 * S + s, s < NS, -float("inf"))
    den = tl.load(Stats + bh * 2 * S + S + s, s < NS, 0.0)
    x = tl.load(P + (bh * S + s[:, None]) * D + d[None, :], s[:, None] < NS, 0.0)
    mx = tl.max(m, 0)
    a = tl.exp(m - tl.where(mx == -float("inf"), 0.0, mx))
    total = tl.sum(a * den, 0)
    out = tl.sum(a[:, None] * x, 0) / tl.maximum(total, 1.0)
    dst = O + bh * D + d
    tle.dsa.copy(tle.dsa.to_buffer(out.to(O.dtype.element_ty), tle.dsa.ascend.UB), dst, [N])
