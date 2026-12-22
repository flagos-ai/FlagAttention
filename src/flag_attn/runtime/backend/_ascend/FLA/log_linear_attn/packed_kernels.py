# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""TLE-Struct kernels for block-sparse Log-Linear Attention.

C is the local chunk length, U the row width of a packed operand, and
NL/NR count the blocks of the left/right operands per batch and head.
All program loops stride over persistent Cube or Vector grids.
"""

import triton
import triton.experimental.tle as tle
import triton.language as tl


@triton.jit
def _raw_qk(q, k, raw, K: tl.constexpr, C: tl.constexpr, WORK: tl.constexpr, GRID: tl.constexpr):
    BK: tl.constexpr = 64 if K == 64 else 128
    for p in range(tl.program_id(0), WORK, GRID):
        n = p.to(tl.int64)
        block = n // ((C // 128) * (C // 128))
        r = (n // (C // 128)) % (C // 128)
        col = n % (C // 128)
        # Compute only the causal block triangle, shared by every head.
        if r >= col:
            i = r * 128 + tl.arange(0, 128)
            j = col * 128 + tl.arange(0, 128)
            acc = tl.zeros((128, 128), tl.float32)
            for d in tl.static_range(K // BK):
                a = d * BK + tl.arange(0, BK)
                x = tl.load(q + (block * C + i[:, None]) * K + a[None, :])
                y = tl.load(k + (block * C + j[:, None]) * K + a[None, :])
                acc = tl.dot(x, tl.trans(y), acc=acc)
            tl.store(raw + (block * C + i[:, None]) * C + j[None, :], acc)


@triton.jit
def _diag(
    raw,
    gate,
    scales,
    diag,
    lut,
    lhs,
    H: tl.constexpr,
    C: tl.constexpr,
    U: tl.constexpr,
    NT: tl.constexpr,
    L: tl.constexpr,
    NL: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    t = tl.arange(0, 64)
    row = t[:, None]
    col = t[None, :]
    # One 64x64 XOR level table per Vector core, reused across all jobs.
    tab = tle.dsa.alloc([64, 64], dtype=tl.int32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(lut + row * 64 + col, tab, [64, 64])
    level = tle.dsa.to_tensor(tab)
    for p in range(tl.program_id(0), WORK, GRID):
        pid = p.to(tl.int64)
        group = pid // (C // 64)
        part = pid % (C // 64)
        block = group // H
        batch = block // NT
        head = group % H
        slot = tl.load(diag + (block % NT) * (C // U) + part // (U // 64))
        g = tl.load(gate + group * C + part * 64 + t)
        prob = tl.zeros((64, 64), tl.float32)
        for b in tl.static_range(7):
            s = tl.load(scales + (group * L + b) * C + part * 64 + t).to(tl.float32)
            prob = tl.where(level == b, s[:, None], prob)
        raw_ij = (block * C + part * 64 + row) * C + part * 64 + col
        score = tl.load(raw + raw_ij)
        val = score * (tl.exp(g[:, None] - g[None, :]) * prob)
        off = ((batch * NL + slot) * H + head) * U * U + (part % (U // 64)) * (U + 1) * 64
        tl.store(lhs + off + row * U + col, tl.where(row >= col, val, 0.0))
        if U == 128:
            if part % 2 == 0:
                tl.store(lhs + off + row * U + 64 + col, tl.full((64, 64), 0.0, tl.float32))


@triton.jit
def _offdiag(
    raw,
    gate,
    scales,
    diag,
    lower,
    lhs,
    H: tl.constexpr,
    C: tl.constexpr,
    NT: tl.constexpr,
    L: tl.constexpr,
    NL: tl.constexpr,
    LOW: tl.constexpr,
    U: tl.constexpr,
    N: tl.constexpr,
    M: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    for p in range(tl.program_id(0), WORK, GRID):
        pid = p.to(tl.int64)
        frame = pid // (N // M)
        h = frame % H
        b = frame // (LOW * H)
        idx = (frame // H) % LOW
        # Below a 64x64 diagonal the entire rectangle has one XOR level.
        if N < U:
            slot = tl.load(diag + idx)
            block = idx // (C // U)
            level = 7
            r0 = (idx % (C // U)) * U + 64
            c0 = r0 - 64
            base = ((b * NL + slot) * H + h) * U * U + 64 * U
        else:
            slot = tl.load(lower + idx * 4)
            q = tl.load(lower + idx * 4 + 1)
            k = tl.load(lower + idx * 4 + 2)
            level = tl.load(lower + idx * 4 + 3)
            block = q // (C // U)
            r0 = (q % (C // U)) * U
            c0 = (k % (C // U)) * U
            base = ((b * NL + slot) * H + h) * U * U
        rr = pid % (N // M) * M + tl.arange(0, M)
        cc = tl.arange(0, N)
        group = (b * NT + block) * H + h
        g1 = tl.load(gate + group * C + r0 + rr)
        g2 = tl.load(gate + group * C + c0 + cc)
        s = tl.load(scales + (group * L + level) * C + r0 + rr).to(tl.float32)
        value = tl.load(raw + ((b * NT + block) * C + r0 + rr[:, None]) * C + c0 + cc[None, :])
        weight = tl.exp(g1[:, None] - g2[None, :]) * s[:, None]
        tl.store(lhs + base + rr[:, None] * U + cc[None, :], value * weight)


@triton.jit
def _queries(
    q,
    gate,
    prefix,
    scales,
    cross,
    lhs,
    H: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    NT: tl.constexpr,
    L: tl.constexpr,
    NL: tl.constexpr,
    NC: tl.constexpr,
    M: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    U: tl.constexpr = 64 if K == 64 else 128
    for p in range(tl.program_id(0), WORK, GRID):
        n = p.to(tl.int64)
        frame = n // ((U // M) * (K // U))
        head = frame % H
        batch = frame // (NC * H)
        task = (frame // H) % NC
        kb = n % (K // U)
        row = n // (K // U) % (U // M)
        slot = tl.load(cross + task * 4)
        block = tl.load(cross + task * 4 + 1)
        level = tl.load(cross + task * 4 + 2)
        start = tl.load(cross + task * 4 + 3)
        chunk = block // (C // U)
        pos = block % (C // U)
        t = row * M + tl.arange(0, M)
        idx = (batch * NT + chunk) * H + head
        gates = tl.load(gate + idx * C + pos * U + t)
        end_gate = tl.load(prefix + idx - H)
        left_gate = tl.load(prefix + ((batch * NT + start - 1) * H + head))
        scale = tl.load(scales + (idx * L + level) * C + pos * U + t).to(tl.float32)
        # start is the first chunk in this right sibling (always >= 1).
        # The state already includes decay through the end of the left sibling.
        alpha = scale * tl.exp(gates + (end_gate - left_gate))
        col = tl.arange(0, U)
        query = tl.load(q + ((batch * NT * C + block * U + t[:, None]) * K + kb * U + col[None, :]))
        out = ((batch * NL + slot + kb) * H + head) * (U * U)
        tl.store(lhs + out + t[:, None] * U + col[None, :], query.to(tl.float32) * alpha[:, None])


@triton.jit
def _values(
    v,
    gate,
    packed,
    scaled,
    H: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    NT: tl.constexpr,
    NR: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    U: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    for p in range(tl.program_id(0), WORK, GRID):
        pid = p.to(tl.int64)
        group = pid // ((C // M) * (D // N))
        block = group // H
        head = group % H
        batch = block // NT
        t = (pid // (D // N) % (C // M)) * M + tl.arange(0, M)
        j = (pid % (D // N)) * N + tl.arange(0, N)
        x = tl.load(v + ((block * C + t[:, None]) * H + head) * D + j[None, :])
        last = tl.load(gate + group * C + C - 1)
        g = tl.load(gate + group * C + t)
        # One V read serves both the leaf contraction and the local product.
        v1 = x.to(tl.float32) * tl.exp(last - g)[:, None]
        tl.store(scaled + (group * C + t[:, None]) * D + j[None, :], v1)
        slot = (batch * NR + block % NT * (C // U) + (pid // (D // N) % (C // M)) // (U // M)) * H + head
        inner = pid // (D // N) % (U // M) * M + tl.arange(0, M)
        tl.store(packed + (slot * U + inner[:, None]) * D + j[None, :], x)


@triton.jit
def _state_dot(
    k,
    val,
    dst,
    H: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    for p in range(tl.program_id(0), WORK, GRID):
        pid = p.to(tl.int64)
        group = pid // ((D // BV) * (K // BK))
        key_row = (pid // (D // BV)) % (K // BK)
        val_col = pid % (D // BV)
        i = key_row * BK + tl.arange(0, BK)
        j = val_col * BV + tl.arange(0, BV)
        a = tl.arange(0, BT)
        acc = tl.zeros((BK, BV), tl.float32)
        for step in tl.static_range(C // BT):
            rows = step * BT + a
            key = tl.load(k + (group // H * C + rows[:, None]) * K + i[None, :])
            v = tl.load(val + (group * C + rows[:, None]) * D + j[None, :])
            acc = tl.dot(tl.trans(key), v, acc=acc)
        tl.store(dst + (group * K + i[:, None]) * D + j[None, :], acc)


@triton.jit
def _emit(
    value,
    rhs,
    col,
    batch,
    head,
    node,
    H: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    NT: tl.constexpr,
    NC: tl.constexpr,
    NR: tl.constexpr,
    C: tl.constexpr,
    TILE: tl.constexpr,
):
    compact = NT - NC + node // 2
    # Each tile remains inside a single packed [U, D] right operand.
    U: tl.constexpr = 64 if K == 64 else 128
    first = (batch * NR + NT * (C // U) + compact * (K // U)) * H
    plane = col // (U * D // TILE)
    offset = (first + plane * H + head) * (U * D) + col % (U * D // TILE) * TILE + tl.arange(0, TILE)
    tl.store(rhs + offset, value)


@triton.jit
def _combine(left, right, prefix, batch, head, node, H: tl.constexpr, NT: tl.constexpr, SPAN: tl.constexpr):
    end = (batch * NT + (node + 2) * SPAN - 1) * H + head
    decay = tl.exp(tl.load(prefix + end) - tl.load(prefix + end - SPAN * H))
    return left * decay + right


@triton.jit
def _merge(
    src,
    prefix,
    rhs,
    parents,
    H: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    NT: tl.constexpr,
    NC: tl.constexpr,
    NR: tl.constexpr,
    F: tl.constexpr,
    TILE: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    for w in range(tl.program_id(0), WORK, GRID):
        pid = w.to(tl.int64)
        job = pid // (K * D // TILE)
        col = pid % (K * D // TILE)
        batch = job // ((NC // F) * H)
        group = (job // H) % (NC // F)
        head = job % H
        idx = col * TILE + tl.arange(0, TILE)
        base = src + (((batch * NC + group * F) * H + head) * K * D) + idx
        # Fuse at most three levels. At each level only the even node
        # is consumed by a query. Emit it once and keep the FP32 parent
        # local unless another group of eight must be reduced later.
        for i in tl.static_range(F // 2):
            node = group * F + i * 2
            left = tl.load(base + (i * 2) * H * K * D)
            _emit(left, rhs, col, batch, head, node, H, K, D, NT, NC, NR, C, TILE)
            if NC > 2:
                right = tl.load(base + (i * 2 + 1) * H * K * D)
                two = _combine(left, right, prefix, batch, head, node, H, NT, NT // NC)
                if i % 2 == 0:
                    _emit(two, rhs, col, batch, head, node // 2, H, K, D, NT, NC // 2, NR, C, TILE)
                    prev2 = two
                elif NC > 4:
                    four = _combine(prev2, two, prefix, batch, head, node // 2 - 1, H, NT, 2 * NT // NC)
                    if i == 1:
                        _emit(four, rhs, col, batch, head, node // 4, H, K, D, NT, NC // 4, NR, C, TILE)
                        prev4 = four
                    elif NC > 8:
                        eight = _combine(prev4, four, prefix, batch, head, node // 4 - 1, H, NT, 4 * NT // NC)
                        tl.store(parents + job * K * D + idx, eight)


@triton.jit
def _tiles(
    lhs,
    rhs,
    offsets,
    indices,
    out,
    H: tl.constexpr,
    D: tl.constexpr,
    NT: tl.constexpr,
    NL: tl.constexpr,
    NR: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    for p in range(tl.program_id(0), WORK, GRID):
        pid = p.to(tl.int64)
        bh = pid // (D // N)
        row = (bh // H) % NT
        batch = bh // (H * NT)
        head = bh % H
        col = pid % (D // N)
        mid = tl.arange(0, M)
        nid = col * N + tl.arange(0, N)
        kid = tl.arange(0, M)
        acc = tl.zeros((M, N), tl.float32)
        start = tl.load(offsets + row)
        stop = tl.load(offsets + row + 1)
        # Every row is private to one output tile. Accumulate all levels
        # in L0C before a single BF16 store, with no RMW or global reduction.
        for j in tle.dsa.pipeline(start, stop, num_stages=2):
            rid = tl.load(indices + j)
            a = tl.load(lhs + (((batch * NL + j) * H + head) * M + mid[:, None]) * M + kid[None, :])
            b = tl.load(rhs + (((batch * NR + rid) * H + head) * M + kid[:, None]) * D + nid[None, :])
            acc = tl.dot(a, b, acc=acc)
        tl.store(out + (((bh // H) * M + mid[:, None]) * H + head) * D + nid[None, :], acc)
