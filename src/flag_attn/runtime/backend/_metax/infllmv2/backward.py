# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""For long queries, reduce dK and dV per KV block to limit contention on FP32 atomic adds."""

import torch
import triton
import triton.language as tl


@triton.jit
def _build_reverse_index(
    Selected,
    CuQ,
    Counts,
    Queries,
    TOTAL_Q: tl.constexpr,
    TOPK: tl.constexpr,
    HKV: tl.constexpr,
    MAX_Q: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TILE: tl.constexpr,
):
    tile, hk, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    edge = tile * TILE + tl.arange(0, TILE)
    qi, rank = edge // TOPK, edge % TOPK
    block = tl.load(Selected + (hk * TOTAL_Q + qs + qi) * TOPK + rank, mask=qi < qe - qs, other=-1)
    valid = (qi < qe - qs) & (block >= 0) & (block < MAX_BLOCKS)
    owner = (batch * HKV + hk) * MAX_BLOCKS + tl.maximum(block, 0)
    slot = tl.atomic_add(Counts + owner, 1, mask=valid, sem="relaxed")
    tl.store(Queries + owner * MAX_Q + slot, qi, mask=valid)


@triton.jit
def _query_backward_kernel(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    Selected,
    CuQ,
    CuK,
    DQ,
    Delta,
    DK,
    DV,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    TOTAL_Q: tl.constexpr,
    TOPK: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    FUSED: tl.constexpr,
    M: tl.constexpr,
    BD: tl.constexpr,
):
    qi, hk, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    ks, ke = tl.load(CuK + batch), tl.load(CuK + batch + 1)
    if qi >= qe - qs:
        return
    g, d, n = tl.arange(0, M), tl.arange(0, BD), tl.arange(0, BS)
    head = hk * G + g
    qoff = (qs + qi) * HQ * D + head[:, None] * D + d[None, :]
    mask = (g[:, None] < G) & (d[None, :] < D)
    q, o, do = tl.load(Q + qoff, mask, 0), tl.load(O + qoff, mask, 0), tl.load(DO + qoff, mask, 0)
    lse = tl.load(LSE + (qs + qi) * HQ + head, g < G, other=float("-inf"))
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    if not FUSED:
        tl.store(Delta + (qs + qi) * HQ + head, delta, g < G)
    dq = tl.zeros((M, BD), tl.float32)
    limit = ke - ks - (qe - qs) + qi + 1
    # The rank bound assumes all -1 padding follows the valid block IDs.
    for rank in tl.range(0, tl.minimum(TOPK, tl.cdiv(limit, BS))):
        if Selected is None:
            block = rank
        else:
            block = tl.load(Selected + (hk * TOTAL_Q + qs + qi) * TOPK + rank)
        pos = block * BS + n
        kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
        valid = (block >= 0) & (pos < limit)
        kv_mask = valid[:, None] & (d[None, :] < D)
        k = tl.load(K + kv, kv_mask, 0)
        v = tl.load(V + kv, kv_mask, 0)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        p = tl.where(
            (g[:, None] < G) & valid[None, :] & (lse[:, None] != float("-inf")),
            tl.exp(logits - lse[:, None]), 0.0,
        )
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None]) * SCALE).to(k.dtype)
        dq += tl.dot(ds, k)
        if FUSED:
            tl.atomic_add(DK + kv, tl.dot(tl.trans(ds), q), kv_mask, sem="relaxed")
            tl.atomic_add(DV + kv, tl.dot(tl.trans(p.to(do.dtype)), do), kv_mask, sem="relaxed")
    tl.store(DQ + qoff, dq, mask)


@triton.jit
def _dkdv_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    CuQ,
    CuK,
    Counts,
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
    BD: tl.constexpr,
    M: tl.constexpr,
    QUERY_SPLIT: tl.constexpr,
    SCALE: tl.constexpr,
):
    owner = tl.program_id(0)
    start = tl.program_id(1) * QUERY_SPLIT
    block = owner % MAX_BLOCKS
    hk = owner // MAX_BLOCKS % HKV
    batch = owner // (MAX_BLOCKS * HKV)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    ks, ke = tl.load(CuK + batch), tl.load(CuK + batch + 1)
    if Queries is None:
        start = start + tl.maximum(0, block * BS - ((ke - ks) - (qe - qs)))
        count = qe - qs
    else:
        count = tl.load(Counts + owner)
    if start >= count:
        return
    end = tl.minimum(count, start + QUERY_SPLIT)
    m, n, d = tl.arange(0, M), tl.arange(0, BS), tl.arange(0, BD)
    head = hk * G + m % GP
    pos = block * BS + n
    kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
    kv_mask = (pos[:, None] < ke - ks) & (d[None, :] < D)
    k, v = tl.load(K + kv, kv_mask, 0), tl.load(V + kv, kv_mask, 0)
    dk, dv = tl.zeros((BS, BD), tl.float32), tl.zeros((BS, BD), tl.float32)
    for offset in tl.range(start, end, M // GP):
        slot = offset + m // GP
        if Queries is None:
            qi = slot
        else:
            qi = tl.load(Queries + owner * MAX_Q + slot, slot < end, 0)
        valid_m = (slot < end) & (m % GP < G)
        qoff = (qs + qi[:, None]) * HQ * D + head[:, None] * D + d[None, :]
        q = tl.load(Q + qoff, valid_m[:, None] & (d[None, :] < D), 0)
        do = tl.load(DO + qoff, valid_m[:, None] & (d[None, :] < D), 0)
        lse = tl.load(LSE + (qs + qi) * HQ + head, valid_m, other=float("-inf"))
        delta = tl.load(Delta + (qs + qi) * HQ + head, valid_m, 0)
        valid = valid_m[:, None] & (pos[None, :] < ke - ks) & (lse[:, None] != float("-inf"))
        valid = valid & (pos[None, :] < ke - ks - (qe - qs) + qi[:, None] + 1)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        p = tl.where(valid, tl.exp(logits - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None]) * SCALE
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
    tl.atomic_add(DK + kv, dk, kv_mask, sem="relaxed")
    tl.atomic_add(DV + kv, dv, kv_mask, sem="relaxed")


def attention_backward(q, k, v, out, dout, lse, selected, cu_q, cu_k, max_q, max_k, block_size, scale):
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    batch = cu_q.numel() - 1
    group = hq // hkv
    gp = triton.next_power_of_2(group)
    bd = max(16, triton.next_power_of_2(d))
    max_blocks = triton.cdiv(max_k, block_size)
    topk = max_blocks if selected is None else selected.shape[-1]
    fused = max_q < 64
    dq = torch.empty_like(q)
    dk, dv = torch.zeros_like(k, dtype=torch.float32), torch.zeros_like(v, dtype=torch.float32)
    delta = None if fused else torch.empty((total_q, hq), device=q.device, dtype=torch.float32)
    _query_backward_kernel[(max_q, hkv, batch)](
        q, k, v, out, dout, lse, selected, cu_q, cu_k, dq, delta, dk, dv,
        HQ=hq, HKV=hkv, G=group, D=d, TOTAL_Q=total_q, TOPK=topk,
        BS=block_size, SCALE=scale, FUSED=fused, M=max(16, gp), BD=bd,
        num_warps=8 if fused else 4, num_stages=1 if fused else 2,
    )
    if not fused:
        owners = batch * hkv * max_blocks
        counts = queries = None
        if selected is not None:
            # Each query selects a block at most once, so max_q slots per block suffice.
            counts = torch.zeros(owners, device=q.device, dtype=torch.int32)
            queries = torch.empty((owners, max_q), device=q.device, dtype=torch.int32)
            _build_reverse_index[(triton.cdiv(max_q * topk, 256), hkv, batch)](
                selected, cu_q, counts, queries, TOTAL_Q=total_q, TOPK=topk, HKV=hkv,
                MAX_Q=max_q, MAX_BLOCKS=max_blocks, TILE=256, num_warps=4,
            )
        query_split = 64
        rows = max(16, gp if d > 64 else 4 * gp)
        _dkdv_kernel[(owners, triton.cdiv(max_q, query_split))](
            q, k, v, dout, lse, delta, cu_q, cu_k, counts, queries, dk, dv,
            HQ=hq, HKV=hkv, G=group, GP=gp, D=d, MAX_Q=max_q, MAX_BLOCKS=max_blocks,
            BS=block_size, BD=bd, M=rows, QUERY_SPLIT=query_split, SCALE=scale,
            num_warps=8, num_stages=1 if d > 64 else 2,
        )
    return dq, dk.to(k.dtype), dv.to(v.dtype)
