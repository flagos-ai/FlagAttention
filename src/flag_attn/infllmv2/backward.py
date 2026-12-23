# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Sparse backward with a query dQ pass and KV-owned grouped reductions.

The reverse index is built in backward and its cost is part of backward timing.
Each query keeps its own selection. Only contributions to the SAME KV block
are grouped; no query tokens are forced to share a TopK decision.

This is not a deterministic backward: split tasks still use FP32 atomic add.
The reverse index uses one bit per query for each KV block owner.
Non-compact selections (repeated, descending, or interleaved padded IDs)
fall back to per-rank accumulation to preserve multiplicity.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _build_reverse_index(
    Selected,
    CuQ,
    QueryBits,
    TOTAL_Q: tl.constexpr,
    TOPK: tl.constexpr,
    HKV: tl.constexpr,
    WORDS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TILE: tl.constexpr,
):
    tile, hk, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    edge = tile * TILE + tl.arange(0, TILE)
    qi, rank = edge // TOPK, edge % TOPK
    block = tl.load(Selected + (hk * TOTAL_Q + qs + qi) * TOPK + rank, mask=qi < qe - qs, other=-1)
    valid = (qi < qe - qs) & (qi // 32 < WORDS) & (block >= 0) & (block < MAX_BLOCKS)
    owner = (batch * HKV + hk) * MAX_BLOCKS + tl.maximum(block, 0)
    # An edge owns a unique bit, so atomic addition is equivalent to OR.
    # No subsequent write depends on the returned value of a contended atomic.
    tl.atomic_add(QueryBits + owner.to(tl.int64) * WORDS + qi // 32,
                  1 << (qi % 32), mask=valid, sem="relaxed")


@triton.jit
def _dq_kernel(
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
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    TOTAL_Q: tl.constexpr,
    TOPK: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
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
    tl.store(Delta + (qs + qi) * HQ + head, delta, g < G)
    dq = tl.zeros((M, BD), tl.float32)
    limit = ke - ks - (qe - qs) + qi + 1
    for rank in tl.range(0, TOPK):
        block = tl.load(Selected + (hk * TOTAL_Q + qs + qi) * TOPK + rank)
        if (block >= 0) & (block < tl.cdiv(ke - ks, BS)):
            pos = block * BS + n
            valid = pos < ke - ks
            if CAUSAL:
                valid = valid & (pos < limit)
            kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
            k = tl.load(K + kv, valid[:, None] & (d[None, :] < D), 0)
            v = tl.load(V + kv, valid[:, None] & (d[None, :] < D), 0)
            logits = tl.dot(q, tl.trans(k)) * SCALE
            p = tl.where(
                (g[:, None] < G) & valid[None, :] & (lse[:, None] != float("-inf")), tl.exp(logits - lse[:, None]), 0.0
            )
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None]) * SCALE
            dq += tl.dot(ds.to(k.dtype), k)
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
    QueryBits,
    DK,
    DV,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    D: tl.constexpr,
    WORDS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
    M: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    owner, split = tl.program_id(0), tl.program_id(1)
    word_offset = owner.to(tl.int64) * WORDS + 2 * split
    low = tl.load(QueryBits + word_offset)
    high = tl.load(QueryBits + word_offset + 1, 2 * split + 1 < WORDS, 0)
    if (low | high) == 0:
        return
    block = owner % MAX_BLOCKS
    hk = owner // MAX_BLOCKS % HKV
    batch = owner // (MAX_BLOCKS * HKV)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    ks, ke = tl.load(CuK + batch), tl.load(CuK + batch + 1)
    if block * BS >= ke - ks:
        return
    m, n, d = tl.arange(0, M), tl.arange(0, BS), tl.arange(0, BD)
    head = hk * G + m % GP
    pos = block * BS + n
    kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
    kv_mask = (pos[:, None] < ke - ks) & (d[None, :] < D)
    k, v = tl.load(K + kv, kv_mask, 0), tl.load(V + kv, kv_mask, 0)
    dk, dv = tl.zeros((BS, BD), tl.float32), tl.zeros((BS, BD), tl.float32)
    for offset in tl.range(0, 64, M // GP):
        slot = offset + m // GP
        qi = split * 64 + slot
        bits = tl.where(slot < 32, low, high)
        active = ((bits >> (slot % 32)) & 1) != 0
        valid_m = active & (slot < 64) & (qi < qe - qs) & (m % GP < G)
        qoff = (qs + qi[:, None]) * HQ * D + head[:, None] * D + d[None, :]
        q = tl.load(Q + qoff, valid_m[:, None] & (d[None, :] < D), 0)
        do = tl.load(DO + qoff, valid_m[:, None] & (d[None, :] < D), 0)
        lse = tl.load(LSE + (qs + qi) * HQ + head, valid_m, other=float("-inf"))
        delta = tl.load(Delta + (qs + qi) * HQ + head, valid_m, 0)
        valid = valid_m[:, None] & (pos[None, :] < ke - ks) & (lse[:, None] != float("-inf"))
        if CAUSAL:
            valid = valid & (pos[None, :] < ke - ks - (qe - qs) + qi[:, None] + 1)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        p = tl.where(valid, tl.exp(logits - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None]) * SCALE
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
    # One update per element per 64 query positions, not per query.
    tl.atomic_add(DK + kv, dk, kv_mask, sem="relaxed")
    tl.atomic_add(DV + kv, dv, kv_mask, sem="relaxed")



def _per_rank_backward(q, k, v, out, dout, lse, selected, cu_q, cu_k, max_q, block_size, softmax_scale, causal):
    from .forward import _cast_fp32_kernel, _sparse_attention_gqa_backward_kernel

    total_q, hq, d = q.shape
    hkv = k.shape[1]
    scale = softmax_scale if softmax_scale is not None else d**-0.5
    dq = torch.empty_like(q)
    dk_acc = torch.zeros_like(k, dtype=torch.float32)
    dv_acc = torch.zeros_like(v, dtype=torch.float32)
    topk = selected.shape[-1]
    block_m = max(16, triton.next_power_of_2(hq // hkv))
    _sparse_attention_gqa_backward_kernel[(max_q, hkv, cu_q.numel() - 1)](
        q,
        k,
        v,
        selected,
        out,
        dout,
        lse,
        dq,
        dk_acc,
        dv_acc,
        cu_q,
        cu_k,
        hq=hq,
        hkv=hkv,
        group=hq // hkv,
        d=d,
        total_q=total_q,
        scale=scale,
        topk=topk,
        sparse_block=block_size,
        causal=causal,
        block_m=block_m,
        block_n=block_size,
        block_d=triton.next_power_of_2(d),
        num_warps=8,
        num_stages=3,
    )
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    for source, target in ((dk_acc, dk), (dv_acc, dv)):
        n_elements = source.numel()
        _cast_fp32_kernel[(triton.cdiv(n_elements, 256),)](source, target, n_elements, block=256)
    return dq, dk, dv

def sparse_backward(
    q, k, v, out, dout, lse, selected, cu_q, cu_k, max_q, block_size=64, softmax_scale=None, causal=True
):
    """Compute dQ/dK/dV, including fresh reverse-index construction each call.

    The host read for max_K synchronizes the device. Timing includes the
    reverse index as well as the attention-gradient kernels.
    """
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    # Prove one edge per (query, block) before using the bitmap. Combine
    # the check with the existing max-length readback. A nonnegative ID
    # after padding, a repeated ID or a descending pair needs the rank loop.
    prev, curr = selected[..., :-1], selected[..., 1:]
    noncompact = ((curr >= 0) & ((prev < 0) | (curr <= prev))).any()
    maximum = (cu_k[1:] - cu_k[:-1]).max()
    max_k, fallback = torch.stack((maximum, noncompact.to(maximum.dtype))).tolist()
    if fallback:
        return _per_rank_backward(
            q, k, v, out, dout, lse, selected, cu_q, cu_k, max_q, block_size, softmax_scale, causal
        )
    max_blocks = triton.cdiv(max_k, block_size)
    owners = (cu_q.numel() - 1) * hkv * max_blocks
    words = triton.cdiv(max_q, 32)
    query_bits = torch.zeros((owners, words), device=q.device, dtype=torch.int32)
    topk = selected.shape[-1]
    _build_reverse_index[(triton.cdiv(max_q * topk, 256), hkv, cu_q.numel() - 1)](
        selected,
        cu_q,
        query_bits,
        TOTAL_Q=total_q,
        TOPK=topk,
        HKV=hkv,
        WORDS=words,
        MAX_BLOCKS=max_blocks,
        TILE=256,
        num_warps=4,
    )
    dq = torch.empty_like(q)
    delta = torch.empty((total_q, hq), device=q.device, dtype=torch.float32)
    dk, dv = torch.zeros_like(k, dtype=torch.float32), torch.zeros_like(v, dtype=torch.float32)
    scale = d**-0.5 if softmax_scale is None else softmax_scale
    _dq_kernel[(max_q, hkv, cu_q.numel() - 1)](
        q,
        k,
        v,
        out,
        dout,
        lse,
        selected,
        cu_q,
        cu_k,
        dq,
        delta,
        HQ=hq,
        HKV=hkv,
        G=group,
        D=d,
        TOTAL_Q=total_q,
        TOPK=topk,
        BS=block_size,
        SCALE=scale,
        CAUSAL=causal,
        M=max(16, triton.next_power_of_2(group)),
        BD=triton.next_power_of_2(d),
        num_warps=4,
        num_stages=2,
    )
    if owners:
        gp = triton.next_power_of_2(group)
        _dkdv_kernel[(owners, triton.cdiv(max_q, 64))](
            q,
            k,
            v,
            dout,
            lse,
            delta,
            cu_q,
            cu_k,
            query_bits,
            dk,
            dv,
            HQ=hq,
            HKV=hkv,
            G=group,
            GP=gp,
            D=d,
            WORDS=words,
            MAX_BLOCKS=max_blocks,
            BS=block_size,
            BD=triton.next_power_of_2(d),
            M=max(16, 4 * gp),
            SCALE=scale,
            CAUSAL=causal,
            num_warps=8,
            num_stages=2,
        )
    return dq, dk.to(k.dtype), dv.to(v.dtype)
