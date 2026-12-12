# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""KV-owned reverse index with no atomics in the owned path.

``max_q <= 128`` uses one writer per KV element, so dK/dV are deterministic
by construction. ``max_q > 128`` splits the contributors across tasks and
accumulates dK/dV with FP32 atomics, which is order-dependent.
"""

import torch
import triton
import triton.language as tl

from .kernels import reverse_index_kernel
from .owned_backward import dkdv_owned_kernel


@triton.jit
def dq_kernel(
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
        # A stale or hostile block id must not form an out-of-range address.
        legal = (block >= 0) & (block < tl.cdiv(ke - ks, BS))
        if legal:
            pos = block * BS + n
            valid = pos < ke - ks
            if CAUSAL:
                valid = valid & (pos < limit)
            kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
            k = tl.load(K + kv, valid[:, None] & (d[None, :] < D), 0)
            v = tl.load(V + kv, valid[:, None] & (d[None, :] < D), 0)
            logits = tl.dot(q, tl.trans(k)) * SCALE
            p = tl.where(
                (g[:, None] < G) & valid[None, :] & (lse[:, None] != float("-inf")),
                tl.exp(logits - lse[:, None]),
                0.0,
            )
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None]) * SCALE
            dq += tl.dot(ds.to(k.dtype), k)
    tl.store(DQ + qoff, dq, mask)


@triton.jit
def dkdv_kernel(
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
    BD: tl.constexpr,
    M: tl.constexpr,
    QUERY_SPLIT: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    task = tl.program_id(0)
    splits: tl.constexpr = tl.cdiv(MAX_Q, QUERY_SPLIT)
    owner = task // splits
    start = (task % splits) * QUERY_SPLIT
    block = owner % MAX_BLOCKS
    hk = owner // MAX_BLOCKS % HKV
    batch = owner // (MAX_BLOCKS * HKV)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    ks, ke = tl.load(CuK + batch), tl.load(CuK + batch + 1)
    end = tl.minimum(qe - qs, start + QUERY_SPLIT)
    if start >= end:
        return
    m, n, d = tl.arange(0, M), tl.arange(0, BS), tl.arange(0, BD)
    head = hk * G + m % GP
    pos = block * BS + n
    kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
    kv_mask = (pos[:, None] < ke - ks) & (d[None, :] < D)
    k, v = tl.load(K + kv, kv_mask, 0), tl.load(V + kv, kv_mask, 0)
    dk, dv = tl.zeros((BS, BD), tl.float32), tl.zeros((BS, BD), tl.float32)
    for offset in tl.range(start, end, M // GP):
        slot = offset + m // GP
        multiplicity = tl.load(Queries + owner * MAX_Q + slot, slot < end, 0)
        valid_m = (slot < end) & (m % GP < G) & (multiplicity > 0)
        qi = tl.where(valid_m, slot, 0)
        qoff = (qs + qi[:, None]) * HQ * D + head[:, None] * D + d[None, :]
        q = tl.load(Q + qoff, valid_m[:, None] & (d[None, :] < D), 0)
        do = tl.load(DO + qoff, valid_m[:, None] & (d[None, :] < D), 0)
        lse = tl.load(LSE + (qs + qi) * HQ + head, valid_m, other=float("-inf"))
        delta = tl.load(Delta + (qs + qi) * HQ + head, valid_m, 0)
        valid = valid_m[:, None] & (pos[None, :] < ke - ks) & (lse[:, None] != float("-inf"))
        if CAUSAL:
            valid = valid & (pos[None, :] < ke - ks - (qe - qs) + qi[:, None] + 1)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        p = tl.where(valid, tl.exp(logits - lse[:, None]) * multiplicity[:, None], 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None]) * SCALE
        ds = tl.where(valid, ds, 0.0)
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
    tl.atomic_add(DK + kv, dk, kv_mask, sem="relaxed")
    tl.atomic_add(DV + kv, dv, kv_mask, sem="relaxed")


def sparse_backward(
    q, k, v, out, dout, lse, selected, cu_q, cu_k, max_q, block_size=64, softmax_scale=None, causal=True,
    *, _max_k=None,
):
    from .forward import _capturing, _check, _check_sparse, _packed_lengths

    _check_sparse(q, k, v, selected, cu_q, cu_k, max_q, block_size)
    _check(q, out, dout, lse)
    if _capturing(q.device):
        raise ValueError("Ascend InfLLM-V2 backward does not support NPU graph capture")
    if any(t.shape != q.shape or t.dtype != q.dtype for t in (out, dout)):
        raise ValueError("out and dout must match q")
    if lse.shape != q.shape[:2] or lse.dtype != torch.float32:
        raise ValueError("lse must be float32 with shape [total_q, Hq]")
    if _max_k is None:
        _max_k = _packed_lengths(q, k, cu_q, cu_k, max_q)
    if not q.numel() or not k.numel():
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    if max(q.numel(), k.numel(), selected.numel()) > 2**31 - 1:
        raise ValueError("Ascend InfLLM-V2 backward requires 32-bit element offsets")
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    max_blocks = triton.cdiv(_max_k, block_size)
    owners = (cu_q.numel() - 1) * hkv * max_blocks
    query_capacity = triton.cdiv(max_q, 8) * 8
    query_tile = triton.next_power_of_2(max_q)
    topk = selected.shape[-1]
    if owners * query_capacity > 2**31 - 1:
        raise ValueError("Ascend InfLLM-V2 reverse index requires 32-bit element offsets")
    if max_q * hkv * (cu_q.numel() - 1) > 2**31 - 1:
        raise ValueError("backward grid exceeds 32-bit indexing")
    queries = torch.empty((owners, query_capacity), device=q.device, dtype=torch.int32)
    reverse_index_kernel[(owners,)](
        selected,
        cu_q,
        queries,
        TOTAL_Q=total_q,
        TOPK=topk,
        HKV=hkv,
        MAX_Q=query_capacity,
        MAX_BLOCKS=max_blocks,
        # Bounded live tile: a full max_q x topk block overflows AIV UB.
        BQ=min(query_tile, 128),
        BK=min(triton.next_power_of_2(topk), 64),
        num_warps=4,
    )
    # Schedule every owner from host-visible bounds. Empty splits return
    # before any KV load. Autograd can switch streams during graph capture,
    # so reading device counts here would introduce an unsafe host sync.
    query_split = 64
    num_tasks = owners * triton.cdiv(max_q, query_split)
    dq = torch.empty_like(q)
    delta = torch.empty((total_q, hq), device=q.device, dtype=torch.float32)
    if max_q <= 128:
        dk, dv = torch.empty_like(k), torch.empty_like(v)
    else:
        dk, dv = torch.zeros_like(k, dtype=torch.float32), torch.zeros_like(v, dtype=torch.float32)
    scale = d**-0.5 if softmax_scale is None else softmax_scale
    dq_kernel[(max_q, hkv, cu_q.numel() - 1)](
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
    if max_q <= 128:
        gp = triton.next_power_of_2(group)
        dkdv_owned_kernel[(owners,)](
            q,
            k,
            v,
            dout,
            lse,
            delta,
            cu_q,
            cu_k,
            queries,
            dk,
            dv,
            HQ=hq,
            HKV=hkv,
            G=group,
            GP=gp,
            D=d,
            MAX_Q=query_capacity,
            MAX_BLOCKS=max_blocks,
            BS=block_size,
            BD=triton.next_power_of_2(d),
            # One query's GQA rows keep Q/DO address bases constant.
            M=max(16, gp),
            SCALE=scale,
            CAUSAL=causal,
            num_warps=8,
            num_stages=2,
        )
        return dq, dk, dv
    if num_tasks:
        gp = triton.next_power_of_2(group)
        dkdv_kernel[(num_tasks,)](
            q,
            k,
            v,
            dout,
            lse,
            delta,
            cu_q,
            cu_k,
            queries,
            dk,
            dv,
            HQ=hq,
            HKV=hkv,
            G=group,
            GP=gp,
            D=d,
            MAX_Q=query_capacity,
            MAX_BLOCKS=max_blocks,
            BS=block_size,
            BD=triton.next_power_of_2(d),
            M=max(16, 4 * gp),
            QUERY_SPLIT=query_split,
            SCALE=scale,
            CAUSAL=causal,
            num_warps=8,
            num_stages=2,
        )
    return dq, dk.to(k.dtype), dv.to(v.dtype)
