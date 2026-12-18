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
from .owned_backward import _dkdv_tile, dkdv_owned_kernel

# One AIV kernel must fit the BiSheng code-size budget. The dK/dV tile is
# next_pow2(block_size) x next_pow2(head_dim); 64x128 compiles, while 96x128
# (a 128x128 tile) overflows at 1,114,112 bits against 1,048,576 available.
_MAX_BACKWARD_TILE = 64 * 128


def _check_backward_tile(block_size, head_dim):
    bn = max(16, triton.next_power_of_2(block_size))
    bd = triton.next_power_of_2(head_dim)
    if bn * bd > _MAX_BACKWARD_TILE:
        raise ValueError(
            "Ascend InfLLM-V2 backward supports dK/dV tiles up to 64x128: "
            f"block_size={block_size} with head_dim={head_dim} needs {bn}x{bd}, which exceeds the "
            "BiSheng code-size budget (1,114,112 bits needed for 128x128, 1,048,576 available). "
            "Use block_size=64 with head_dim 64 or 128."
        )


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
    BN: tl.constexpr,
):
    qi, hk, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    ks, ke = tl.load(CuK + batch), tl.load(CuK + batch + 1)
    if qi >= qe - qs:
        return
    g, d, n = tl.arange(0, M), tl.arange(0, BD), tl.arange(0, BN)
    head = hk * G + g
    qoff = (qs + qi) * HQ * D + head[:, None] * D + d[None, :]
    mask = (g[:, None] < G) & (d[None, :] < D)
    lse = tl.load(LSE + (qs + qi) * HQ + head, g < G, other=float("-inf"))
    active = (g < G) & (lse != float("-inf"))
    input_mask = mask & active[:, None]
    q = tl.load(Q + qoff, input_mask, 0)
    o = tl.load(O + qoff, input_mask, 0)
    do = tl.load(DO + qoff, input_mask, 0)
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
            valid = (n < BS) & (pos < ke - ks)
            if CAUSAL:
                valid = valid & (pos < limit)
            kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
            k = tl.load(K + kv, valid[:, None] & (d[None, :] < D), 0)
            v = tl.load(V + kv, valid[:, None] & (d[None, :] < D), 0)
            logits = tl.dot(q, tl.trans(k)) * SCALE
            pair = active[:, None] & valid[None, :]
            p = tl.exp(logits - lse[:, None])
            dp = tl.dot(do, tl.trans(v))
            # A masked probability of zero cannot suppress a nonfinite dp
            # or delta. Remove the invalid pair after forming ds.
            ds = tl.where(pair, p * (dp - delta[:, None]) * SCALE, 0.0)
            dq += tl.dot(ds.to(k.dtype), k)
    tl.store(DQ + qoff, tl.where(active[:, None], dq, 0.0), mask)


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
    BN: tl.constexpr,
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
    m, n, d = tl.arange(0, M), tl.arange(0, BN), tl.arange(0, BD)
    page_offset = tl.program_id(1) * BN
    start_token = block * BS + page_offset
    pos = start_token + n
    kv = (ks + pos[:, None]) * HKV * D + hk * D + d[None, :]
    valid_n = (page_offset + n < BS) & (pos < ke - ks)
    kv_mask = valid_n[:, None] & (d[None, :] < D)
    k, v = tl.load(K + kv, kv_mask, 0), tl.load(V + kv, kv_mask, 0)
    dk, dv = tl.zeros((BN, BD), tl.float32), tl.zeros((BN, BD), tl.float32)
    for offset in tl.range(start, end, M // GP):
        dk, dv = _dkdv_tile(
            Q, DO, LSE, Delta, Queries, k, v, dk, dv, owner, qs, ke - ks, qe - qs, hk, offset, end,
            m, d, start_token, pos, valid_n, HQ, G, GP, D, MAX_Q, M, SCALE, CAUSAL,
        )
    tl.atomic_add(DK + kv, dk, kv_mask, sem="relaxed")
    tl.atomic_add(DV + kv, dv, kv_mask, sem="relaxed")


def sparse_backward(
    q, k, v, out, dout, lse, selected, cu_q, cu_k, max_q, block_size=64, softmax_scale=None, causal=True,
    *, _max_k=None,
):
    from .forward import _capturing, _check, _check_sparse, _packed_lengths

    _check_sparse(q, k, v, selected, cu_q, cu_k, max_q, block_size)
    _check(q, out, dout, lse)
    _check_backward_tile(block_size, q.shape[-1])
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
    block_d = triton.next_power_of_2(d)
    # Bound the local work tile for masked nonfinite accumulation. Subtiles
    # partition a reverse-index owner into disjoint KV positions.
    block_n = min(max(16, triton.next_power_of_2(block_size)), max(16, 4096 // block_d))
    kv_subtiles = triton.cdiv(block_size, block_n)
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
        BN=max(16, triton.next_power_of_2(block_size)),
        num_warps=4,
        num_stages=2,
    )
    if max_q <= 128:
        gp = triton.next_power_of_2(group)
        dkdv_owned_kernel[(owners, kv_subtiles)](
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
            BN=block_n,
            BD=block_d,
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
        dkdv_kernel[(num_tasks, kv_subtiles)](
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
            BN=block_n,
            BD=block_d,
            # Keep the per-query operands bounded even for wider GQA.
            M=max(16, gp, min(4 * gp, 2048 // block_d)),
            QUERY_SPLIT=query_split,
            SCALE=scale,
            CAUSAL=causal,
            num_warps=8,
            num_stages=2,
        )
    return dq, dk.to(k.dtype), dv.to(v.dtype)
