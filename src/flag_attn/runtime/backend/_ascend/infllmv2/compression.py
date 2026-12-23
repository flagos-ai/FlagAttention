# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Fused coalesced means with device-resident packed metadata."""

import torch
import triton
import triton.language as tl


@triton.jit
def snapshot_lengths_kernel(
    CuQ, CuK, SafeQ, SafeK, Valid, Cu1, Cu2,
    TOTAL_Q: tl.constexpr, TOTAL_K: tl.constexpr, MAX_Q: tl.constexpr, MAX_K: tl.constexpr,
    BATCH: tl.constexpr, BLOCK: tl.constexpr,
    WINDOW1: tl.constexpr, STRIDE1: tl.constexpr, WINDOW2: tl.constexpr, STRIDE2: tl.constexpr,
):
    b = tl.arange(0, BLOCK)
    if CuQ is None:
        qs, qe = b, b + 1
    else:
        qs = tl.load(CuQ + b, b <= BATCH, 0)
        qe = tl.load(CuQ + b + 1, b < BATCH, 0)
    ks = tl.load(CuK + b, b <= BATCH, 0)
    ke = tl.load(CuK + b + 1, b < BATCH, 0)
    # Clamp before subtracting so malformed int32 values cannot wrap.
    q_len = tl.minimum(tl.maximum(qe, 0), TOTAL_Q) - tl.minimum(tl.maximum(qs, 0), TOTAL_Q)
    k_len = tl.minimum(tl.maximum(ke, 0), TOTAL_K) - tl.minimum(tl.maximum(ks, 0), TOTAL_K)
    bad_interval = (qs < 0) | (qe > TOTAL_Q) | (ks < 0) | (ke > TOTAL_K)
    bad_interval |= (qs > qe) | (ks > ke) | (q_len > k_len) | (q_len > MAX_Q) | (k_len > MAX_K)
    bad_start = (b == 0) & ((qs != 0) | (ks != 0))
    bad_end = (b == BATCH) & ((qs != TOTAL_Q) | (ks != TOTAL_K))
    valid = tl.max((bad_start | bad_end | ((b < BATCH) & bad_interval)).to(tl.int32), 0) == 0
    # Every downstream kernel sees the same validated snapshot. Zero bounds
    # give invalid inputs no accessible tokens or query rows.
    tl.store(SafeQ + b, tl.where(valid, qs, 0), b <= BATCH)
    tl.store(SafeK + b, tl.where(valid, ks, 0), b <= BATCH)
    tl.store(Valid, valid)
    if Cu1 is not None:
        fine = tl.where(valid & (b < BATCH) & (k_len >= WINDOW1), (k_len - WINDOW1) // STRIDE1 + 1, 0)
        coarse = tl.where(valid & (b < BATCH) & (k_len >= WINDOW2), (k_len - WINDOW2) // STRIDE2 + 1, 0)
        tl.store(Cu1 + b + 1, tl.cumsum(fine, 0), b < BATCH)
        tl.store(Cu2 + b + 1, tl.cumsum(coarse, 0), b < BATCH)
        tl.store(Cu1, 0)
        tl.store(Cu2, 0)


@triton.jit
def compress_k_kernel(
    k_ptr,
    out_ptr,
    cu_in_ptr,
    cu_out_ptr,
    hkv: tl.constexpr,
    d: tl.constexpr,
    kernel_size: tl.constexpr,
    stride: tl.constexpr,
    block_window: tl.constexpr,
    block_d: tl.constexpr,
):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    in_start = tl.load(cu_in_ptr + batch)
    in_end = tl.load(cu_in_ptr + batch + 1)
    out_start = tl.load(cu_out_ptr + batch)
    out_end = tl.load(cu_out_ptr + batch + 1)
    if out_start + chunk >= out_end:
        return
    offs_w = tl.arange(0, block_window)
    offs_d = tl.arange(0, block_d)
    token = in_start + chunk * stride + offs_w
    ptrs = k_ptr + token[:, None] * hkv * d + head * d + offs_d[None, :]
    values = tl.load(
        ptrs,
        mask=(offs_w[:, None] < kernel_size) & (token[:, None] < in_end) & (offs_d[None, :] < d),
        other=0.0,
    ).to(tl.float32)
    mean = tl.sum(values, axis=0) / kernel_size
    out_ptrs = out_ptr + (out_start + chunk) * hkv * d + head * d + offs_d
    tl.store(out_ptrs, mean, mask=offs_d < d)


@triton.jit
def paired_compression_kernel(
    K, Out1, Out2, CuIn, Cu1, Cu2, HKV: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr, Keys=None, HEAD_MAJOR: tl.constexpr = False,
    UNIFORM: tl.constexpr = False,
    SafeQ=None, SafeK=None, Valid=None, TOTAL_K: tl.constexpr = 0,
):
    index_ty: tl.constexpr = tl.int64 if WIDE_OFFSETS else tl.int32
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start, end = tl.load(CuIn + batch), tl.load(CuIn + batch + 1)
    if UNIFORM:
        # Single-sequence decode derives offsets from the validated length.
        valid = (start == 0) & (end == TOTAL_K)
        start = tl.where(valid, start, 0)
        end = tl.where(valid, TOTAL_K, 0)
        length = end - start
        count1 = tl.where(length >= 32, (length - 32) // 16 + 1, 0)
        count2 = tl.where(length >= 128, (length - 128) // 64 + 1, 0)
        s1, e1 = 0, count1
        s2, e2 = 0, count2
        if tile == 0 and head == 0:
            index = tl.arange(0, 2)
            tl.store(SafeQ + index, tl.where(valid, index, 0))
            tl.store(SafeK + index, index * end)
            tl.store(Valid, valid)
            tl.store(Cu1 + index, index * count1)
            tl.store(Cu2 + index, index * count2)
    else:
        s1, e1 = tl.load(Cu1 + batch), tl.load(Cu1 + batch + 1)
        s2, e2 = tl.load(Cu2 + batch), tl.load(Cu2 + batch + 1)
    if tile * 4 < e1 - s1:
        row, dim = tl.arange(0, 128), tl.arange(0, BD)
        pos = start.to(index_ty) + tile * 64 + row
        values = tl.load(
            K + pos[:, None] * HKV * D + head * D + dim[None, :], (pos[:, None] < end) & (dim[None, :] < D), other=0.0
        ).to(tl.float32)
        coarse = tl.sum(values, 0) / 128
        if HEAD_MAJOR:
            # Single-sequence decode consumes a head-major combined key tensor
            # directly in the product BMM, avoiding a separate packing copy.
            total2 = e2 - s2
            key_extent = (e1 - s1) + total2
            out_base = Keys + (head * key_extent + s2) * D + dim
            tl.store(out_base + tile * D, coarse, (tile < e2 - s2) & (dim < D))
        else:
            tl.store(Out2 + (s2.to(index_ty) + tile) * HKV * D + head * D + dim, coarse, (tile < e2 - s2) & (dim < D))
        for offset in tl.static_range(0, 4):
            # A register gather of the shared 128-row tile lowers to scalar
            # indexed work on this backend. Coalesced reloads retain the exact
            # original 32-row reduction and reuse the immediately preceding K
            # tile through the cache without keeping the whole tile live.
            fine_pos = start.to(index_ty) + tile * 64 + offset * 16 + tl.arange(0, 32)
            window = tl.load(K + fine_pos[:, None] * HKV * D + head * D + dim[None, :],
                             (fine_pos[:, None] < end) & (dim[None, :] < D), other=0.0).to(tl.float32)
            fine = tl.sum(window, 0) / 32
            index = tile * 4 + offset
            if HEAD_MAJOR:
                tl.store(
                    out_base + (total2 + index) * D, fine,
                    (index < e1 - s1) & (dim < D),
                )
            else:
                tl.store(Out1 + (s1.to(index_ty) + index) * HKV * D + head * D + dim, fine, (index < e1 - s1) & (dim < D))


def compression_capacity(total, maximum, batch, window, stride):
    per_sequence = max(0, (maximum - window) // stride + 1)
    # Sum of integer quotients is bounded by the quotient of the sum.
    # A window shorter than the stride can add one partial stride per sequence.
    capacity = min(total, batch * per_sequence, total // stride + (batch if window < stride else 0))
    return per_sequence, capacity


@triton.jit
def short_chunk_compression_kernel(
    K, Out1, Out2, CuQ, CuK, Meta, TOTAL_Q, TOTAL_K, N1, N2,
    HKV: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, WIDE_OFFSETS: tl.constexpr,
):
    """Single-sequence short chunk: validate bounds and compress in one launch.

    Reads only shape-derived K addresses so malformed metadata cannot cause an
    out-of-bounds access; Meta holds the validated single-sequence snapshot and
    the status predicate read by the host before any consumer launch.
    """
    index_ty: tl.constexpr = tl.int64 if WIDE_OFFSETS else tl.int32
    tile, head = tl.program_id(0), tl.program_id(1)
    if tile == 0 and head == 0:
        q0 = tl.load(CuQ)
        q1 = tl.load(CuQ + 1)
        k0 = tl.load(CuK)
        k1 = tl.load(CuK + 1)
        valid = (q0 == 0) & (q1 == TOTAL_Q) & (k0 == 0) & (k1 == TOTAL_K)
        tl.store(Meta + 0, 0)
        tl.store(Meta + 1, TOTAL_Q)
        tl.store(Meta + 4, 0)
        tl.store(Meta + 5, TOTAL_K)
        tl.store(Meta + 8, 0)
        tl.store(Meta + 9, N1)
        tl.store(Meta + 12, 0)
        tl.store(Meta + 13, N2)
        tl.store(Meta + 16, valid.to(tl.int32))
    if tile * 4 < N1:
        row, dim = tl.arange(0, 128), tl.arange(0, BD)
        pos = tile * 64 + row
        values = tl.load(
            K + pos[:, None].to(index_ty) * HKV * D + head * D + dim[None, :],
            (pos[:, None] < TOTAL_K) & (dim[None, :] < D),
            other=0.0,
        ).to(tl.float32)
        coarse = tl.sum(values, 0) / 128
        tl.store(
            Out2 + tile.to(index_ty) * HKV * D + head * D + dim,
            coarse,
            (tile < N2) & (dim < D),
        )
        for offset in tl.static_range(0, 4):
            fine_pos = tile * 64 + offset * 16 + tl.arange(0, 32)
            window = tl.load(
                K + fine_pos[:, None].to(index_ty) * HKV * D + head * D + dim[None, :],
                (fine_pos[:, None] < TOTAL_K) & (dim[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            fine = tl.sum(window, 0) / 32
            index = tile * 4 + offset
            tl.store(
                Out1 + index.to(index_ty) * HKV * D + head * D + dim,
                fine,
                (index < N1) & (dim < D),
            )


def compress_pair_chunk(k, cu_q, cu_k, max_q, max_k):
    """Compress and validate a single-sequence short chunk in one launch.

    Returns ``(k1, k2, meta)`` where meta holds the safe snapshot offsets and
    ``meta[16]`` is the validation predicate. Callers must check the predicate
    before launching consumers.
    """
    n1 = max(0, (max_k - 32) // 16 + 1)
    n2 = max(0, (max_k - 128) // 64 + 1)
    hkv, d = k.shape[1:]
    compressed = torch.empty((n1 + n2, hkv, d), dtype=k.dtype, device=k.device)
    k1 = compressed[:n1]
    k2 = compressed[n1:]
    meta = torch.empty((17,), dtype=torch.int32, device=k.device)
    if n1:
        short_chunk_compression_kernel[(triton.cdiv(n1, 4), hkv)](
            k, k1, k2, cu_q, cu_k, meta, max_q, max_k, n1, n2,
            HKV=hkv, D=d, BD=triton.next_power_of_2(d),
            WIDE_OFFSETS=max(k.numel(), k1.numel(), k2.numel()) > 2**31 - 1,
            num_warps=4,
        )
    return k1, k2, meta


def compress_pair(k, cu_seqlens_k, max_k, offsets):
    """Use the same snapshot and prefix sums as the validation kernel."""
    batch = cu_seqlens_k.numel() - 1
    n1, total1 = compression_capacity(k.shape[0], max_k, batch, 32, 16)
    _, total2 = compression_capacity(k.shape[0], max_k, batch, 128, 64)
    hkv, d = k.shape[1:]
    k1 = torch.empty((total1, hkv, d), dtype=k.dtype, device=k.device)
    k2 = torch.empty((total2, hkv, d), dtype=k.dtype, device=k.device)
    cu1, cu2 = offsets
    if n1:
        paired_compression_kernel[(triton.cdiv(n1, 4), hkv, batch)](
            k, k1, k2, cu_seqlens_k, cu1, cu2, HKV=hkv, D=d, BD=triton.next_power_of_2(d),
            WIDE_OFFSETS=max(k.numel(), k1.numel(), k2.numel()) > 2**31 - 1,
            num_warps=4,
        )
    return k1, cu1, k2, cu2


def compress_pair_chunk_offsets(k, cu_seqlens_k, max_k, offsets):
    """Compress a validated single sequence into one shared key allocation."""
    n1, total1 = compression_capacity(k.shape[0], max_k, 1, 32, 16)
    _, total2 = compression_capacity(k.shape[0], max_k, 1, 128, 64)
    hkv, d = k.shape[1:]
    compressed = torch.empty((total1 + total2, hkv, d), dtype=k.dtype, device=k.device)
    k1 = compressed[:total1]
    k2 = compressed[total1:]
    cu1, cu2 = offsets
    if n1:
        paired_compression_kernel[(triton.cdiv(n1, 4), hkv, 1)](
            k, k1, k2, cu_seqlens_k, cu1, cu2, HKV=hkv, D=d, BD=triton.next_power_of_2(d),
            WIDE_OFFSETS=max(k.numel(), k1.numel(), k2.numel()) > 2**31 - 1,
            num_warps=4,
        )
    return k1, cu1, k2, cu2


def compress_pair_decode(k, cu_seqlens_k, max_k, offsets):
    """Single-sequence decode pair written directly as one head-major key tensor."""
    batch = cu_seqlens_k.numel() - 1
    if batch != 1:
        raise ValueError("head-major decode compression requires a single sequence")
    n1, total1 = compression_capacity(k.shape[0], max_k, batch, 32, 16)
    _, total2 = compression_capacity(k.shape[0], max_k, batch, 128, 64)
    hkv, d = k.shape[1:]
    keys = torch.empty((hkv, total1 + total2, d), dtype=k.dtype, device=k.device)
    cu1, cu2 = offsets
    if n1:
        paired_compression_kernel[(triton.cdiv(n1, 4), hkv, batch)](
            k, None, None, cu_seqlens_k, cu1, cu2, HKV=hkv, D=d, BD=triton.next_power_of_2(d),
            WIDE_OFFSETS=max(k.numel(), keys.numel()) > 2**31 - 1,
            Keys=keys, HEAD_MAJOR=True, num_warps=4,
        )
    return keys, total2


def compress_pair_batch1(
    k, cu_seqlens_k, max_k, offsets, safe_q, safe_k, valid, *, head_major=False,
):
    """Validate single-sequence bounds and compress in one launch.

    When head_major is set, returns ``(keys, coarse_extent)`` for the fused
    decode selector; otherwise returns the regular ``(k1, cu1, k2, cu2)``.
    """
    n1, total1 = compression_capacity(k.shape[0], max_k, 1, 32, 16)
    _, total2 = compression_capacity(k.shape[0], max_k, 1, 128, 64)
    hkv, d = k.shape[1:]
    cu1, cu2 = offsets
    if head_major:
        keys = torch.empty((hkv, total1 + total2, d), dtype=k.dtype, device=k.device)
        if n1:
            paired_compression_kernel[(triton.cdiv(n1, 4), hkv, 1)](
                k, None, None, cu_seqlens_k, cu1, cu2, HKV=hkv, D=d, BD=triton.next_power_of_2(d),
                WIDE_OFFSETS=max(k.numel(), keys.numel()) > 2**31 - 1,
                Keys=keys, HEAD_MAJOR=True, UNIFORM=True, SafeQ=safe_q, SafeK=safe_k,
                Valid=valid, TOTAL_K=k.shape[0], num_warps=4,
            )
        return keys, total2
    k1 = torch.empty((total1, hkv, d), dtype=k.dtype, device=k.device)
    k2 = torch.empty((total2, hkv, d), dtype=k.dtype, device=k.device)
    if n1:
        paired_compression_kernel[(triton.cdiv(n1, 4), hkv, 1)](
            k, k1, k2, cu_seqlens_k, cu1, cu2, HKV=hkv, D=d, BD=triton.next_power_of_2(d),
            WIDE_OFFSETS=max(k.numel(), k1.numel(), k2.numel()) > 2**31 - 1,
            UNIFORM=True, SafeQ=safe_q, SafeK=safe_k, Valid=valid, TOTAL_K=k.shape[0],
            num_warps=4,
        )
    return k1, cu1, k2, cu2
