# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Streaming rounded Stage1 scores directly into block pooling.

This preserves the original coarse normalization and fine dot tiling. A single
rounded score is carried across fine tiles; no complete token-score tensor is
written. The internal launcher is used only for its supported compression geometry.
"""

import threading

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from .forward import _query_grid
from .kernels import encode_cann_topk_kernel


def _stage1_pool_workspace(device, numel):
    # Ordinary operator-local tensor on the current stream. Passing it as a
    # kernel argument makes the Cube/Vector exchange buffer explicit instead
    # of relying on the MIX launcher's implicit workspace allocation.
    return torch.empty(numel, device=device, dtype=torch.float32)


@triton.jit
def _stage1_vector_dot(
    query, keys, pos, k_len, scale, block_q: tl.constexpr,
    block_g: tl.constexpr, group: tl.constexpr, d: tl.constexpr, block_n: tl.constexpr,
):
    # This path only repairs exceptional CANN scores. Keep both dot inputs
    # in one Vector program so it needs no implicit cross-core workspace.
    tl.static_assert(block_q == 1)
    slice_d: tl.constexpr = 4
    offset_d = tl.arange(0, slice_d)
    heads = tl.arange(0, block_g)
    result = tl.full((block_g, block_n), 0.0, tl.float32)
    for start_d in range(triton.cdiv(d, slice_d)):
        axis_d = start_d * slice_d + offset_d
        qv = tl.load(
            query + heads[:, None] * d + axis_d[None, :],
            (heads[:, None] < group) & (axis_d[None, :] < d),
            0.0,
        ).to(tl.float32)
        kv = tl.load(keys + axis_d[:, None], (axis_d[:, None] < d) & (pos[None, :] < k_len), 0.0)
        result += tl.sum(qv[:, :, None] * kv[None, :, :].to(tl.float32), axis=1)
    return tl.reshape(result * scale, (block_q, block_g, block_n))


@triton.jit
def stage1_pool_kernel(
    q_ptr,
    k1_ptr,
    k2_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k1_ptr,
    cu_k2_ptr,
    cu_k_ptr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    max_blocks,
    scale,
    k1_stride: tl.constexpr,
    k2_stride: tl.constexpr,
    causal: tl.constexpr,
    block_q: tl.constexpr,
    block_g: tl.constexpr,
    block_d: tl.constexpr,
    block_n: tl.constexpr,
    max_q: tl.constexpr,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    wide_offsets: tl.constexpr,
    fallback_flags=None,
    flag_count: tl.constexpr = 0,
):
    tl.static_assert(k1_stride == 16 and k2_stride == 64)
    tl.static_assert(block_n % 4 == 0)
    index_ty: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    vector_retry: tl.constexpr = fallback_flags is not None
    query_tiles = tl.cdiv(max_q, block_q)
    if fallback_flags is not None:
        lane = tl.arange(0, triton.next_power_of_2(flag_count))
        flags = tl.load(fallback_flags + lane, lane < flag_count, 0)
        query_tiles = tl.where(tl.max(flags, 0) != 0, query_tiles, 0)
    for virtual_query in tl.range(tl.program_id(0), query_tiles, tl.num_programs(0)):
        q_local_start = virtual_query * block_q
        hk, batch = tl.program_id(1), tl.program_id(2)
        q_start, q_end = tl.load(cu_q_ptr + batch), tl.load(cu_q_ptr + batch + 1)
        if q_start + q_local_start < q_end:
            k1_start, k1_end = tl.load(cu_k1_ptr + batch), tl.load(cu_k1_ptr + batch + 1)
            k2_start, k2_end = tl.load(cu_k2_ptr + batch), tl.load(cu_k2_ptr + batch + 1)
            k1_len, k2_len = k1_end - k1_start, k2_end - k2_start
            k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
            q_len = q_end - q_start
            q_local = q_local_start + tl.arange(0, block_q)
            q_index = (q_start + q_local).to(index_ty)
            q_mask = q_index < q_end
            offs_g, offs_d = tl.arange(0, block_g), tl.arange(0, block_d)
            q_base = q_ptr + q_index * hq * d + hk * group * d
            if vector_retry:
                query = q_ptr + (q_start + q_local_start).to(index_ty) * hq * d + hk * group * d
            else:
                q = tl.load(
                    q_base[:, None, None] + offs_g[None, :, None] * d + offs_d[None, None, :],
                    q_mask[:, None, None] & (offs_g[None, :, None] < group) & (offs_d[None, None, :] < d),
                    other=0.0,
                )
                q = tl.reshape(q, [block_q * block_g, block_d])
            m = tl.full((block_q, block_g), float("-inf"), tl.float32)
            l = tl.zeros((block_q, block_g), tl.float32)
            coarse_stride = tl.where(k1_len == k2_len, k1_stride, k2_stride)
            coarse_q_len = tl.maximum(0, q_len - coarse_stride + 1) // coarse_stride
            coarse_right = tl.maximum(0, (q_local + 1) // coarse_stride - 1 + k2_len - coarse_q_len)
            offs_n = tl.arange(0, block_n)
            q_block = (k_len - q_len + q_local) // 64
            pool_limit = max_blocks
            score_limit = max_blocks
            if causal:
                current = tl.max(tl.where(q_mask, q_block, -1), axis=0)
                pool_limit = tl.minimum(max_blocks, tl.maximum(current + 1, 0))
                score_limit = pool_limit
                if block_q == 1:
                    # The local suffix is forced to +inf. No later visible
                    # pool window can consume its scores, including the halo.
                    score_limit = tl.minimum(pool_limit, tl.maximum(current - local_blocks, 0))
                    score_limit = tl.where(score_limit <= init_blocks, 0, score_limit)
            score_tiles = tl.cdiv(score_limit, block_n // 4)

            coarse_limit = k2_len
            if causal:
                coarse_limit = tl.minimum(k2_len, tl.max(tl.where(q_mask, coarse_right, 0), axis=0))
            for start_n in tl.range(0, tl.where(score_tiles > 0, coarse_limit, 0), block_n):
                pos = start_n + offs_n
                keys = k2_ptr + (k2_start.to(index_ty) + pos[None, :]) * hkv * d + hk * d
                if vector_retry:
                    logits = _stage1_vector_dot(
                        query, keys, pos, k2_len, scale, block_q, block_g, group, d, block_n,
                    )
                else:
                    kval = tl.load(keys + offs_d[:, None], (offs_d[:, None] < d) & (pos[None, :] < k2_len), 0.0)
                    logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
                valid = q_mask[:, None] & (pos[None, :] < k2_len)
                if causal:
                    valid = valid & (pos[None, :] < coarse_right[:, None])
                logits = tl.where(valid[:, None, :] & (offs_g[None, :, None] < group), logits, float("-inf"))
                tile_m = tl.max(logits, axis=2)
                new_m = tl.maximum(m, tile_m)
                alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
                p = tl.where(
                    valid[:, None, :] & (offs_g[None, :, None] < group), tl.exp(logits - new_m[:, :, None]), 0.0
                )
                l = l * alpha + tl.sum(p, axis=2)
                m = new_m
            lse = m + tl.log(l)
            fine_q_len = tl.maximum(0, q_len - k1_stride + 1) // k1_stride
            fine_right = tl.maximum(0, (q_local + 1) // k1_stride - 1 + k1_len - fine_q_len)
            offs_b = tl.arange(0, block_n // 4)
            previous = tl.full((block_q, block_n // 4), float("-inf"), tl.float32)
            for tile in tl.range(0, score_tiles):
                start_n = tile * block_n
                pos = start_n + offs_n
                keys = k1_ptr + (k1_start.to(index_ty) + pos[None, :]) * hkv * d + hk * d
                if vector_retry:
                    logits = _stage1_vector_dot(
                        query, keys, pos, k1_len, scale, block_q, block_g, group, d, block_n,
                    )
                else:
                    kval = tl.load(keys + offs_d[:, None], (offs_d[:, None] < d) & (pos[None, :] < k1_len), 0.0)
                    logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
                valid = q_mask[:, None] & (pos[None, :] < k1_len)
                if causal:
                    valid = valid & (pos[None, :] < fine_right[:, None])
                allowed = valid[:, None, :] & (offs_g[None, :, None] < group) & (l[:, :, None] > 0.0)
                probabilities = tl.exp(logits - lse[:, :, None])
                # The reference discards nonfinite probabilities before GQA accumulation.
                probabilities = tl.where(allowed & (probabilities < float("inf")), probabilities, 0.0)
                # The original rounding boundary precedes every pooling comparison.
                score = tl.sum(probabilities, axis=1).to(q_ptr.dtype.element_ty).to(tl.float32)
                score = tl.where(pos[None, :] < k1_len, score, float("-inf"))
                # Use aligned 128-element reductions. The compact four-element
                # reduction faults in the installed Vector lowering.
                start = offs_b * 4
                in_window = (offs_n[None, :] >= start[:, None] - 1) & (offs_n[None, :] < start[:, None] + 4)
                pooled = tl.max(tl.where(in_window[None, :, :], score[:, None, :], float("-inf")), axis=2)
                pooled = tl.where(offs_b[None, :] == 0, tl.maximum(pooled, previous), pooled)
                last = tl.max(tl.where(offs_n[None, :] == block_n - 1, score, float("-inf")), axis=1)
                previous = tl.broadcast_to(last[:, None], [block_q, block_n // 4])
                block = tile * (block_n // 4) + offs_b
                forced = (block[None, :] < init_blocks) | (
                    (q_block[:, None] >= block[None, :]) & (q_block[:, None] <= block[None, :] + local_blocks)
                )
                pooled = tl.where(forced, float("inf"), pooled)
                pooled = tl.where(block[None, :] < tl.cdiv(k_len, 64), pooled, float("-inf"))
                offsets = hk.to(index_ty) * total_q * max_blocks + q_index[:, None] * max_blocks + block[None, :]
                tl.store(out_ptr + offsets, pooled, q_mask[:, None] & (block[None, :] < max_blocks))

            # The last computed tile may already cover some of the suffix.
            for tile in tl.range(score_tiles, tl.cdiv(pool_limit, block_n // 4)):
                block = tile * (block_n // 4) + offs_b
                offsets = hk.to(index_ty) * total_q * max_blocks + q_index[:, None] * max_blocks + block[None, :]
                tl.store(out_ptr + offsets, float("inf"), q_mask[:, None] & (block[None, :] < pool_limit))


@triton.jit
def _stage1_pool_explicit_kernel(
    q_ptr,
    k1_ptr,
    k2_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k1_ptr,
    cu_k2_ptr,
    cu_k_ptr,
    Work,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    max_blocks,
    scale,
    k1_stride: tl.constexpr,
    k2_stride: tl.constexpr,
    causal: tl.constexpr,
    block_q: tl.constexpr,
    block_g: tl.constexpr,
    block_d: tl.constexpr,
    block_n: tl.constexpr,
    max_q: tl.constexpr,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    wide_offsets: tl.constexpr,
    RING: tl.constexpr,
):
    """Explicit Cube/Vector Stage1 pooling with an owned exchange buffer.

    Cube writes unscaled FP32 dot tile pairs into the owned workspace; both
    Vector subcores consume them in the original left-to-right tile order.
    The two subcores split the fine key columns in half and carry the pooling
    halo in registers, so no implicit cross-core workspace is emitted.
    """
    tl.static_assert(k1_stride == 16 and k2_stride == 64)
    tl.static_assert(block_n % 4 == 0)
    tl.static_assert((block_n // 2) % 4 == 0)
    tl.static_assert(block_q == 1)
    half_n: tl.constexpr = block_n // 2
    half_b: tl.constexpr = half_n // 4
    pair_n: tl.constexpr = 2 * block_n
    tile_elems: tl.constexpr = block_g * block_n
    slot_elems: tl.constexpr = 2 * tile_elems
    index_ty: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    pid0, hk, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    programs = tl.num_programs(0)
    worker = (batch * hkv + hk) * programs + pid0
    work_base = Work + worker * (RING * slot_elems)
    query_tiles = tl.cdiv(max_q, block_q)
    offs_g = tl.arange(0, block_g)
    offs_n = tl.arange(0, block_n)
    offs_d = tl.arange(0, block_d)

    with al.scope(core_mode="cube"):
        for virtual_query in tl.range(pid0, query_tiles, programs):
            q_local_start = virtual_query * block_q
            q_start, q_end = tl.load(cu_q_ptr + batch), tl.load(cu_q_ptr + batch + 1)
            if q_start + q_local_start < q_end:
                k1_start, k1_end = tl.load(cu_k1_ptr + batch), tl.load(cu_k1_ptr + batch + 1)
                k2_start, k2_end = tl.load(cu_k2_ptr + batch), tl.load(cu_k2_ptr + batch + 1)
                k1_len, k2_len = k1_end - k1_start, k2_end - k2_start
                k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
                q_len = q_end - q_start
                q_local = q_local_start + tl.arange(0, block_q)
                q_index = (q_start + q_local).to(index_ty)
                q_base = q_ptr + q_index * hq * d + hk * group * d
                q = tl.load(
                    q_base[:, None, None] + offs_g[None, :, None] * d + offs_d[None, None, :],
                    (offs_g[None, :, None] < group) & (offs_d[None, None, :] < d),
                    other=0.0,
                )
                q = tl.reshape(q, [block_q * block_g, block_d])
                coarse_stride = tl.where(k1_len == k2_len, k1_stride, k2_stride)
                coarse_q_len = tl.maximum(0, q_len - coarse_stride + 1) // coarse_stride
                coarse_right = tl.maximum(0, (q_local + 1) // coarse_stride - 1 + k2_len - coarse_q_len)
                q_block = (k_len - q_len + q_local) // 64
                q_block_scalar = (k_len - q_len + q_local_start) // 64
                coarse_right_scalar = tl.maximum(
                    0, (q_local_start + 1) // coarse_stride - 1 + k2_len - coarse_q_len
                )
                pool_limit = max_blocks
                score_limit = max_blocks
                if causal:
                    current = q_block_scalar
                    pool_limit = tl.minimum(max_blocks, tl.maximum(current + 1, 0))
                    score_limit = pool_limit
                    if block_q == 1:
                        score_limit = tl.minimum(pool_limit, tl.maximum(current - local_blocks, 0))
                        score_limit = tl.where(score_limit <= init_blocks, 0, score_limit)
                score_tiles = tl.cdiv(score_limit, block_n // 4)
                coarse_limit = k2_len
                if causal:
                    coarse_limit = tl.minimum(k2_len, coarse_right_scalar)
                coarse_end = tl.where(score_tiles > 0, coarse_limit, 0)
                coarse_pairs = tl.cdiv(coarse_end, pair_n)
                for start_n in tl.range(0, coarse_end, pair_n):
                    pos0 = start_n + offs_n
                    keys0 = k2_ptr + (k2_start.to(index_ty) + pos0[None, :]) * hkv * d + hk * d
                    kval0 = tl.load(keys0 + offs_d[:, None], (offs_d[:, None] < d) & (pos0[None, :] < k2_len), 0.0)
                    logits0 = tl.dot(q, kval0, out_dtype=tl.float32)
                    pos1 = start_n + block_n + offs_n
                    keys1 = k2_ptr + (k2_start.to(index_ty) + pos1[None, :]) * hkv * d + hk * d
                    kval1 = tl.load(keys1 + offs_d[:, None], (offs_d[:, None] < d) & (pos1[None, :] < k2_len), 0.0)
                    logits1 = tl.dot(q, kval1, out_dtype=tl.float32)
                    slot = (start_n // pair_n) % RING
                    al.sync_block_wait("vector", "cube", slot, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
                    buf = work_base + slot * slot_elems
                    tl.store(
                        buf + offs_g[:, None] * block_n + offs_n[None, :],
                        tl.reshape(logits0, [block_g, block_n]),
                    )
                    tl.store(
                        buf + tile_elems + offs_g[:, None] * block_n + offs_n[None, :],
                        tl.reshape(logits1, [block_g, block_n]),
                    )
                    al.sync_block_set("cube", "vector", slot, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
                for tile_pair in tl.range(0, score_tiles, 2):
                    start_n = tile_pair * block_n
                    pos0 = start_n + offs_n
                    keys0 = k1_ptr + (k1_start.to(index_ty) + pos0[None, :]) * hkv * d + hk * d
                    kval0 = tl.load(keys0 + offs_d[:, None], (offs_d[:, None] < d) & (pos0[None, :] < k1_len), 0.0)
                    logits0 = tl.dot(q, kval0, out_dtype=tl.float32)
                    pos1 = start_n + block_n + offs_n
                    keys1 = k1_ptr + (k1_start.to(index_ty) + pos1[None, :]) * hkv * d + hk * d
                    kval1 = tl.load(keys1 + offs_d[:, None], (offs_d[:, None] < d) & (pos1[None, :] < k1_len), 0.0)
                    logits1 = tl.dot(q, kval1, out_dtype=tl.float32)
                    slot = (coarse_pairs + tile_pair // 2) % RING
                    al.sync_block_wait("vector", "cube", slot, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
                    buf = work_base + slot * slot_elems
                    tl.store(
                        buf + offs_g[:, None] * block_n + offs_n[None, :],
                        tl.reshape(logits0, [block_g, block_n]),
                    )
                    tl.store(
                        buf + tile_elems + offs_g[:, None] * block_n + offs_n[None, :],
                        tl.reshape(logits1, [block_g, block_n]),
                    )
                    al.sync_block_set("cube", "vector", slot, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
        for i in tl.static_range(0, RING):
            al.sync_block_wait("vector", "cube", i, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)

    with al.scope(core_mode="vector"):
        sid = al.sub_vec_id().to(tl.int32)
        col_off = sid * half_n
        extra_col = tl.where(sid == 0, block_n - 1, half_n - 1)
        offs_q = tl.arange(0, block_q)
        offs_half = tl.arange(0, half_n)
        offs_hb = tl.arange(0, half_b)
        start_local = offs_hb * 4
        in_window = (offs_half[None, :] >= start_local[:, None] - 1) & (
            offs_half[None, :] < start_local[:, None] + 4
        )
        for j in tl.static_range(0, RING):
            al.sync_block_set("vector", "cube", j, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
        for virtual_query in tl.range(pid0, query_tiles, programs):
            q_local_start = virtual_query * block_q
            q_start, q_end = tl.load(cu_q_ptr + batch), tl.load(cu_q_ptr + batch + 1)
            if q_start + q_local_start < q_end:
                k1_start, k1_end = tl.load(cu_k1_ptr + batch), tl.load(cu_k1_ptr + batch + 1)
                k2_start, k2_end = tl.load(cu_k2_ptr + batch), tl.load(cu_k2_ptr + batch + 1)
                k1_len, k2_len = k1_end - k1_start, k2_end - k2_start
                k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
                q_len = q_end - q_start
                q_local = q_local_start + tl.arange(0, block_q)
                q_index = (q_start + q_local).to(index_ty)
                coarse_stride = tl.where(k1_len == k2_len, k1_stride, k2_stride)
                coarse_q_len = tl.maximum(0, q_len - coarse_stride + 1) // coarse_stride
                coarse_right = tl.maximum(0, (q_local + 1) // coarse_stride - 1 + k2_len - coarse_q_len)
                q_block = (k_len - q_len + q_local) // 64
                q_block_scalar = (k_len - q_len + q_local_start) // 64
                coarse_right_scalar = tl.maximum(
                    0, (q_local_start + 1) // coarse_stride - 1 + k2_len - coarse_q_len
                )
                pool_limit = max_blocks
                score_limit = max_blocks
                if causal:
                    current = q_block_scalar
                    pool_limit = tl.minimum(max_blocks, tl.maximum(current + 1, 0))
                    score_limit = pool_limit
                    if block_q == 1:
                        score_limit = tl.minimum(pool_limit, tl.maximum(current - local_blocks, 0))
                        score_limit = tl.where(score_limit <= init_blocks, 0, score_limit)
                score_tiles = tl.cdiv(score_limit, block_n // 4)
                coarse_limit = k2_len
                if causal:
                    coarse_limit = tl.minimum(k2_len, coarse_right_scalar)
                coarse_end = tl.where(score_tiles > 0, coarse_limit, 0)
                coarse_pairs = tl.cdiv(coarse_end, pair_n)
                m = tl.full((block_q, block_g), float("-inf"), tl.float32)
                l = tl.zeros((block_q, block_g), tl.float32)
                for start_n in tl.range(0, coarse_end, pair_n):
                    slot = (start_n // pair_n) % RING
                    buf = work_base + slot * slot_elems
                    al.sync_block_wait("cube", "vector", slot, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
                    l0 = tl.load(buf + offs_g[:, None] * block_n + offs_n[None, :])
                    l1 = tl.load(buf + tile_elems + offs_g[:, None] * block_n + offs_n[None, :])
                    al.sync_block_set("vector", "cube", slot, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
                    logits = tl.reshape(l0, [block_q, block_g, block_n]) * scale
                    pos = start_n + offs_n
                    valid = pos[None, :] < k2_len
                    if causal:
                        valid = valid & (pos[None, :] < coarse_right[:, None])
                    logits = tl.where(valid[:, None, :] & (offs_g[None, :, None] < group), logits, float("-inf"))
                    tile_m = tl.max(logits, axis=2)
                    new_m = tl.maximum(m, tile_m)
                    alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
                    p = tl.where(
                        valid[:, None, :] & (offs_g[None, :, None] < group),
                        tl.exp(logits - new_m[:, :, None]),
                        0.0,
                    )
                    l = l * alpha + tl.sum(p, axis=2)
                    m = new_m
                    if start_n + block_n < coarse_end:
                        logits1 = tl.reshape(l1, [block_q, block_g, block_n]) * scale
                        pos1 = start_n + block_n + offs_n
                        valid1 = pos1[None, :] < k2_len
                        if causal:
                            valid1 = valid1 & (pos1[None, :] < coarse_right[:, None])
                        logits1 = tl.where(
                            valid1[:, None, :] & (offs_g[None, :, None] < group), logits1, float("-inf")
                        )
                        tile_m1 = tl.max(logits1, axis=2)
                        new_m1 = tl.maximum(m, tile_m1)
                        alpha1 = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m1))
                        p1 = tl.where(
                            valid1[:, None, :] & (offs_g[None, :, None] < group),
                            tl.exp(logits1 - new_m1[:, :, None]),
                            0.0,
                        )
                        l = l * alpha1 + tl.sum(p1, axis=2)
                        m = new_m1
                lse = m + tl.log(l)
                fine_q_len = tl.maximum(0, q_len - k1_stride + 1) // k1_stride
                fine_right = tl.maximum(0, (q_local + 1) // k1_stride - 1 + k1_len - fine_q_len)
                prev_tile = tl.full((block_q,), float("-inf"), tl.float32)
                for tile_pair in tl.range(0, score_tiles, 2):
                    start_n = tile_pair * block_n
                    slot = (coarse_pairs + tile_pair // 2) % RING
                    buf = work_base + slot * slot_elems
                    al.sync_block_wait("cube", "vector", slot, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
                    x = tl.load(buf + offs_g[:, None] * block_n + col_off + offs_half[None, :])
                    xe = tl.load(buf + offs_g * block_n + extra_col)
                    x1 = tl.load(buf + tile_elems + offs_g[:, None] * block_n + col_off + offs_half[None, :])
                    xe1 = tl.load(buf + tile_elems + offs_g * block_n + extra_col)
                    al.sync_block_set("vector", "cube", slot, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
                    logits = tl.reshape(x, [block_q, block_g, half_n]) * scale
                    pos = start_n + col_off + offs_half
                    valid = pos[None, :] < k1_len
                    if causal:
                        valid = valid & (pos[None, :] < fine_right[:, None])
                    allowed = valid[:, None, :] & (offs_g[None, :, None] < group) & (l[:, :, None] > 0.0)
                    probabilities = tl.exp(logits - lse[:, :, None])
                    probabilities = tl.where(allowed & (probabilities < float("inf")), probabilities, 0.0)
                    score = tl.sum(probabilities, axis=1).to(q_ptr.dtype.element_ty).to(tl.float32)
                    score = tl.where(pos[None, :] < k1_len, score, float("-inf"))
                    extra_pos = start_n + extra_col
                    extra_pos_t = offs_q * 0 + extra_pos
                    extra_logit = tl.reshape(xe, [block_q, block_g]) * scale
                    extra_valid = extra_pos_t[:, None] < k1_len
                    if causal:
                        extra_valid = extra_valid & (extra_pos_t[:, None] < fine_right[:, None])
                    extra_allowed = extra_valid & (offs_g[None, :] < group) & (l > 0.0)
                    extra_prob = tl.exp(extra_logit - lse)
                    extra_prob = tl.where(extra_allowed & (extra_prob < float("inf")), extra_prob, 0.0)
                    extra_score = tl.sum(extra_prob, axis=1).to(q_ptr.dtype.element_ty).to(tl.float32)
                    if extra_pos >= k1_len:
                        extra_score = tl.full((block_q,), float("-inf"), tl.float32)
                    pooled = tl.max(
                        tl.where(in_window[None, :, :], score[:, None, :], float("-inf")), axis=2
                    )
                    if sid == 0:
                        prev = prev_tile
                        next_prev = extra_score
                    else:
                        prev = extra_score
                        next_prev = prev_tile
                    pooled = tl.where(offs_hb[None, :] == 0, tl.maximum(pooled, prev[:, None]), pooled)
                    prev_tile = next_prev
                    block = tile_pair * (block_n // 4) + sid * half_b + offs_hb
                    forced = (block[None, :] < init_blocks) | (
                        (q_block[:, None] >= block[None, :])
                        & (q_block[:, None] <= block[None, :] + local_blocks)
                    )
                    pooled = tl.where(forced, float("inf"), pooled)
                    pooled = tl.where(block[None, :] < tl.cdiv(k_len, 64), pooled, float("-inf"))
                    offsets = (
                        hk.to(index_ty) * total_q * max_blocks
                        + q_index[:, None] * max_blocks
                        + block[None, :]
                    )
                    tl.store(out_ptr + offsets, pooled, block[None, :] < max_blocks)
                    if tile_pair + 1 < score_tiles:
                        start1 = start_n + block_n
                        logits1 = tl.reshape(x1, [block_q, block_g, half_n]) * scale
                        pos1 = start1 + col_off + offs_half
                        valid1 = pos1[None, :] < k1_len
                        if causal:
                            valid1 = valid1 & (pos1[None, :] < fine_right[:, None])
                        allowed1 = valid1[:, None, :] & (offs_g[None, :, None] < group) & (l[:, :, None] > 0.0)
                        probabilities1 = tl.exp(logits1 - lse[:, :, None])
                        probabilities1 = tl.where(allowed1 & (probabilities1 < float("inf")), probabilities1, 0.0)
                        score1 = tl.sum(probabilities1, axis=1).to(q_ptr.dtype.element_ty).to(tl.float32)
                        score1 = tl.where(pos1[None, :] < k1_len, score1, float("-inf"))
                        extra_pos1 = start1 + extra_col
                        extra_pos1_t = offs_q * 0 + extra_pos1
                        extra_logit1 = tl.reshape(xe1, [block_q, block_g]) * scale
                        extra_valid1 = extra_pos1_t[:, None] < k1_len
                        if causal:
                            extra_valid1 = extra_valid1 & (extra_pos1_t[:, None] < fine_right[:, None])
                        extra_allowed1 = extra_valid1 & (offs_g[None, :] < group) & (l > 0.0)
                        extra_prob1 = tl.exp(extra_logit1 - lse)
                        extra_prob1 = tl.where(
                            extra_allowed1 & (extra_prob1 < float("inf")), extra_prob1, 0.0
                        )
                        extra_score1 = tl.sum(extra_prob1, axis=1).to(q_ptr.dtype.element_ty).to(tl.float32)
                        if extra_pos1 >= k1_len:
                            extra_score1 = tl.full((block_q,), float("-inf"), tl.float32)
                        pooled1 = tl.max(
                            tl.where(in_window[None, :, :], score1[:, None, :], float("-inf")), axis=2
                        )
                        if sid == 0:
                            prev1 = prev_tile
                            next_prev1 = extra_score1
                        else:
                            prev1 = extra_score1
                            next_prev1 = prev_tile
                        pooled1 = tl.where(offs_hb[None, :] == 0, tl.maximum(pooled1, prev1[:, None]), pooled1)
                        prev_tile = next_prev1
                        block1 = (tile_pair + 1) * (block_n // 4) + sid * half_b + offs_hb
                        forced1 = (block1[None, :] < init_blocks) | (
                            (q_block[:, None] >= block1[None, :])
                            & (q_block[:, None] <= block1[None, :] + local_blocks)
                        )
                        pooled1 = tl.where(forced1, float("inf"), pooled1)
                        pooled1 = tl.where(block1[None, :] < tl.cdiv(k_len, 64), pooled1, float("-inf"))
                        offsets1 = (
                            hk.to(index_ty) * total_q * max_blocks
                            + q_index[:, None] * max_blocks
                            + block1[None, :]
                        )
                        tl.store(out_ptr + offsets1, pooled1, block1[None, :] < max_blocks)
                for tile in tl.range(score_tiles, tl.cdiv(pool_limit, block_n // 4)):
                    block = tile * (block_n // 4) + sid * half_b + offs_hb
                    offsets = (
                        hk.to(index_ty) * total_q * max_blocks
                        + q_index[:, None] * max_blocks
                        + block[None, :]
                    )
                    tl.store(out_ptr + offsets, float("inf"), block[None, :] < pool_limit)

@triton.jit
def stage1_decode_select_kernel(
    Products,
    sel_ptr,
    cu_q_ptr,
    cu_k_ptr,
    total_q,
    max_blocks,
    scale,
    group: tl.constexpr,
    block_q: tl.constexpr,
    block_g: tl.constexpr,
    coarse_extent: tl.constexpr,
    key_extent: tl.constexpr,
    block_n: tl.constexpr,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    max_blocks_pow: tl.constexpr,
    wide_offsets: tl.constexpr,
):
    """Vector-only decode Stage1 pooling and exact top-k block selection.

    Products holds the operator-owned FP32 dot results [hkv, group, key_extent]
    with coarse compressed keys first, followed by the fine keys. The fused
    decode path is single-sequence, so both compressed extents are constexpr.
    """
    tl.static_assert(block_n % 4 == 0 and max_blocks_pow % (block_n // 4) == 0)
    index_ty: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    max_tiles: tl.constexpr = max_blocks_pow // (block_n // 4)
    hk, batch = tl.program_id(0), tl.program_id(1)
    q_start, q_end = tl.load(cu_q_ptr + batch), tl.load(cu_q_ptr + batch + 1)
    k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
    q_block = (k_len - (q_end - q_start)) // 64
    pool_limit = tl.minimum(max_blocks, tl.maximum(q_block + 1, 0))
    base = (hk.to(index_ty) * total_q + q_start.to(index_ty)) * 64
    if q_start < q_end and pool_limit > 64:
        k1_len: tl.constexpr = key_extent - coarse_extent
        k2_len: tl.constexpr = coarse_extent
        q_local = tl.arange(0, block_q)
        q_index = (q_start + q_local).to(index_ty)
        q_mask = q_index < q_end
        offs_g = tl.arange(0, block_g)
        product_row = (hk * group + offs_g) * key_extent
        m = tl.full((block_q, block_g), float("-inf"), tl.float32)
        l = tl.zeros((block_q, block_g), tl.float32)
        offs_n = tl.arange(0, block_n)
        # For q_len == 1 both causal bounds in stage1_pool_kernel
        # reduce to compressed_length - 1 (both strides exceed one).
        for start_n in tl.range(0, k2_len - 1, block_n):
            pos = start_n + offs_n
            products = tl.load(
                Products + product_row[:, None] + pos[None, :],
                (offs_g[:, None] < group) & (pos[None, :] < k2_len),
                other=0.0,
            )
            logits = tl.reshape(products * scale, [block_q, block_g, block_n])
            valid = q_mask[:, None] & (pos[None, :] < k2_len - 1)
            logits = tl.where(valid[:, None, :] & (offs_g[None, :, None] < group), logits, float("-inf"))
            tile_m = tl.max(logits, axis=2)
            new_m = tl.maximum(m, tile_m)
            alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
            p = tl.where(
                valid[:, None, :] & (offs_g[None, :, None] < group), tl.exp(logits - new_m[:, :, None]), 0.0
            )
            l = l * alpha + tl.sum(p, axis=2)
            m = new_m
        lse = m + tl.log(l)
        score_limit = tl.minimum(pool_limit, tl.maximum(q_block - local_blocks, 0))
        score_limit = tl.where(score_limit <= init_blocks, 0, score_limit)
        score_tiles = tl.cdiv(score_limit, block_n // 4)
        offs_b = tl.arange(0, block_n // 4)
        previous = tl.full((block_q, block_n // 4), float("-inf"), tl.float32)
        tile_ids = tl.arange(0, max_tiles)
        all_pool = tl.full((max_tiles, block_n // 4), float("-inf"), tl.float32)
        for tile in tl.range(0, score_tiles):
            start_n = tile * block_n
            pos = start_n + offs_n
            products = tl.load(
                Products + product_row[:, None] + coarse_extent + pos[None, :],
                (offs_g[:, None] < group) & (pos[None, :] < k1_len),
                other=0.0,
            )
            logits = tl.reshape(products * scale, [block_q, block_g, block_n])
            valid = q_mask[:, None] & (pos[None, :] < k1_len - 1)
            allowed = valid[:, None, :] & (offs_g[None, :, None] < group) & (l[:, :, None] > 0.0)
            probabilities = tl.exp(logits - lse[:, :, None])
            probabilities = tl.where(allowed & (probabilities < float("inf")), probabilities, 0.0)
            score = tl.sum(probabilities, axis=1).to(tl.bfloat16).to(tl.float32)
            score = tl.where(pos[None, :] < k1_len, score, float("-inf"))
            start = offs_b * 4
            in_window = (offs_n[None, :] >= start[:, None] - 1) & (offs_n[None, :] < start[:, None] + 4)
            pooled = tl.max(tl.where(in_window[None, :, :], score[:, None, :], float("-inf")), axis=2)
            pooled = tl.where(offs_b[None, :] == 0, tl.maximum(pooled, previous), pooled)
            last = tl.max(tl.where(offs_n[None, :] == block_n - 1, score, float("-inf")), axis=1)
            previous = tl.broadcast_to(last[:, None], [block_q, block_n // 4])
            block = tile * (block_n // 4) + offs_b
            forced = (block[None, :] < init_blocks) | (
                (q_block >= block[None, :]) & (q_block <= block[None, :] + local_blocks)
            )
            pooled = tl.where(forced, float("inf"), pooled)
            pooled = tl.where(block[None, :] < tl.cdiv(k_len, 64), pooled, float("-inf"))
            tile_mask = (tile_ids[:, None] == tile) & (offs_b[None, :] < block_n // 4)
            all_pool = tl.where(tile_mask, pooled, all_pool)
        block_lane = tl.arange(0, max_blocks_pow)
        flat = tl.reshape(all_pool, [max_blocks_pow])
        forced_full = (block_lane < init_blocks) | (
            (q_block >= block_lane) & (q_block <= block_lane + local_blocks)
        )
        flat = tl.where(block_lane < pool_limit, tl.where(forced_full, float("inf"), flat), float("-inf"))
        raw = flat.to(tl.bfloat16)
        bits = raw.to(tl.int16, bitcast=True).to(tl.int32)
        magnitude = bits & 32767
        order = tl.where(bits < 0, 32767 - magnitude, 32768 + magnitude)
        order = tl.where(magnitude == 0, 32768, order)
        order = tl.where(magnitude > 32640, 65535, order)
        order = tl.where(block_lane < pool_limit, order, -1)
        threshold = 0
        for bit in tl.static_range(0, 16):
            probe = threshold | (1 << (15 - bit))
            count = tl.sum((order >= probe).to(tl.int32), axis=0)
            threshold = tl.where(count >= 64, probe, threshold)
        above = order > threshold
        tied = order == threshold
        n_above = tl.sum(above.to(tl.int32), axis=0)
        take = above | (tied & (tl.cumsum(tied.to(tl.int32), axis=0) <= 64 - n_above))
        position = tl.cumsum(take.to(tl.int32), axis=0) - 1
        tl.store(sel_ptr + base + position, block_lane, mask=take)
    elif q_start < q_end:
        rank = tl.arange(0, 64)
        tl.store(sel_ptr + base + rank, tl.where(rank < pool_limit, rank, -1))

def stage1_pool(
    q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, max_q, max_k, scale, causal, init_blocks, local_blocks,
    *, out=None, fallback_flags=None,
):
    """Internal valid-block scores for the 32/16,128/64 compression geometry."""
    hq, d = q.shape[1:]
    hkv = k1.shape[1]
    # Align each private score row to a complete Vector store tile.
    # Selection still clips to each sequence's real KV block count.
    max_blocks = triton.cdiv(triton.cdiv(max_k, 64), 32) * 32
    if out is None:
        out = torch.empty((hkv, q.shape[0], max_blocks), device=q.device, dtype=q.dtype)
    batch = cu_q.numel() - 1
    block_g = max(16, triton.next_power_of_2(hq // hkv))
    block_d = triton.next_power_of_2(d)
    block_n = 128
    wide_offsets = max(q.numel(), k1.numel(), k2.numel(), out.numel()) > 2**31 - 1
    scale_val = d**-0.5 if scale is None else scale
    if fallback_flags is None:
        grid = _query_grid(max_q, hkv, batch)
        ring = 2
        workspace = _stage1_pool_workspace(
            q.device, grid[0] * hkv * batch * ring * 2 * block_g * block_n
        )
        _stage1_pool_explicit_kernel[grid](
            q,
            k1,
            k2,
            out,
            cu_q,
            cu_k1,
            cu_k2,
            cu_k,
            workspace,
            hq=hq,
            hkv=hkv,
            group=hq // hkv,
            d=d,
            total_q=q.shape[0],
            max_blocks=max_blocks,
            scale=scale_val,
            k1_stride=16,
            k2_stride=64,
            causal=causal,
            block_q=1,
            block_g=block_g,
            block_d=block_d,
            block_n=block_n,
            max_q=max_q,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            wide_offsets=wide_offsets,
            RING=ring,
            num_warps=4,
            num_stages=1,
            disable_auto_inject_block_sync=True,
            disable_auto_cv_work_space_manage=True,
        )
    else:
        grid = _query_grid(max_q, hkv, batch, vector=True)
        stage1_pool_kernel[grid](
            q,
            k1,
            k2,
            out,
            cu_q,
            cu_k1,
            cu_k2,
            cu_k,
            hq=hq,
            hkv=hkv,
            group=hq // hkv,
            d=d,
            total_q=q.shape[0],
            max_blocks=max_blocks,
            scale=scale_val,
            k1_stride=16,
            k2_stride=64,
            causal=causal,
            block_q=1,
            block_g=block_g,
            block_d=block_d,
            block_n=block_n,
            max_q=max_q,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            wide_offsets=wide_offsets,
            fallback_flags=fallback_flags,
            flag_count=fallback_flags.numel(),
            num_warps=4,
            num_stages=2,
        )
    return out


@triton.jit
def bmm_stage1_pool_select_kernel(
    Logits,
    Sel,
    TOTAL_Q,
    MAX_K,
    K1_LEN,
    K2_LEN,
    FINE_WIDTH,
    STRIDE,
    MAX_BLOCKS,
    CW,
    scale,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    MAX_BLOCKS_POW: tl.constexpr,
):
    """D128 short chunk Stage1 pooling and exact selection over BMM logits."""
    qi = tl.program_id(0)
    hk = tl.program_id(1)
    q_len = TOTAL_Q
    k_len = MAX_K
    q_block = (k_len - q_len + qi) // 64
    q_local = qi
    offs_n = tl.arange(0, BLOCK_N)
    offs_g = tl.arange(0, GROUP)
    base = (hk * TOTAL_Q + qi) * GROUP * STRIDE
    m = tl.full((1, GROUP), float("-inf"), tl.float32)
    l = tl.zeros((1, GROUP), tl.float32)
    coarse_q_len = tl.maximum(0, q_len - 64 + 1) // 64
    coarse_right = tl.maximum(0, (q_local + 1) // 64 - 1 + K2_LEN - coarse_q_len)
    coarse_limit = tl.minimum(K2_LEN, coarse_right)
    for start_n in tl.range(0, coarse_limit, BLOCK_N):
        pos = start_n + offs_n
        logits = tl.load(
            Logits + base + offs_g[None, :, None] * STRIDE + pos[None, None, :],
            (offs_g[None, :, None] < GROUP) & (pos[None, None, :] < K2_LEN),
            0.0,
        ).to(tl.float32) * scale
        valid = pos < coarse_right
        logits = tl.where(valid[None, None, :] & (offs_g[None, :, None] < GROUP), logits, float("-inf"))
        tile_m = tl.max(logits, axis=2)
        new_m = tl.maximum(m, tile_m)
        alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
        p = tl.where(
            valid[None, None, :] & (offs_g[None, :, None] < GROUP),
            tl.exp(logits - new_m[:, :, None]),
            0.0,
        )
        l = l * alpha + tl.sum(p, axis=2)
        m = new_m
    lse = m + tl.log(l)
    fine_q_len = tl.maximum(0, q_len - 16 + 1) // 16
    fine_right = tl.maximum(0, (q_local + 1) // 16 - 1 + K1_LEN - fine_q_len)
    pool_limit = tl.minimum(MAX_BLOCKS, tl.maximum(q_block + 1, 0))
    score_limit = tl.minimum(pool_limit, tl.maximum(q_block - LOCAL, 0))
    score_limit = tl.where(score_limit <= INIT, 0, score_limit)
    blocks_per_tile: tl.constexpr = BLOCK_N // 4
    score_tiles = tl.cdiv(score_limit, blocks_per_tile)
    offs_b = tl.arange(0, blocks_per_tile)
    previous = tl.full((1, blocks_per_tile), float("-inf"), tl.float32)
    max_tiles: tl.constexpr = MAX_BLOCKS_POW // blocks_per_tile
    tile_ids = tl.arange(0, max_tiles)
    all_pool = tl.full((max_tiles, blocks_per_tile), float("-inf"), tl.float32)
    for tile in tl.range(0, score_tiles):
        start_n = tile * BLOCK_N
        pos = start_n + offs_n
        logits = tl.load(
            Logits + base + offs_g[None, :, None] * STRIDE + CW + pos[None, None, :],
            (offs_g[None, :, None] < GROUP) & (pos[None, None, :] < FINE_WIDTH),
            0.0,
        ).to(tl.float32) * scale
        valid = (pos < K1_LEN) & (pos < fine_right)
        allowed = valid[None, None, :] & (offs_g[None, :, None] < GROUP) & (l[:, :, None] > 0.0)
        probabilities = tl.exp(logits - lse[:, :, None])
        probabilities = tl.where(allowed & (probabilities < float("inf")), probabilities, 0.0)
        score = tl.sum(probabilities, axis=1).to(tl.bfloat16).to(tl.float32)
        score = tl.where(pos[None, :] < K1_LEN, score, float("-inf"))
        start = offs_b * 4
        in_window = (offs_n[None, :] >= start[:, None] - 1) & (offs_n[None, :] < start[:, None] + 4)
        pooled = tl.max(tl.where(in_window[None, :, :], score[:, None, :], float("-inf")), axis=2)
        pooled = tl.where(offs_b[None, :] == 0, tl.maximum(pooled, previous), pooled)
        last = tl.max(tl.where(offs_n[None, :] == BLOCK_N - 1, score, float("-inf")), axis=1)
        previous = tl.broadcast_to(last[:, None], [1, blocks_per_tile])
        block = tile * blocks_per_tile + offs_b
        forced = (block[None, :] < INIT) | (
            (q_block >= block[None, :]) & (q_block <= block[None, :] + LOCAL)
        )
        pooled = tl.where(forced, float("inf"), pooled)
        pooled = tl.where(block[None, :] < tl.cdiv(k_len, 64), pooled, float("-inf"))
        tile_mask = (tile_ids[:, None] == tile) & (offs_b[None, :] < blocks_per_tile)
        all_pool = tl.where(tile_mask, pooled, all_pool)
    lane = tl.arange(0, MAX_BLOCKS_POW)
    flat = tl.reshape(all_pool, [MAX_BLOCKS_POW])
    computed_limit = score_tiles * blocks_per_tile
    flat = tl.where(
        lane < computed_limit,
        flat,
        tl.where(lane < pool_limit, float("inf"), float("-inf")),
    )
    raw = flat.to(tl.bfloat16)
    base_sel = Sel + (hk.to(tl.int64) * TOTAL_Q + qi) * 64
    rank = tl.arange(0, 64)
    if pool_limit <= 64:
        tl.store(base_sel + rank, tl.where(rank < pool_limit, rank, -1))
    else:
        score = raw.to(tl.float32)
        is_nan = score != score  # noqa: PLR0124 - Triton NaN classification
        score = tl.where(is_nan | (score == 0.0), 0.0, score)
        bits16 = score.to(tl.int32, bitcast=True)
        magnitude = (bits16 & 2147483647) >> 16
        ordered = tl.where(bits16 < 0, 32767 - magnitude, 32768 + magnitude).to(tl.uint32)
        key = ((ordered << 12) | (4095 - lane).to(tl.uint32)).to(tl.int32)
        nan_key = ((65535 << 12) | (4095 - lane).to(tl.uint32)).to(tl.int32)
        key = tl.where(is_nan, nan_key, key)
        key = tl.where(lane < pool_limit, key, -1)
        selected = tl.full((64,), 2147483647, tl.int32)
        forced = (lane == 0) | ((lane >= pool_limit - 33) & (lane < pool_limit))
        high = key >= (65408 << 12)
        regular = tl.max(((forced != high) | is_nan).to(tl.int32), axis=0) == 0
        first_rank = tl.where(regular, 34, 0)
        forced_id = tl.where(rank == 0, 0, pool_limit - 34 + rank)
        selected = tl.where(regular & (rank < 34), forced_id, selected)
        key = tl.where(regular & forced, -1, key)
        fkey = (key + 0x3F800000).to(tl.float32, bitcast=True)
        fkey = tl.where(key >= 0, fkey, float("-inf"))
        for r in tl.range(first_rank, 64):
            largest_f = tl.max(fkey, axis=0)
            largest = largest_f.to(tl.int32, bitcast=True) - 0x3F800000
            chosen = 4095 - (largest & 4095)
            selected = tl.where(rank == r, chosen, selected)
            fkey = tl.where(lane == chosen, float("-inf"), fkey)
        position = tl.sum((selected[:, None] > selected[None, :]).to(tl.int32), axis=1)
        tl.store(base_sel + position, selected)


def stage1_pool_select_chunk_bmm(q, k1, k2, max_q, max_k, scale, init_blocks=1, local_blocks=32):
    """BMM-backed Stage1 pooling and exact selection for a D128 short chunk."""
    hq, d = q.shape[1:]
    total_q = q.shape[0]
    hkv = k1.shape[1]
    group = hq // hkv
    n1, n2 = k1.shape[0], k2.shape[0]
    q_block_max = (max_k - 1) // 64
    score_limit = max(q_block_max - local_blocks, 0)
    tiles = triton.cdiv(score_limit, 32)
    fine_width = min(n1, tiles * 128)
    cw = triton.cdiv(n2, 128) * 128
    stride = cw + fine_width
    max_blocks = triton.cdiv(triton.cdiv(max_k, 64), 32) * 32
    max_blocks_pow = max(64, triton.next_power_of_2(max_blocks))
    q_bmm = q.view(total_q, hkv, group, d).permute(1, 0, 2, 3).reshape(hkv, total_q * group, d).contiguous()
    pad = cw - n2
    parts = [k2.permute(1, 2, 0)]
    if pad:
        if pad <= n1:
            parts.append(k1.permute(1, 2, 0)[:, :, :pad])
        else:
            parts.append(torch.zeros((hkv, d, pad), device=q.device, dtype=q.dtype))
    parts.append(k1.permute(1, 2, 0)[:, :, :fine_width])
    keys = torch.cat(parts, dim=2)
    logits = torch.bmm(q_bmm, keys, out_dtype=torch.float32)
    selected = torch.empty((hkv, total_q, 64), device=q.device, dtype=torch.int32)
    bmm_stage1_pool_select_kernel[(total_q, hkv)](
        logits,
        selected,
        total_q,
        max_k,
        n1,
        n2,
        fine_width,
        stride,
        max_blocks,
        cw,
        d ** -0.5 if scale is None else scale,
        GROUP=group,
        BLOCK_N=128,
        INIT=init_blocks,
        LOCAL=local_blocks,
        MAX_BLOCKS_POW=max_blocks_pow,
        num_warps=4,
        num_stages=2,
    )
    return selected


@triton.jit
def _stage1_prep_scan_kernel(
    Q, OutQ, K1, K2, Flags, TOTAL_Q, NK_LEN, NV_LEN,
    PREFIX: tl.constexpr, CHUNK: tl.constexpr,
    HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
    T: tl.constexpr, SCAN_B: tl.constexpr, I64: tl.constexpr,
):
    """Scan Q/K1/K2 once while transposing suffix queries into chunk order."""
    pid, programs = tl.program_id(0), tl.num_programs(0)
    gd: tl.constexpr = GROUP * D
    hq_d: tl.constexpr = HQ * D
    index_ty: tl.constexpr = tl.int64 if I64 else tl.int32
    total_rows = TOTAL_Q - PREFIX
    num_chunks = tl.cdiv(total_rows, CHUNK)
    files: tl.constexpr = tl.cdiv(CHUNK, T)
    total_tiles = num_chunks * HKV * files
    offs_t = tl.arange(0, T)
    offs_gd = tl.arange(0, gd)
    bad_q = tl.zeros((T, gd), tl.int32)
    for tile in tl.range(pid, total_tiles, programs):
        ci = tile // (HKV * files)
        rem = tile - ci * HKV * files
        h = rem // files
        ft = rem - h * files
        rows_ci = tl.minimum(CHUNK, total_rows - ci * CHUNK)
        r = ft * T + offs_t
        rmask = r < rows_ci
        tok = PREFIX + ci * CHUNK + r
        in_base = tok[:, None].to(index_ty) * hq_d + h * gd + offs_gd[None, :]
        x = tl.load(Q + in_base, rmask[:, None], 0.0)
        # Masked lanes load zero bits, which never exceed the unsafe limit.
        bad_q = tl.maximum(bad_q, x.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF)
        out_base = (ci.to(index_ty) * HKV * CHUNK + h * rows_ci + r[:, None]) * gd + offs_gd[None, :]
        tl.store(OutQ + out_base, x, rmask[:, None])
    lane = tl.arange(0, SCAN_B)
    bad_k = tl.zeros((SCAN_B,), tl.int32)
    npref = PREFIX * hq_d
    for tile in tl.range(pid, tl.cdiv(npref, SCAN_B), programs):
        pos = (tile * SCAN_B + lane).to(index_ty)
        x = tl.load(Q + pos, pos < npref, 0.0)
        bad_k = tl.maximum(bad_k, x.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF)
    maxk = tl.maximum(NK_LEN, NV_LEN)
    for tile in tl.range(pid, tl.cdiv(maxk, SCAN_B), programs):
        pos = (tile * SCAN_B + lane).to(index_ty)
        x1 = tl.load(K1 + pos, pos < NK_LEN, 0.0)
        x2 = tl.load(K2 + pos, pos < NV_LEN, 0.0)
        b1 = x1.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF
        b2 = x2.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF
        bad_k = tl.maximum(bad_k, tl.maximum(b1, b2))
    q_bad = tl.max(tl.max(bad_q, axis=1), axis=0)
    k_bad = tl.max(bad_k, axis=0)
    tl.store(Flags + pid, (tl.maximum(q_bad, k_bad) >= 0x5D80).to(tl.int32))


@triton.jit
def _stage1_coarse_lse_narrow_blocked(
    Logits,
    Lse,
    start,
    rows,
    stride,
    cwidth,
    total_q,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    COARSE_TILE: tl.constexpr,
    RB: tl.constexpr,
):
    head_ids = tl.arange(0, GROUP)
    row_ids = tl.arange(0, RB)
    lane = tl.arange(0, COARSE_TILE)
    total_rows = HEADS * rows
    groups = total_rows // RB
    for g in tl.range(tl.program_id(0), groups, tl.num_programs(0)):
        base_row = g * RB
        hk = base_row // rows
        r0 = base_row - hk * rows
        queries = start + r0 + row_ids
        r_idx = base_row + row_ids
        limit_c = tl.minimum(cwidth, tl.maximum(0, (queries + 1) // 64 - 1))
        head_off = (r_idx[:, None, None] * GROUP + head_ids[None, :, None]) * stride
        # Every Stage1 query is in the suffix, so the first coarse tile exists
        # and covers the whole coarse width of these narrow chunks.
        mask = lane[None, None, :] < limit_c[:, None, None]
        x = tl.load(Logits + head_off + lane[None, None, :], mask, float("-inf")).to(tl.float32) * SCALE
        m = tl.max(x, axis=2)
        safe = tl.where(m == float("-inf"), 0.0, m)
        l = tl.sum(tl.exp(x - safe[:, :, None]), axis=2)
        lse = m + tl.log(l)
        lse_off = (hk * total_q + queries)[:, None] * GROUP + head_ids[None, :]
        tl.store(Lse + lse_off, lse)


@triton.jit
def _stage1_coarse_lse_blocked(
    Logits,
    Lse,
    start,
    rows,
    stride,
    cwidth,
    total_q,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    COARSE_TILE: tl.constexpr,
    RB: tl.constexpr,
):
    head_ids = tl.arange(0, GROUP)
    row_ids = tl.arange(0, RB)
    lane = tl.arange(0, COARSE_TILE)
    total_rows = HEADS * rows
    groups = total_rows // RB
    for g in tl.range(tl.program_id(0), groups, tl.num_programs(0)):
        base_row = g * RB
        hk = base_row // rows
        r0 = base_row - hk * rows
        queries = start + r0 + row_ids
        r_idx = base_row + row_ids
        limit_c = tl.minimum(cwidth, tl.maximum(0, (queries + 1) // 64 - 1))
        lim_max = tl.max(limit_c, axis=0)
        min_c = tl.min(limit_c, axis=0)
        head_off = (r_idx[:, None, None] * GROUP + head_ids[None, :, None]) * stride
        col = lane
        # Every Stage1 query is in the suffix and the padded row stride always
        # holds a full tile. Mask only rows whose first tile crosses their
        # coarse width.
        x = tl.load(Logits + head_off + col[None, None, :]).to(tl.float32) * SCALE
        if min_c < COARSE_TILE:
            x = tl.where(col[None, None, :] < limit_c[:, None, None], x, float("-inf"))
        m = tl.max(x, axis=2)
        safe = tl.where(m == float("-inf"), 0.0, m)
        l = tl.sum(tl.exp(x - safe[:, :, None]), axis=2)
        if lim_max > COARSE_TILE:
            # Tiles fully inside every row's coarse width need no mask; keep
            # tile order and online-softmax updates identical for bit-exact LSE.
            full_end = tl.maximum((min_c // COARSE_TILE) * COARSE_TILE, COARSE_TILE)
            for tcol in tl.range(COARSE_TILE, full_end, COARSE_TILE, num_stages=2, loop_unroll_factor=2):
                col = tcol + lane
                x = tl.load(Logits + head_off + col[None, None, :]).to(tl.float32) * SCALE
                tm = tl.max(x, axis=2)
                nm = tl.maximum(m, tm)
                alpha = tl.exp(m - nm)
                p = tl.exp(x - nm[:, :, None])
                l = l * alpha + tl.sum(p, axis=2)
                m = nm
            for tcol in tl.range(full_end, lim_max, COARSE_TILE):
                col = tcol + lane
                mask = col[None, None, :] < limit_c[:, None, None]
                x = tl.load(Logits + head_off + col[None, None, :], mask, float("-inf")).to(tl.float32) * SCALE
                tm = tl.max(x, axis=2)
                nm = tl.maximum(m, tm)
                alpha = tl.exp(m - nm)
                p = tl.exp(x - nm[:, :, None])
                l = l * alpha + tl.sum(p, axis=2)
                m = nm
        lse = m + tl.log(l)
        lse_off = (hk * total_q + queries)[:, None] * GROUP + head_ids[None, :]
        tl.store(Lse + lse_off, lse)


@triton.jit
def _stage1_fine_scores_fast(
    Logits,
    Lse,
    Scores,
    start,
    rows,
    stride,
    fwidth,
    col_offset,
    total_q,
    score_width,
    n1,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    TILE: tl.constexpr,
):
    head_ids = tl.arange(0, GROUP)
    lane_f = tl.arange(0, TILE)
    total_rows = HEADS * rows
    for row in tl.range(tl.program_id(0), total_rows, tl.num_programs(0)):
        hk = row // rows
        r = row - hk * rows
        query = start + r
        q_block = query // 64
        base = (row * GROUP + head_ids[:, None]) * stride
        lse = tl.load(Lse + (hk * total_q + query) * GROUP + head_ids)
        lse_safe = tl.where(lse == float("-inf"), float("inf"), lse)
        limit = tl.minimum(fwidth, tl.maximum(0, 4 * (q_block - local_blocks)))
        out_base = hk * total_q * score_width + query * score_width
        tiles = tl.cdiv(limit, TILE)
        for tile in tl.range(0, tiles):
            col = tile * TILE + lane_f
            logit = tl.load(
                Logits + base + col_offset + col[None, :], col[None, :] < limit, float("-inf")
            ).to(tl.float32) * SCALE
            prob = tl.exp(logit - lse_safe[:, None])
            score = tl.sum(prob, axis=0)
            val = tl.where(col < n1, score, float("-inf"))
            tl.store(Scores + out_base + col, val.to(Scores.dtype.element_ty), col < score_width)


@triton.jit
def _stage1_pool_scores_full(
    scores_ptr,
    out_ptr,
    total_q,
    max_blocks,
    row_offset,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    BR: tl.constexpr,
    BB: tl.constexpr,
    fallback_flags=None,
    flag_count: tl.constexpr = 0,
):
    hk = tl.program_id(0)
    row_tile = tl.program_id(1)
    if fallback_flags is None:
        active = True
    else:
        lane = tl.arange(0, triton.next_power_of_2(flag_count))
        flags = tl.load(fallback_flags + lane, lane < flag_count, 0)
        active = tl.max(flags, 0) == 0
    if active:
        rows = row_offset + row_tile * BR + tl.arange(0, BR)
        # BR == 64 and row_offset is 64-aligned, so every row shares one query block.
        q_block = (row_offset + row_tile * BR) // 64
        score_width = 4 * max_blocks
        score_row = scores_ptr + hk.to(tl.int64) * total_q * score_width + rows[:, None] * score_width
        out_row = out_ptr + hk.to(tl.int64) * total_q * max_blocks + rows[:, None] * max_blocks
        offs_n = tl.arange(0, 4 * BB)
        offs_b = tl.arange(0, BB)
        limit = tl.minimum(max_blocks, q_block + 1)
        for b0 in tl.range(0, limit, BB):
            blocks = b0 + offs_b
            base_col = b0 * 4
            pos = base_col + offs_n
            # Pooled scores are nonnegative BF16 maxima; max returns an input
            # element exactly, so evaluating it in BF16 preserves the stored bits.
            x = tl.load(score_row + pos[None, :], pos[None, :] < score_width, other=float("-inf"))
            ppos = base_col - 4 + offs_n
            p_ok = (ppos[None, :] >= 0) & (ppos[None, :] < score_width)
            xp = tl.load(score_row + ppos[None, :], p_ok, other=float("-inf"))
            s4 = tl.reshape(x, [BR, BB, 2, 2])
            lo, hi = tl.split(s4)
            p0, p2 = tl.split(lo)
            p1, p3 = tl.split(hi)
            qmax = tl.maximum(tl.maximum(p0, p1), tl.maximum(p2, p3))
            sp4 = tl.reshape(xp, [BR, BB, 2, 2])
            _slo, shi = tl.split(sp4)
            _, prev_last = tl.split(shi)
            pooled = tl.maximum(qmax, prev_last)
            forced = (blocks < init_blocks) | (
                (blocks <= q_block) & (blocks >= q_block - local_blocks)
            )
            pooled = tl.where(forced[None, :], float("inf"), pooled)
            tl.store(out_row + blocks[None, :], pooled.to(out_ptr.dtype.element_ty), blocks[None, :] < max_blocks)


def stage1_pool_cann(q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, *, return_flags=False):
    """Full BF16 prefill using aligned, combined CANN BMM logits."""
    total_q, hq, d = q.shape
    hkv = k1.shape[1]
    group = hq // hkv if hkv else 0
    n1, n2 = k1.shape[0], k2.shape[0]
    supported = (
        q.ndim == 3 and k1.ndim == 3 and k2.ndim == 3
        and q.dtype == torch.bfloat16
        and d in (64, 128)
        and hkv > 0 and group == 16
        and k1.shape[1] == hkv and k2.shape[1] == hkv
        and k1.shape[2] == d and k2.shape[2] == d
        and cu_q.numel() == 2 and cu_k1.numel() == 2 and cu_k2.numel() == 2 and cu_k.numel() == 2
        and 8192 <= total_q <= 65536 and total_q % 2048 == 0
        and n1 >= 4 * ((total_q - 1) // 64 - 32)
        and n2 >= total_q // 64 - 1
    )
    if not supported:
        pooled = stage1_pool(
            q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, total_q, total_q, None, True, 1, 32,
        )
        return (pooled, None) if return_flags else pooled
    scale = d ** -0.5
    max_blocks = triton.cdiv(triton.cdiv(total_q, 64), 32) * 32
    device = q.device
    cores = triton.runtime.driver.active.utils.get_aivector_core_num()
    flags = torch.empty((cores,), device=device, dtype=torch.int32)
    wide = max(q.numel(), k1.numel(), k2.numel()) > 2**31 - 1
    prefix = 4096
    align, chunk, fine_tile, coarse_tile, coarse_rb = 128, 4096, 512, 128, 8
    query_buffer = torch.empty((hkv * (total_q - prefix) * group * d,), device=device, dtype=q.dtype)
    _stage1_prep_scan_kernel[(cores,)](
        q, query_buffer, k1, k2, flags, total_q, k1.numel(), k2.numel(),
        PREFIX=prefix, CHUNK=chunk, HQ=hq, HKV=hkv, GROUP=group, D=d,
        T=8 if d == 64 else 4, SCAN_B=4096 if wide else 8192, I64=wide, num_warps=4,
    )
    coarse_keys = k2.permute(1, 2, 0).contiguous()
    fine_keys = k1.permute(1, 2, 0).contiguous()
    out = torch.empty((hkv, total_q, max_blocks), device=device, dtype=q.dtype)
    score_width = 4 * max_blocks
    scores = torch.empty((hkv, total_q, score_width), device=device, dtype=q.dtype)
    lse = torch.empty((hkv, total_q, group), device=device, dtype=torch.float32)
    max_coarse = triton.cdiv(min(n2, total_q // 64 - 1), align) * align
    max_fine = triton.cdiv(min(n1, max(0, 4 * ((total_q - 1) // 64 - 32))), align) * align
    logits_buffer = torch.empty(
        hkv * chunk * group * (max_coarse + max_fine), device=device, dtype=torch.float32,
    )
    packed_coarse_width = 0
    packed_keys = None
    try:
        for chunk_index, start in enumerate(range(prefix, total_q, chunk)):
            stop = min(start + chunk, total_q)
            rows = stop - start
            coarse_width = min(n2, stop // 64 - 1)
            fine_needed = 4 * ((stop - 1) // 64 - 32) if stop > 64 * 33 else 0
            fine_width = min(fine_needed, n1)
            cwpad = triton.cdiv(coarse_width, align) * align
            fwpad = triton.cdiv(fine_width, align) * align
            product_width = cwpad + fwpad
            if packed_keys is None or cwpad != packed_coarse_width or product_width > packed_keys.shape[2]:
                pack_stop = min(total_q, (cwpad + 1) * 64)
                pack_fine = min(n1, 4 * ((pack_stop - 1) // 64 - 32)) if pack_stop > 64 * 33 else 0
                pack_fine_aligned = max(fwpad, triton.cdiv(pack_fine, align) * align)
                parts = [coarse_keys[:, :, :min(cwpad, n2)]]
                pad_width = cwpad - n2
                if pad_width > 0:
                    # Columns beyond the coarse width are masked by both kernels.
                    if n1 >= pad_width:
                        parts.append(fine_keys[:, :, :pad_width])
                    else:
                        parts.append(torch.zeros((hkv, d, pad_width), device=device, dtype=q.dtype))
                parts.append(fine_keys[:, :, :min(pack_fine_aligned, n1)])
                if pack_fine_aligned > n1:
                    parts.append(torch.zeros((hkv, d, pack_fine_aligned - n1), device=device, dtype=q.dtype))
                packed_keys = torch.cat(parts, dim=2)
                packed_coarse_width = cwpad
            logits = logits_buffer[:hkv * rows * group * product_width].view(
                hkv, rows * group, product_width,
            )
            q_offset = chunk_index * chunk * hkv * group * d
            query = query_buffer[q_offset:q_offset + hkv * rows * group * d].view(
                hkv, rows * group, d,
            )
            torch.bmm(query, packed_keys[:, :, :product_width], out_dtype=torch.float32, out=logits)
            coarse_kernel = (
                _stage1_coarse_lse_narrow_blocked if coarse_width <= coarse_tile
                else _stage1_coarse_lse_blocked
            )
            coarse_kernel[(cores,)](
                logits, lse, start, rows, product_width, coarse_width, total_q,
                GROUP=group, HEADS=hkv, SCALE=scale, COARSE_TILE=coarse_tile, RB=coarse_rb,
                num_warps=4, num_stages=2,
            )
            _stage1_fine_scores_fast[(cores * 2,)](
                logits, lse, scores, start, rows, product_width, fine_width, cwpad,
                total_q, score_width, n1,
                init_blocks=1, local_blocks=32,
                GROUP=group, HEADS=hkv, SCALE=scale, TILE=fine_tile,
                num_warps=8, num_stages=3,
            )
        _stage1_pool_scores_full[(hkv, triton.cdiv(total_q - prefix, 64))](
            scores, out, total_q, max_blocks, prefix,
            init_blocks=1, local_blocks=32, BR=64, BB=64,
            num_warps=4,
        )
    except (TypeError, NotImplementedError):
        pooled = stage1_pool(q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, total_q, total_q, None, True, 1, 32)
        return (pooled, flags) if return_flags else pooled
    pooled = stage1_pool(
        q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, total_q, total_q, None, True, 1, 32,
        out=out, fallback_flags=flags,
    )
    return (pooled, flags) if return_flags else pooled

_SELECTION_STREAM_CACHE = {}
_SELECTION_STREAM_LOCK = threading.Lock()


def _selection_aux_stream(device):
    key = (device.index, torch.npu.current_stream(device).npu_stream)
    with _SELECTION_STREAM_LOCK:
        stream = _SELECTION_STREAM_CACHE.get(key)
        if stream is None:
            stream = torch.npu.Stream(device=device)
            _SELECTION_STREAM_CACHE[key] = stream
        return stream


def _cann_band_width(query_start, total_q):
    for band_width in (128, 192, 256, 384, 512, 768, 1024):
        if query_start < min(total_q, band_width * 64):
            return band_width
    return 1024


def stage1_pool_select_cann(q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, *, force_window=False):
    """Pipelined BF16 Stage1 pooling and exact selection for the CANN path.

    Stage1 chunk kernels stay on the caller stream while pooling, encoding and
    exact top-k for a completed chunk run on a private stream, overlapping the
    next chunk's Cube/Vector work. All buffers are owned by this call and the
    caller stream waits for the private stream before returning.
    """
    total_q, hq, d = q.shape
    hkv = k1.shape[1]
    group = hq // hkv if hkv else 0
    n1, n2 = k1.shape[0], k2.shape[0]
    supported = (
        q.ndim == 3 and k1.ndim == 3 and k2.ndim == 3
        and q.dtype == torch.bfloat16
        and d in (64, 128)
        and hkv > 0 and group == 16
        and k1.shape[1] == hkv and k2.shape[1] == hkv
        and k1.shape[2] == d and k2.shape[2] == d
        and cu_q.numel() == 2 and cu_k1.numel() == 2 and cu_k2.numel() == 2 and cu_k.numel() == 2
        and 8192 <= total_q <= 65536 and total_q % 2048 == 0
        and n1 >= 4 * ((total_q - 1) // 64 - 32)
        and n2 >= total_q // 64 - 1
    )
    if not supported:
        from .forward import select_blocks_cann

        pooled = stage1_pool(
            q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, total_q, total_q, None, True, 1, 32,
        )
        return select_blocks_cann(pooled, force_window=force_window), None
    if total_q <= 8192:
        # One 4096-query chunk leaves nothing to overlap; keep the direct path.
        pooled, flags = stage1_pool_cann(
            q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, return_flags=True,
        )
        from .forward import select_blocks_cann

        return select_blocks_cann(pooled, force_window=force_window), flags
    scale = d ** -0.5
    max_blocks = triton.cdiv(triton.cdiv(total_q, 64), 32) * 32
    device = q.device
    cores = triton.runtime.driver.active.utils.get_aivector_core_num()
    flags = torch.empty((cores,), device=device, dtype=torch.int32)
    wide = max(q.numel(), k1.numel(), k2.numel()) > 2**31 - 1
    prefix = 4096
    align, chunk, fine_tile, coarse_tile, coarse_rb = 128, 4096, 512, 128, 8
    query_buffer = torch.empty((hkv * (total_q - prefix) * group * d,), device=device, dtype=q.dtype)
    _stage1_prep_scan_kernel[(cores,)](
        q, query_buffer, k1, k2, flags, total_q, k1.numel(), k2.numel(),
        PREFIX=prefix, CHUNK=chunk, HQ=hq, HKV=hkv, GROUP=group, D=d,
        T=8 if d == 64 else 4, SCAN_B=4096 if wide else 8192, I64=wide, num_warps=4,
    )
    coarse_keys = k2.permute(1, 2, 0).contiguous()
    fine_keys = k1.permute(1, 2, 0).contiguous()
    out = torch.empty((hkv, total_q, max_blocks), device=device, dtype=q.dtype)
    score_width = 4 * max_blocks
    scores = torch.empty((hkv, total_q, score_width), device=device, dtype=q.dtype)
    lse = torch.empty((hkv, total_q, group), device=device, dtype=torch.float32)
    max_coarse = triton.cdiv(min(n2, total_q // 64 - 1), align) * align
    max_fine = triton.cdiv(min(n1, max(0, 4 * ((total_q - 1) // 64 - 32))), align) * align
    logits_buffer = torch.empty(
        hkv * chunk * group * (max_coarse + max_fine), device=device, dtype=torch.float32,
    )
    selected = torch.empty((hkv, total_q, 64), device=device, dtype=torch.int32)
    specs = []
    for start in range(prefix, total_q, chunk):
        stop = min(start + chunk, total_q)
        rows = stop - start
        specs.append((start, stop, rows, _cann_band_width(start, total_q)))
    keys_workspace = torch.empty(
        (hkv * chunk * max(spec[3] for spec in specs),), device=device, dtype=torch.float32,
    )
    main = torch.npu.current_stream(device)
    aux = _selection_aux_stream(device)
    for tensor in (flags, out, scores, selected, keys_workspace):
        tensor.record_stream(aux)
    events = []
    # The identity prefix is independent of Stage1; fill it on the private
    # stream while the caller stream prepares and runs the first chunk.
    with torch.npu.stream(aux):
        rank = torch.arange(64, device=device, dtype=torch.int32)
        visible = torch.arange(prefix, device=device, dtype=torch.int32) // 64 + 1
        identity = torch.where(rank < visible[:, None], rank, -1)
        selected[:, :prefix, :] = identity.expand(hkv, -1, -1)
    packed_coarse_width = 0
    packed_keys = None

    def launch_chunk(spec):
        nonlocal packed_keys, packed_coarse_width
        start, stop, rows, _ = spec
        coarse_width = min(n2, stop // 64 - 1)
        fine_needed = 4 * ((stop - 1) // 64 - 32) if stop > 64 * 33 else 0
        fine_width = min(fine_needed, n1)
        cwpad = triton.cdiv(coarse_width, align) * align
        fwpad = triton.cdiv(fine_width, align) * align
        product_width = cwpad + fwpad
        if packed_keys is None or cwpad != packed_coarse_width or product_width > packed_keys.shape[2]:
            pack_stop = min(total_q, (cwpad + 1) * 64)
            pack_fine = min(n1, 4 * ((pack_stop - 1) // 64 - 32)) if pack_stop > 64 * 33 else 0
            pack_fine_aligned = max(fwpad, triton.cdiv(pack_fine, align) * align)
            parts = [coarse_keys[:, :, :min(cwpad, n2)]]
            pad_width = cwpad - n2
            if pad_width > 0:
                if n1 >= pad_width:
                    parts.append(fine_keys[:, :, :pad_width])
                else:
                    parts.append(torch.zeros((hkv, d, pad_width), device=device, dtype=q.dtype))
            parts.append(fine_keys[:, :, :min(pack_fine_aligned, n1)])
            if pack_fine_aligned > n1:
                parts.append(torch.zeros((hkv, d, pack_fine_aligned - n1), device=device, dtype=q.dtype))
            packed_keys = torch.cat(parts, dim=2)
            packed_coarse_width = cwpad
        logits = logits_buffer[:hkv * rows * group * product_width].view(
            hkv, rows * group, product_width,
        )
        chunk_index = (start - prefix) // chunk
        q_offset = chunk_index * chunk * hkv * group * d
        query = query_buffer[q_offset:q_offset + hkv * rows * group * d].view(
            hkv, rows * group, d,
        )
        torch.bmm(query, packed_keys[:, :, :product_width], out_dtype=torch.float32, out=logits)
        coarse_kernel = (
            _stage1_coarse_lse_narrow_blocked if coarse_width <= coarse_tile
            else _stage1_coarse_lse_blocked
        )
        coarse_kernel[(cores,)](
            logits, lse, start, rows, product_width, coarse_width, total_q,
            GROUP=group, HEADS=hkv, SCALE=scale, COARSE_TILE=coarse_tile, RB=coarse_rb,
            num_warps=4, num_stages=2,
        )
        _stage1_fine_scores_fast[(cores * 2,)](
            logits, lse, scores, start, rows, product_width, fine_width, cwpad,
            total_q, score_width, n1,
            init_blocks=1, local_blocks=32,
            GROUP=group, HEADS=hkv, SCALE=scale, TILE=fine_tile,
            num_warps=8, num_stages=3,
        )

    try:
        # Flags are ready before the chunks. When they indicate an unsafe input,
        # the native fallback fills `out` up front and pooled chunks skip stores.
        stage1_pool(
            q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, total_q, total_q, None, True, 1, 32,
            out=out, fallback_flags=flags,
        )
        launch_chunk(specs[0])
        event = torch.npu.Event()
        event.record(main)
        events.append(event)
        for chunk_index, spec in enumerate(specs):
            if chunk_index + 1 < len(specs):
                launch_chunk(specs[chunk_index + 1])
                event = torch.npu.Event()
                event.record(main)
                events.append(event)
            start, stop, rows, band_width = spec
            with torch.npu.stream(aux):
                aux.wait_event(events[chunk_index])
                _stage1_pool_scores_full[(hkv, rows // 64)](
                    scores, out, total_q, max_blocks, start,
                    init_blocks=1, local_blocks=32, BR=64, BB=64,
                    fallback_flags=flags, flag_count=flags.numel(), num_warps=4,
                )
                keys = keys_workspace[:hkv * rows * band_width].view(hkv, rows, band_width)
                encode_cann_topk_kernel[(cores,)](
                    out, keys, total_q, start, rows, max_blocks, band_width, hkv, 4, force_window,
                    num_warps=4,
                )
                indices = keys.topk(64, sorted=False).indices.to(torch.float32).sort().values.to(torch.int32)
                selected[:, start:stop, :] = indices
    except (TypeError, NotImplementedError):
        main.wait_stream(aux)
        from .forward import select_blocks_cann

        pooled = stage1_pool(
            q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, total_q, total_q, None, True, 1, 32,
        )
        return select_blocks_cann(pooled, force_window=force_window), flags
    main.wait_stream(aux)
    return selected, flags


def _stage1_decode_select_compact(
    q, keys, coarse_extent, cu_q, cu_k, max_k, scale, init_blocks, local_blocks
):
    """Single-token/single-sequence stage1 selection over head-major keys.

    Consumes the head-major combined keys written by compress_pair_decode. The
    FP32 product tensor is owned by this operator call and only read by the
    Vector-only selection kernel.
    """
    if q.dtype != torch.bfloat16 or keys.dtype != torch.bfloat16:
        raise ValueError("fused decode selection requires bfloat16 tensors")
    hq, d = q.shape[1:]
    hkv = keys.shape[0]
    max_blocks = triton.cdiv(triton.cdiv(max_k, 64), 32) * 32
    max_blocks_pow = triton.next_power_of_2(max_blocks)
    selected = torch.empty((hkv, q.shape[0], 64), device=q.device, dtype=torch.int32)
    query = q.view(hkv, hq // hkv, d)
    products = torch.bmm(query, keys.transpose(1, 2), out_dtype=torch.float32)
    stage1_decode_select_kernel[(hkv, cu_q.numel() - 1)](
        products,
        selected,
        cu_q,
        cu_k,
        q.shape[0],
        max_blocks,
        d**-0.5 if scale is None else scale,
        group=hq // hkv,
        block_q=1,
        block_g=max(16, triton.next_power_of_2(hq // hkv)),
        coarse_extent=coarse_extent,
        key_extent=keys.shape[1],
        block_n=128,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        max_blocks_pow=max_blocks_pow,
        wide_offsets=max(q.numel(), keys.numel(), selected.numel()) > 2**31 - 1,
        num_warps=4,
        num_stages=2,
    )
    return selected


def stage1_decode_select(
    q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, max_k, scale, init_blocks, local_blocks
):
    """Internal one-token stage1 pooling fused with exact top-k selection.

    Preserves the original per-key-tensor calling convention. Single-sequence
    decode uses the compact Vector-only path; other direct callers keep the
    exact selection semantics over their packed sequences.
    """
    d = q.shape[-1]
    hkv = k1.shape[1]
    if q.shape[0] == 1 and cu_q.numel() == 2 and cu_k.numel() == 2:
        keys = torch.cat((k2.permute(1, 0, 2), k1.permute(1, 0, 2)), dim=1).contiguous()
        return _stage1_decode_select_compact(
            q, keys, k2.shape[0], cu_q, cu_k, max_k, scale, init_blocks, local_blocks,
        )
    total_q = q.shape[0]
    selected = torch.empty((hkv, total_q, 64), device=q.device, dtype=torch.int32)
    cu_q_host = cu_q.cpu().tolist()
    cu_k1_host = cu_k1.cpu().tolist()
    cu_k2_host = cu_k2.cpu().tolist()
    for batch in range(cu_q.numel() - 1):
        q_start, q_end = cu_q_host[batch], cu_q_host[batch + 1]
        if q_start >= q_end:
            continue
        k1_start, k1_end = cu_k1_host[batch], cu_k1_host[batch + 1]
        k2_start, k2_end = cu_k2_host[batch], cu_k2_host[batch + 1]
        if k1_end <= k1_start and k2_end <= k2_start:
            keys = torch.empty((hkv, 0, d), device=q.device, dtype=q.dtype)
            coarse_extent = 0
        else:
            keys = torch.cat(
                (k2[k2_start:k2_end].permute(1, 0, 2), k1[k1_start:k1_end].permute(1, 0, 2)),
                dim=1,
            ).contiguous()
            coarse_extent = k2_end - k2_start
        row = _stage1_decode_select_compact(
            q[q_start:q_start + 1],
            keys,
            coarse_extent,
            torch.tensor([0, 1], device=q.device, dtype=torch.int32),
            torch.tensor([0, max(0, k2_end - k2_start + k1_end - k1_start)], device=q.device, dtype=torch.int32),
            max_k,
            scale,
            init_blocks,
            local_blocks,
        )
        selected[:, q_start:q_start + 1] = row
    return selected
