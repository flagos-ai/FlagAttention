# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Triton kernels for packed InfLLM-V2 on Ascend."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def reverse_index_kernel(
    Selected,
    CuQ,
    Queries,
    TOTAL_Q: tl.constexpr,
    TOPK: tl.constexpr,
    HKV: tl.constexpr,
    MAX_Q: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    owner = tl.program_id(0)
    block = owner % MAX_BLOCKS
    hk = owner // MAX_BLOCKS % HKV
    batch = owner // (MAX_BLOCKS * HKV)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    q_len = qe - qs
    base, ranks = tl.arange(0, BQ), tl.arange(0, BK)
    # Bound the live [query, rank] tile by the AIV UB budget.
    for q0 in tl.range(0, q_len, BQ):
        qi = q0 + base
        occurrences = tl.zeros((BQ,), tl.int32)
        for r0 in tl.range(0, TOPK, BK):
            rank = r0 + ranks
            selected = tl.load(
                Selected + (hk.to(tl.int64) * TOTAL_Q + qs + qi[:, None]) * TOPK + rank[None, :],
                (qi[:, None] < q_len) & (rank[None, :] < TOPK),
                other=-1,
            )
            occurrences += tl.sum((selected == block).to(tl.int32), axis=1)
        # Each owner writes contiguous query slots. Scatter compaction
        # would require a shared SyncBlockLock on Ascend.
        tl.store(Queries + owner.to(tl.int64) * MAX_Q + qi, occurrences, qi < q_len)


@triton.jit
def stage1_kernel(
    q_ptr,
    k1_ptr,
    k2_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k1_ptr,
    cu_k2_ptr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    max_k1,
    scale,
    k1_stride: tl.constexpr,
    k2_stride: tl.constexpr,
    causal: tl.constexpr,
    block_q: tl.constexpr,
    block_g: tl.constexpr,
    block_d: tl.constexpr,
    block_n: tl.constexpr,
    max_q: tl.constexpr,
):
    for virtual_query in tl.range(tl.program_id(0), tl.cdiv(max_q, block_q), tl.num_programs(0)):
        q_local_start = virtual_query * block_q
        hk = tl.program_id(1)
        batch = tl.program_id(2)
        q_start = tl.load(cu_q_ptr + batch)
        q_end = tl.load(cu_q_ptr + batch + 1)
        if not q_start + q_local_start >= q_end:
            k1_start = tl.load(cu_k1_ptr + batch)
            k1_end = tl.load(cu_k1_ptr + batch + 1)
            k2_start = tl.load(cu_k2_ptr + batch)
            k2_end = tl.load(cu_k2_ptr + batch + 1)
            k1_len = k1_end - k1_start
            k2_len = k2_end - k2_start
            q_len = q_end - q_start
            offs_q = tl.arange(0, block_q)
            q_local = q_local_start + offs_q
            q_index = (q_start + q_local).to(tl.int64)
            q_mask = q_index < q_end
            offs_g = tl.arange(0, block_g)
            offs_d = tl.arange(0, block_d)
            q_ptrs = (
                q_ptr
                + q_index[:, None, None] * hq * d
                + (hk * group + offs_g[None, :, None]) * d
                + offs_d[None, None, :]
            )
            q = tl.load(
                q_ptrs,
                mask=q_mask[:, None, None] & (offs_g[None, :, None] < group) & (offs_d[None, None, :] < d),
                other=0.0,
            )
            q = tl.reshape(q, [block_q * block_g, block_d])
            m = tl.full((block_q, block_g), float("-inf"), tl.float32)
            l = tl.zeros((block_q, block_g), tl.float32)
            coarse_stride = tl.where(k1_len == k2_len, k1_stride, k2_stride)
            coarse_q_len = tl.maximum(0, q_len - coarse_stride + 1) // coarse_stride
            coarse_right = tl.maximum(0, (q_local + 1) // coarse_stride - 1 + k2_len - coarse_q_len)
            offs_n = tl.arange(0, block_n)
            for start_n in tl.range(0, k2_len, block_n):
                pos = start_n + offs_n
                k_ptrs = k2_ptr + (k2_start.to(tl.int64) + pos[None, :]) * hkv * d + hk * d + offs_d[:, None]
                kval = tl.load(k_ptrs, mask=(offs_d[:, None] < d) & (pos[None, :] < k2_len), other=0.0)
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
            for start_n in tl.range(0, k1_len, block_n):
                pos = start_n + offs_n
                k_ptrs = k1_ptr + (k1_start.to(tl.int64) + pos[None, :]) * hkv * d + hk * d + offs_d[:, None]
                kval = tl.load(k_ptrs, mask=(offs_d[:, None] < d) & (pos[None, :] < k1_len), other=0.0)
                logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
                valid_n = q_mask[:, None] & (pos[None, :] < k1_len)
                if causal:
                    valid_n = valid_n & (pos[None, :] < fine_right[:, None])
                valid_g = offs_g < group
                allowed = valid_g[None, :, None] & valid_n[:, None, :] & (l[:, :, None] > 0.0)
                probs = tl.exp(logits - lse[:, :, None])
                probs = tl.where(allowed & (probs < float("inf")), probs, 0.0)
                score = tl.sum(probs, axis=1).to(q_ptr.dtype.element_ty).to(tl.float32)
                out_ptrs = out_ptr + hk.to(tl.int64) * total_q * max_k1 + q_index[:, None] * max_k1 + pos[None, :]
                tl.store(out_ptrs, score, mask=q_mask[:, None] & (pos[None, :] < k1_len))


@triton.jit
def pool_scores_kernel(
    score_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k1_ptr,
    cu_k_ptr,
    total_q,
    max_k1,
    max_blocks,
    block_size: tl.constexpr,
    block_stride: tl.constexpr,
    pool_window: tl.constexpr,
    pad: tl.constexpr,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    block_b: tl.constexpr,
    valid_only: tl.constexpr,
    max_q: tl.constexpr,
):
    for virtual_query in tl.range(tl.program_id(0), max_q, tl.num_programs(0)):
        q_local = virtual_query
        hk = tl.program_id(1)
        batch = tl.program_id(2)
        q_start = tl.load(cu_q_ptr + batch)
        q_end = tl.load(cu_q_ptr + batch + 1)
        if not q_start + q_local >= q_end:
            k1_len = tl.load(cu_k1_ptr + batch + 1) - tl.load(cu_k1_ptr + batch)
            q_len = q_end - q_start
            k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
            q_position = k_len - q_len + q_local
            offs_b = tl.arange(0, block_b)
            active = offs_b < max_blocks
            if valid_only:
                valid_blocks = tl.minimum(
                    max_blocks,
                    tl.minimum((k_len + block_size - 1) // block_size, (q_position + block_size) // block_size),
                )
                active = active & (offs_b < valid_blocks)
            q_block = q_position // block_size
            forced = (offs_b < init_blocks) | (q_block >= offs_b) & (q_block <= offs_b + local_blocks)
            pooled = tl.full((block_b,), float("-inf"), tl.float32)
            for j in tl.static_range(0, pool_window):
                fine = offs_b * block_stride - pad + j
                load_mask = active & ~forced & (fine >= 0) & (fine < k1_len)
                safe_fine = tl.minimum(tl.maximum(fine, 0), tl.maximum(k1_len - 1, 0))
                ptrs = score_ptr + hk.to(tl.int64) * total_q * max_k1 + (q_start.to(tl.int64) + q_local) * max_k1 + safe_fine
                value = tl.load(ptrs, mask=load_mask, other=0.0).to(tl.float32)
                value = tl.where(load_mask, value, float("-inf"))
                pooled = tl.maximum(pooled, value)
            pooled = tl.where(forced, float("inf"), pooled)
            out_ptrs = out_ptr + hk.to(tl.int64) * total_q * max_blocks + (q_start.to(tl.int64) + q_local) * max_blocks + offs_b
            tl.store(out_ptrs, pooled, mask=active)


@triton.jit
def _unsafe_for_paged(x):
    # D <= 128 and |scale| <= 1 keep a dot of values below 2**60
    # within FP32. FP16 already bounds finite inputs much more tightly.
    limit: tl.constexpr = 0x5D80 if x.dtype == tl.bfloat16 else 0x7C00
    return (x.to(tl.int16, bitcast=True) & 0x7FFF) >= limit


@triton.jit
def _paged_pair_needs_retry(
    Q, Selected, PageFirst, Flags, CuK, PageOffsets, q_index, q_start, q_end, q_local, batch, hk, total_q,
    HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    TOPK: tl.constexpr, BS: tl.constexpr, PROGRAMS: tl.constexpr,
):
    k_len = tl.load(CuK + batch + 1) - tl.load(CuK + batch)
    visible = tl.maximum(0, tl.minimum(k_len, k_len - (q_end - q_start) + q_local + 1))
    ranks = tl.arange(0, triton.next_power_of_2(TOPK))
    legal = ranks < tl.cdiv(visible, BS)
    block = ranks
    if Selected is not None:
        block = tl.load(Selected + (hk.to(tl.int64) * total_q + q_index) * TOPK + ranks)
        legal = legal & (block >= 0) & (block < tl.cdiv(visible, BS))
    safe = tl.where(legal, block, 0)
    page = hk * tl.cdiv(k_len, BS) + safe
    if PageOffsets is not None:
        page += tl.load(PageOffsets + batch)
    # A pack program writes page metadata only if its KV flag is set.
    resolved = legal & ((tl.load(Flags + page % PROGRAMS, legal, 0) & 2) != 0)
    first = tl.load(PageFirst + page, resolved, BS)
    kv_bad = tl.max((resolved & (first < tl.minimum(BS, visible - safe * BS))).to(tl.int32), 0) != 0
    # A causal page exposes a prefix, so its first unsafe token is sufficient.
    dims = tl.arange(0, triton.next_power_of_2(G * D))
    q = tl.load(Q + q_index.to(tl.int64) * HQ * D + hk * G * D + dims, dims < G * D, 0)
    q_bad = tl.max(_unsafe_for_paged(q).to(tl.int32), 0) != 0
    return kv_bad | (q_bad & (tl.max(legal.to(tl.int32), 0) != 0))


@triton.jit
def attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    selected_ptr,
    out_ptr,
    lse_ptr,
    cu_q_ptr,
    cu_k_ptr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    scale,
    topk: tl.constexpr,
    sparse_block: tl.constexpr,
    causal: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
    store_lse: tl.constexpr,
    ranks_per_tile: tl.constexpr,
    max_q: tl.constexpr,
    dense: tl.constexpr = False,
    selection_is_compact: tl.constexpr = False,
    wide_offsets: tl.constexpr = False,
    exception_flags=None,
    flag_count: tl.constexpr = 0,
    exception_pages=None,
    exception_page_offsets=None,
    value_scale: tl.constexpr = 1,
    replay: tl.constexpr = False,
    inline_retry: tl.constexpr = False,
):
    tl.static_assert(not inline_retry or not store_lse)
    index_ty: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    q_limit = max_q
    retry_all = False
    if exception_flags is not None:
        i = tl.arange(0, triton.next_power_of_2(flag_count))
        bits = tl.load(exception_flags + i, i < flag_count, 0)
        q_limit = tl.where(tl.sum(bits, 0) != 0, max_q, 0)
        retry_all = tl.max(bits, 0) >= 4
    for q_local in tl.range(tl.program_id(0), q_limit, tl.num_programs(0)):
        hk = tl.program_id(1)
        batch = tl.program_id(2)
        q_start = tl.load(cu_q_ptr + batch)
        q_end = tl.load(cu_q_ptr + batch + 1)
        q_index = (q_start + q_local).to(index_ty)
        active = q_index < q_end
        if replay:
            lanes = tl.arange(0, triton.next_power_of_2(group * d))
            prior_ptr = out_ptr + q_index * hq * d + hk * group * d + lanes
            prior = tl.load(prior_ptr, active & (lanes < group * d), 0.0)
            nonfinite = (prior.to(tl.int16, bitcast=True) & 0x7F80) == 0x7F80
            active = active & (tl.max(nonfinite.to(tl.int32), 0) != 0)
        if exception_pages is not None and active:
            active = retry_all | _paged_pair_needs_retry(
                q_ptr, selected_ptr, exception_pages, exception_flags, cu_k_ptr, exception_page_offsets,
                q_index, q_start, q_end, q_local, batch, hk, total_q,
                hq, hkv, group, d, topk, sparse_block, flag_count,
            )
        scaled_pass = False
        while active:
            active = False
            scale_v = value_scale
            if inline_retry:
                scale_v = tl.where(scaled_pass, value_scale, 1)
            k_start = tl.load(cu_k_ptr + batch)
            k_end = tl.load(cu_k_ptr + batch + 1)
            q_len = q_end - q_start
            k_len = k_end - k_start
            offs_m = tl.arange(0, block_m)
            offs_n = tl.arange(0, block_n)
            offs_d = tl.arange(0, block_d)
            heads = hk * group + offs_m
            m_mask = offs_m < group
            d_mask = offs_d < d
            q_ptrs = q_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :]
            qv = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
            m_i = tl.full((block_m,), float("-inf"), tl.float32)
            l_i = tl.zeros((block_m,), tl.float32)
            acc = tl.zeros((block_m, block_d), tl.float32)
            causal_limit = k_len - q_len + q_local + 1
            rank_count = topk
            if causal and selection_is_compact:
                # Direct selections can contain repeated blocks or padding before valid ranks.
                rank_count = tl.minimum(rank_count, (causal_limit + sparse_block - 1) // sparse_block)
            block_limit = tl.cdiv(k_len, sparse_block)
            for rank_start in tl.range(0, rank_count, ranks_per_tile):
                if ranks_per_tile == 1:
                    if selected_ptr is None:
                        block = rank_start
                    else:
                        block = tl.load(
                            selected_ptr + hk.to(index_ty) * total_q * topk + q_index * topk + rank_start
                        )
                    legal = (block >= 0) & (block < block_limit)
                    pos = tl.where(legal, block, 0) * sparse_block + offs_n
                    n_mask = legal & (pos < k_len)
                else:
                    rank = rank_start + offs_n // sparse_block
                    if selected_ptr is None:
                        block = rank
                    else:
                        block = tl.load(
                            selected_ptr
                            + hk.to(index_ty) * total_q * topk
                            + q_index * topk
                            + tl.minimum(rank, topk - 1),
                            rank < rank_count,
                            other=-1,
                        )
                    legal = (block >= 0) & (block < block_limit)
                    pos = tl.where(legal, block, 0) * sparse_block + offs_n % sparse_block
                    n_mask = (rank < rank_count) & legal & (pos < k_len)
                if causal:
                    n_mask = n_mask & (pos < causal_limit)
                kv_mask = n_mask[:, None] & d_mask[None, :]
                k_ptrs = k_ptr + (k_start.to(index_ty) + pos[:, None]) * hkv * d + hk * d + offs_d[None, :]
                kval = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                logits = tl.dot(qv, tl.trans(kval), out_dtype=tl.float32) * scale
                logits = tl.where(m_mask[:, None] & n_mask[None, :], logits, float("-inf"))
                tile_m = tl.max(logits, axis=1)
                new_m = tl.maximum(m_i, tile_m)
                alpha = tl.where(new_m == float("-inf"), 0.0, tl.exp(m_i - new_m))
                # An all -inf tile has zero mass until a finite logit is seen.
                center = tl.where(new_m == float("-inf"), 0.0, new_m)
                probs = tl.where(m_mask[:, None] & n_mask[None, :], tl.exp(logits - center[:, None]), 0.0)
                v_ptrs = v_ptr + (k_start.to(index_ty) + pos[:, None]) * hkv * d + hk * d + offs_d[None, :]
                vval = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                if value_scale > 1:
                    # Bound the unnormalized BF16 P@V sum within FP32 range.
                    # Scale the smaller (block_m, block_n) probability tile used
                    # by the dot instead of materialising a (block_n, block_d)
                    # FP32 copy of V; the latter overflows the AIV UB budget for
                    # the 8K/topk>=64 prefill (205 KiB required vs 192 KiB).
                    # The softmax mass must stay unscaled: the epilogue converts
                    # ``acc / l_i`` back with ``* value_scale``, so scaling
                    # ``l_i`` here too would over-scale the result and shift LSE.
                    if inline_retry:
                        probs_dot = probs * tl.where(scaled_pass, 1.0 / value_scale, 1.0)
                    else:
                        probs_dot = probs * (1.0 / value_scale)
                else:
                    probs_dot = probs
                acc = acc * alpha[:, None] + tl.dot(probs_dot.to(vval.dtype), vval, out_dtype=tl.float32)
                l_i = l_i * alpha + tl.sum(probs, axis=1)
                m_i = new_m
            normalized = acc / l_i[:, None]
            if dense:
                # Dense block IDs cover every visible token.
                has_tokens = (k_len > 0) & (not causal or causal_limit > 0)
            else:
                # Inspect selected IDs only when a zero mass could come from
                # either an empty row or a nonempty row of -inf logits.
                has_tokens = False
                if tl.sum(((l_i == 0.0) & m_mask).to(tl.int32), 0) != 0:
                    r = tl.arange(0, triton.next_power_of_2(topk))
                    base = (hk.to(index_ty) * total_q + q_index) * topk
                    picked = tl.load(selected_ptr + base + r, r < tl.minimum(rank_count, topk), -1)
                    visible = tl.minimum(k_len, causal_limit) if causal else k_len
                    has_tokens = tl.sum(((picked >= 0) & (picked < tl.cdiv(visible, sparse_block))).to(tl.int32), 0) != 0
            nan_mass = (l_i.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
            invalid = tl.where(nan_mass[:, None] | has_tokens, float("nan"), 0.0)
            result = tl.where(l_i[:, None] > 0.0, normalized * scale_v, invalid).to(out_ptr.dtype.element_ty)
            if value_scale > 1:
                # A finite weighted mean cannot exceed the BF16 input range.
                # The bit below either infinity is the signed maximum finite value.
                mean_is_finite = (normalized.to(tl.int32, bitcast=True) & 0x7FFFFFFF) < 0x7F800000
                result_bits = result.to(tl.int16, bitcast=True)
                overflow = mean_is_finite & ((result_bits & 0x7FFF) == 0x7F80)
                if inline_retry:
                    overflow = overflow & scaled_pass
                result = (result_bits - overflow.to(tl.int16)).to(tl.bfloat16, bitcast=True)
            dst = out_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :]
            output_mask = m_mask[:, None] & d_mask[None, :]
            if replay or (inline_retry and scaled_pass):
                # Other channels already have a finite unscaled result.
                previous = tl.load(dst, output_mask, 0.0)
                previous_is_finite = (previous.to(tl.int16, bitcast=True) & 0x7FFF) < 0x7F80
                result = tl.where(previous_is_finite, previous, result)
            tl.store(dst, result, mask=output_mask)
            if inline_retry and not scaled_pass:
                # Retry only this query/head group and preserve its finite channels.
                nonfinite = (result.to(tl.int16, bitcast=True) & 0x7FFF) >= 0x7F80
                active = tl.max(tl.max((nonfinite & output_mask).to(tl.int32), 1), 0) != 0
                scaled_pass = True
            if store_lse:
                # Backward treats -inf as an empty row. A selected row with
                # undefined probabilities must retain its NaN gradient.
                empty_lse = tl.where(nan_mass | has_tokens, float("nan"), float("-inf"))
                lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), empty_lse)
                tl.store(lse_ptr + q_index * hq + heads, lse, mask=m_mask)


@triton.jit
def encode_cann_topk_kernel(Score, Key, TOTAL_Q: tl.constexpr, query_start,
                            BAND_ROWS: tl.constexpr, SCORE_STRIDE: tl.constexpr,
                            WIDTH: tl.constexpr, HEADS: tl.constexpr, TILE: tl.constexpr,
                            FORCE_WINDOW: tl.constexpr):
    col = tl.arange(0, triton.next_power_of_2(WIDTH))
    for tile in tl.range(tl.program_id(0), tl.cdiv(HEADS * BAND_ROWS, TILE), tl.num_programs(0)):
        row = tile * TILE + tl.arange(0, TILE)
        head = row // BAND_ROWS
        query = query_start + row - head * BAND_ROWS
        in_range = row < HEADS * BAND_ROWS
        visible = col[None, :] <= query[:, None] // 64
        offset = (head * TOTAL_Q + query)[:, None] * SCORE_STRIDE + col[None, :]
        read = in_range[:, None] & visible
        if FORCE_WINDOW:
            forced = (col[None, :] == 0) | (col[None, :] >= query[:, None] // 64 - 32)
            read = read & ~forced
        score = tl.load(Score + offset, read, 0.0)
        bits = score.to(tl.int16, bitcast=True).to(tl.int32)
        magnitude = bits & 32767
        order = tl.where(bits < 0, 32767 - magnitude, 32768 + magnitude)
        order = tl.where(magnitude == 0, 32768, order)
        order = tl.where(magnitude > 32640, 65535, order)
        if FORCE_WINDOW:
            order = tl.where(forced, 65408, order)
        # Reversed IDs give each key a unique rank. Reinterpret in the
        # positive normal FP32 range to preserve all 26 integer bits.
        key = tl.where(visible, (order << 10) | (1023 - col[None, :]), 0)
        fp_key = (key + 0x3F800000).to(tl.float32, bitcast=True)
        tl.store(Key + row[:, None] * WIDTH + col[None, :], fp_key, in_range[:, None] & (col[None, :] < WIDTH))


@triton.jit
def select_blocks_persistent_kernel(
    score_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k_ptr,
    total_q,
    max_blocks,
    block_size: tl.constexpr,
    topk: tl.constexpr,
    block_b: tl.constexpr,
    max_q: tl.constexpr,
):
    for virtual_query in tl.range(tl.program_id(0), max_q, tl.num_programs(0)):
        qi, hk, batch = (virtual_query + 0, tl.program_id(1), tl.program_id(2))
        qs, qe = (tl.load(cu_q_ptr + batch), tl.load(cu_q_ptr + batch + 1))
        if not qs + qi >= qe:
            klen = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
            qpos = klen - (qe - qs) + qi
            valid_blocks = tl.minimum(
                max_blocks, tl.minimum(tl.cdiv(klen, block_size), (qpos + block_size) // block_size)
            )
            rank = tl.arange(0, topk)
            base = out_ptr + (hk.to(tl.int64) * total_q + qs + qi) * topk
            if valid_blocks <= topk:
                tl.store(base + rank, tl.where(rank < valid_blocks, rank, -1))
            else:
                lane = tl.arange(0, block_b)
                score_offset = (hk.to(tl.int64) * total_q + qs + qi) * max_blocks
                if score_ptr.dtype.element_ty == tl.bfloat16 and topk <= 64 and block_b <= 128:
                    # Exact 16-bit selection: NaNs above +inf, signed zeros
                    # equal, and lower block IDs win ties. The radix threshold
                    # replaces 64 full-width key reductions with 16 counts.
                    raw = tl.load(score_ptr + score_offset + lane, lane < valid_blocks, other=float("-inf"))
                    bits = raw.to(tl.int16, bitcast=True).to(tl.int32)
                    magnitude = bits & 32767
                    order = tl.where(bits < 0, 32767 - magnitude, 32768 + magnitude)
                    order = tl.where(magnitude == 0, 32768, order)
                    order = tl.where(magnitude > 32640, 65535, order)
                    order = tl.where(lane < valid_blocks, order, -1)
                    threshold = 0
                    for bit in tl.range(0, 16):
                        probe = threshold | (1 << (15 - bit))
                        count = tl.sum((order >= probe).to(tl.int32), axis=0)
                        threshold = tl.where(count >= topk, probe, threshold)
                    above = order > threshold
                    tied = order == threshold
                    n_above = tl.sum(above.to(tl.int32), axis=0)
                    take = above | (tied & (tl.cumsum(tied.to(tl.int32), axis=0) <= topk - n_above))
                    position = tl.cumsum(take.to(tl.int32), axis=0) - 1
                    tl.store(base + position, lane, mask=take)
                else:
                    score = tl.load(score_ptr + score_offset + lane, lane < valid_blocks, other=float("-inf")).to(
                        tl.float32
                    )
                    # Match stable descending reference ordering: NaNs rank ahead
                    # of +inf, and signed zeros compare equal so the lower block ID
                    # wins their tie.
                    is_nan = score != score  # noqa: PLR0124 - Triton NaN classification
                    score = tl.where(is_nan | (score == 0.0), 0.0, score)
                    if score_ptr.dtype.element_ty == tl.bfloat16:
                        bits16 = score.to(tl.int32, bitcast=True)
                        magnitude = (bits16 & 2147483647) >> 16
                        ordered = tl.where(bits16 < 0, 32767 - magnitude, 32768 + magnitude).to(tl.uint32)
                        key = ((ordered << 12) | (4095 - lane).to(tl.uint32)).to(tl.int32)
                        nan_key = ((65535 << 12) | (4095 - lane).to(tl.uint32)).to(tl.int32)
                        key = tl.where(is_nan, nan_key, key)
                        key = tl.where(lane < valid_blocks, key, -1)
                    else:
                        bits = score.to(tl.uint32, bitcast=True)
                        key = (
                            bits ^ tl.where(bits & 2147483648 != 0, 4294967295, 2147483648).to(tl.uint32) ^ 2147483648
                        ).to(tl.int32)
                        key = tl.where(is_nan, 2147483647, key)
                        key = tl.where(lane < valid_blocks, key, -2147483648)
                    selected = tl.full((topk,), 2147483647, tl.int32)
                    first_rank = 0
                    if score_ptr.dtype.element_ty == tl.bfloat16 and topk == 64 and block_b <= 1024:
                        # Default pooling forces block 0 and the last 33
                        # visible blocks to +inf. Check the score row before
                        # preselecting them, including when a NaN outranks them.
                        forced = (lane == 0) | ((lane >= valid_blocks - 33) & (lane < valid_blocks))
                        high = key >= (65408 << 12)
                        regular = tl.max(((forced != high) | is_nan).to(tl.int32), axis=0) == 0
                        first_rank = tl.where(regular, 34, 0)
                        forced_id = tl.where(rank == 0, 0, valid_blocks - 34 + rank)
                        selected = tl.where(regular & (rank < 34), forced_id, selected)
                        key = tl.where(regular & forced, -1, key)
                    if score_ptr.dtype.element_ty == tl.bfloat16:
                        # Positive normal FP32 keys compare with the same bit
                        # order and use the faster floating-point reduction.
                        fkey = (key + 0x3F800000).to(tl.float32, bitcast=True)
                        fkey = tl.where(key >= 0, fkey, float("-inf"))
                        for r in tl.range(first_rank, topk):
                            largest_f = tl.max(fkey, axis=0)
                            largest = largest_f.to(tl.int32, bitcast=True) - 0x3F800000
                            chosen = 4095 - (largest & 4095)
                            selected = tl.where(rank == r, chosen, selected)
                            fkey = tl.where(lane == chosen, float("-inf"), fkey)
                    else:
                        for r in tl.range(first_rank, topk):
                            largest = tl.max(key, axis=0)
                            chosen = tl.min(tl.where(key == largest, lane, 2147483647), axis=0)
                            selected = tl.where(rank == r, chosen, selected)
                            key = tl.where(lane == chosen, -2147483648, key)
                    if topk <= 64:
                        position = tl.sum((selected[:, None] > selected[None, :]).to(tl.int32), axis=1)
                        tl.store(base + position, selected)
                    else:
                        for r in tl.range(0, topk):
                            chosen = tl.min(selected, axis=0)
                            tl.store(base + r, chosen)
                            selected = tl.where(selected == chosen, 2147483647, selected)


@triton.jit
def paged_retry_attention_kernel(
    Q, K, V, Selected, Out, LSE, CuQ, CuK, Store, Control,
    hq: tl.constexpr, hkv: tl.constexpr, group: tl.constexpr, d: tl.constexpr,
    total_q, scale, topk: tl.constexpr, sparse_block: tl.constexpr, causal: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_d: tl.constexpr, store_lse: tl.constexpr,
    ranks_per_tile: tl.constexpr, max_q: tl.constexpr, dense: tl.constexpr,
    selection_is_compact: tl.constexpr, wide_offsets: tl.constexpr,
    exception_flags, flag_count: tl.constexpr, exception_pages, exception_page_offsets,
    value_scale: tl.constexpr, replay: tl.constexpr, inline_retry: tl.constexpr,
):
    tl.static_assert(not store_lse and not replay and causal)
    tile = tl.program_id(0)
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    programs = tl.num_programs(0)
    worker = (batch * hkv + hk) * programs + tile
    low_precision = Store + worker * ((block_m + 2 * block_n) * block_d + block_m * block_n)
    high_precision = Control + worker * (1 + block_m * (block_n + block_d))
    q_buffer = low_precision
    k_buffer = q_buffer + block_m * block_d
    v_buffer = k_buffer + block_n * block_d
    p_buffer = v_buffer + block_n * block_d
    s_buffer = high_precision + 1
    o_buffer = s_buffer + block_m * block_n
    with al.scope(core_mode="cube"):
        cm = tl.arange(0, block_m)
        cn = tl.arange(0, block_n)
        cd = tl.arange(0, block_d)
        cq = cm[:, None] * block_d + cd[None, :]
        ck = cn[:, None] * block_d + cd[None, :]
        cp = cm[:, None] * block_n + cn[None, :]
        al.sync_block_wait("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
        has_work = tl.load(high_precision) > 0.0
        while has_work:
            q_value = tl.load(q_buffer + cq)
            k_value = tl.load(k_buffer + ck)
            scores = tl.dot(q_value, tl.trans(k_value), out_dtype=tl.float32)
            tl.store(s_buffer + cp, scores)
            al.sync_block_set("cube", "vector", 1)
            al.sync_block_wait("vector", "cube", 2, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
            p_value = tl.load(p_buffer + cp)
            v_value = tl.load(v_buffer + ck)
            output = tl.dot(p_value, v_value, out_dtype=tl.float32)
            tl.store(o_buffer + cq, output)
            al.sync_block_set("cube", "vector", 3)
            al.sync_block_wait("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
            has_work = tl.load(high_precision) > 0.0
    with al.scope(core_mode="vector"):
        sub = al.sub_vec_id().to(tl.int32)
        vm = sub * (block_m // 2) + tl.arange(0, block_m // 2)
        vn = tl.arange(0, block_n)
        vn_half = sub * (block_n // 2) + tl.arange(0, block_n // 2)
        vd = tl.arange(0, block_d)
        m_mask = vm < group
        d_mask = vd < d
        index_ty: tl.constexpr = tl.int64 if wide_offsets else tl.int32
        flags = tl.arange(0, triton.next_power_of_2(flag_count))
        bits = tl.load(exception_flags + flags, flags < flag_count, 0)
        q_limit = tl.where(tl.sum(bits, 0) != 0, max_q, 0)
        retry_all = tl.max(bits, 0) >= 4
        q_start = tl.load(CuQ + batch)
        q_end = tl.load(CuQ + batch + 1)
        k_start = tl.load(CuK + batch)
        k_end = tl.load(CuK + batch + 1)
        k_len = k_end - k_start
        q_len = q_end - q_start
        block_limit = tl.cdiv(k_len, sparse_block)
        for q_local in tl.range(tile, q_limit, programs):
            q_index = (q_start + q_local).to(index_ty)
            active = q_index < q_end
            if active:
                active = retry_all | _paged_pair_needs_retry(
                    Q, Selected, exception_pages, exception_flags, CuK, exception_page_offsets,
                    q_index, q_start, q_end, q_local, batch, hk, total_q,
                    hq, hkv, group, d, topk, sparse_block, flag_count,
                )
            if active:
                heads = hk * group + vm
                q_ptr = Q + q_index * hq * d + heads[:, None] * d + vd[None, :]
                q_value_vec = tl.load(q_ptr, m_mask[:, None] & d_mask[None, :], 0)
                q_local_offset = vm[:, None] * block_d + vd[None, :]
                tl.store(q_buffer + q_local_offset, q_value_vec)
                limit = k_len - q_len + q_local + 1
                rank_count = topk
                if selection_is_compact:
                    rank_count = tl.minimum(rank_count, (limit + sparse_block - 1) // sparse_block)
                for pass_idx in tl.static_range(0, 2 if inline_retry else 1):
                    scale_v = value_scale if pass_idx else 1
                    m_i = tl.full((block_m // 2,), float("-inf"), tl.float32)
                    l_i = tl.zeros((block_m // 2,), tl.float32)
                    acc = tl.zeros((block_m // 2, block_d), tl.float32)
                    for rank_start in tl.range(0, rank_count, ranks_per_tile):
                        rank = rank_start + vn // sparse_block
                        if Selected is None:
                            block = rank
                        else:
                            offset = hk.to(index_ty) * total_q * topk + q_index * topk
                            block = tl.load(Selected + offset + tl.minimum(rank, topk - 1), rank < rank_count, -1)
                        legal = (block >= 0) & (block < block_limit)
                        pos = tl.where(legal, block, 0) * sparse_block + vn % sparse_block
                        n_mask = (rank < rank_count) & legal & (pos < k_len) & (pos < limit)
                        rank_half = rank_start + vn_half // sparse_block
                        if Selected is None:
                            block_half = rank_half
                        else:
                            block_half = tl.load(
                                Selected + offset + tl.minimum(rank_half, topk - 1), rank_half < rank_count, -1,
                            )
                        legal_half = (block_half >= 0) & (block_half < block_limit)
                        pos_half = tl.where(legal_half, block_half, 0) * sparse_block + vn_half % sparse_block
                        valid_half = (rank_half < rank_count) & legal_half & (pos_half < k_len) & (pos_half < limit)
                        source_kv = (k_start.to(index_ty) + pos_half[:, None]) * hkv * d + hk * d + vd[None, :]
                        kv_mask = valid_half[:, None] & d_mask[None, :]
                        k_value_vec = tl.load(K + source_kv, kv_mask, 0)
                        v_value_vec = tl.load(V + source_kv, kv_mask, 0)
                        dest_kv = vn_half[:, None] * block_d + vd[None, :]
                        tl.store(k_buffer + dest_kv, k_value_vec)
                        tl.store(v_buffer + dest_kv, v_value_vec)
                        if sub == 0:
                            tl.store(high_precision, 1.0)
                        al.sync_block_set("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
                        al.sync_block_wait("cube", "vector", 1)
                        probabilities_ptr = vm[:, None] * block_n + vn[None, :]
                        logits = tl.load(s_buffer + probabilities_ptr) * scale
                        logits = tl.where(m_mask[:, None] & n_mask[None, :], logits, float("-inf"))
                        tile_m = tl.max(logits, axis=1)
                        new_m = tl.maximum(m_i, tile_m)
                        alpha = tl.where(new_m == float("-inf"), 0.0, tl.exp(m_i - new_m))
                        center = tl.where(new_m == float("-inf"), 0.0, new_m)
                        probs = tl.where(m_mask[:, None] & n_mask[None, :], tl.exp(logits - center[:, None]), 0.0)
                        tl.store(p_buffer + probabilities_ptr, (probs * (1.0 / scale_v)).to(Store.dtype.element_ty))
                        al.sync_block_set("vector", "cube", 2, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
                        al.sync_block_wait("cube", "vector", 3)
                        update = tl.load(o_buffer + q_local_offset)
                        acc = acc * alpha[:, None] + update
                        l_i = l_i * alpha + tl.sum(probs, axis=1)
                        m_i = new_m
                    normalized = acc / l_i[:, None]
                    if dense:
                        has_tokens = (k_len > 0) & (limit > 0)
                    else:
                        has_tokens = False
                        if tl.sum(((l_i == 0.0) & m_mask).to(tl.int32), 0) != 0:
                            r = tl.arange(0, triton.next_power_of_2(topk))
                            base = (hk.to(index_ty) * total_q + q_index) * topk
                            picked = tl.load(Selected + base + r, r < tl.minimum(rank_count, topk), -1)
                            visible = tl.minimum(k_len, limit)
                            has_tokens = tl.sum(((picked >= 0) & (picked < tl.cdiv(visible, sparse_block))).to(tl.int32), 0) != 0
                    nan_mass = (l_i.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
                    invalid = tl.where(nan_mass[:, None] | has_tokens, float("nan"), 0.0)
                    result = tl.where(l_i[:, None] > 0.0, normalized * scale_v, invalid).to(Out.dtype.element_ty)
                    if pass_idx:
                        mean_is_finite = (normalized.to(tl.int32, bitcast=True) & 0x7FFFFFFF) < 0x7F800000
                        result_bits = result.to(tl.int16, bitcast=True)
                        overflow = mean_is_finite & ((result_bits & 0x7FFF) == 0x7F80)
                        result = (result_bits - overflow.to(tl.int16)).to(tl.bfloat16, bitcast=True)
                    dst = Out + q_index * hq * d + heads[:, None] * d + vd[None, :]
                    output_mask = m_mask[:, None] & d_mask[None, :]
                    if pass_idx:
                        previous = tl.load(dst, output_mask, 0.0)
                        finite = (previous.to(tl.int16, bitcast=True) & 0x7FFF) < 0x7F80
                        result = tl.where(finite, previous, result)
                    tl.store(dst, result, mask=output_mask)
        if sub == 0:
            tl.store(high_precision, 0.0)
        al.sync_block_set("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
