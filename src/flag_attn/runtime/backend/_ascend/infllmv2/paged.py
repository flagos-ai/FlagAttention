# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Device-side page routing for packed inference and exact causal tail masking."""

import threading
from functools import lru_cache

import torch
import torch_npu
import triton
import triton.language as tl

from .forward import _check_key_tile, sparse_attention_forward
from .kernels import _unsafe_for_paged


@triton.jit
def _sequence_for_position(Offsets, position, BATCH: tl.constexpr):
    batch = 0
    if BATCH > 1:
        lower, upper = 0, BATCH
        for _ in tl.static_range(0, BATCH.bit_length()):
            middle = lower + (upper - lower) // 2
            boundary = tl.load(Offsets + tl.minimum(middle + 1, BATCH))
            active = lower < upper
            after = position >= boundary
            lower = tl.where(active & after, middle + 1, lower)
            upper = tl.where(active & ~after, middle, upper)
        batch = lower
    return batch


@triton.jit
def page_offsets_kernel(CuK, PageOffsets, BATCH: tl.constexpr, BB: tl.constexpr, HKV: tl.constexpr, BS: tl.constexpr):
    batch = tl.arange(0, BB)
    start = tl.load(CuK + batch, batch < BATCH, 0)
    end = tl.load(CuK + batch + 1, batch < BATCH, 0)
    counts = tl.cdiv(end - start, BS) * HKV
    tl.store(PageOffsets + batch + 1, tl.cumsum(counts, 0), batch < BATCH)
    tl.store(PageOffsets, 0)


@triton.jit
def _load_kv_page(K, V, CuK, PageOffsets, task, n, d, HKV: tl.constexpr, D: tl.constexpr,
                  TOTAL_PAGES: tl.constexpr, BATCH: tl.constexpr, BS: tl.constexpr):
    if BATCH == 1:
        start = 0
        end = tl.load(CuK + 1)
        blocks: tl.constexpr = (TOTAL_PAGES - 1) // HKV
        hk, block = task // blocks, task % blocks
    else:
        batch = _sequence_for_position(PageOffsets, task, BATCH)
        start, end = tl.load(CuK + batch), tl.load(CuK + batch + 1)
        blocks = tl.cdiv(end - start, BS)
        within_batch = task - tl.load(PageOffsets + batch)
        hk, block = within_batch // blocks, within_batch % blocks
    pos = block * BS + n
    valid = pos < end - start
    safe = tl.where(valid, pos, 0)
    addr = (start.to(tl.int64) + safe[:, None]) * HKV * D + hk * D + d[None, :]
    kval = tl.load(K + addr, valid[:, None], other=0.0)
    vval = tl.load(V + addr, valid[:, None], other=0.0)
    return kval, vval


@triton.jit
def pack_kv_pages_kernel(
    Q,
    K,
    V,
    CuK,
    SafeQ,
    PK,
    PV,
    PageOffsets,
    Flags,
    FirstUnsafe,
    NQ,
    HKV: tl.constexpr,
    D: tl.constexpr,
    TOTAL_PAGES: tl.constexpr,
    BATCH: tl.constexpr,
    BS: tl.constexpr,
    LK=None,
    LV=None,
    LOCAL: tl.constexpr = False,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    n, d = tl.arange(0, BS), tl.arange(0, D)
    blocks = TOTAL_PAGES - 1
    local_blocks: tl.constexpr = (TOTAL_PAGES - 1) // HKV
    real_blocks = blocks if PageOffsets is None else tl.load(PageOffsets + BATCH)
    qsize: tl.constexpr = BS * D
    lanes = tl.arange(0, qsize)
    bad_q = tl.full((qsize,), False, tl.int1)
    for tile in tl.range(pid, tl.cdiv(NQ, qsize), programs):
        pos = tile.to(tl.int64) * qsize + lanes
        value = tl.load(Q + pos, pos < NQ, 0.0)
        unsafe = _unsafe_for_paged(value)
        bad_q = bad_q | unsafe
        tl.store(SafeQ + pos, tl.where(unsafe, 0.0, value), pos < NQ)
    bad_kv = tl.full((BS, D), False, tl.int1)
    for task in tl.range(pid, blocks + 1, programs):
        if task < real_blocks:
            kval, vval = _load_kv_page(K, V, CuK, PageOffsets, task, n, d, HKV, D, TOTAL_PAGES, BATCH, BS)
        else:
            kval = tl.full((BS, D), 0, K.dtype.element_ty)
            vval = tl.full((BS, D), 0, V.dtype.element_ty)
        unsafe_k = _unsafe_for_paged(kval)
        unsafe_v = _unsafe_for_paged(vval)
        bad_kv = bad_kv | unsafe_k | unsafe_v
        kval = tl.where(unsafe_k, 0.0, kval)
        vval = tl.where(unsafe_v, 0.0, vval)
        dest = (task.to(tl.int64) * BS + n[:, None]) * D + d[None, :]
        tl.store(PK + dest, kval)
        tl.store(PV + dest, vval)
        if LOCAL:  # noqa: SIM102 - specialize away optional pointers before runtime conditions
            if task < real_blocks:
                lhk, lblock = task // local_blocks, task % local_blocks
                local_dest = ((lblock * BS + n[:, None]) * HKV + lhk) * D + d[None, :]
                tl.store(LK + local_dest, kval)
                tl.store(LV + local_dest, vval)
    if LOCAL:  # noqa: SIM102 - LK and LV are absent in the generic specialization
        if pid == 0:
            zero = tl.zeros((BS, D), LK.dtype.element_ty)
            for lhk in tl.static_range(0, HKV):
                local_dest = (((local_blocks * BS + n[:, None]) * HKV + lhk) * D) + d[None, :]
                tl.store(LK + local_dest, zero)
                tl.store(LV + local_dest, zero)
    kv_exception = tl.sum(tl.sum(bad_kv.to(tl.int32), 1), 0) != 0
    # Each page is owned by task % programs in both passes. A set KV flag
    # guarantees initialized token positions for every page that program owns.
    if kv_exception:
        for task in tl.range(pid, real_blocks, programs):
            kval, vval = _load_kv_page(K, V, CuK, PageOffsets, task, n, d, HKV, D, TOTAL_PAGES, BATCH, BS)
            unsafe = _unsafe_for_paged(kval) | _unsafe_for_paged(vval)
            token_unsafe = tl.max(unsafe.to(tl.int32), 1) != 0
            first = tl.min(tl.where(token_unsafe, n, BS), 0)
            tl.store(FirstUnsafe + task, first)
    query_exception = tl.sum(bad_q.to(tl.int32), 0) != 0
    tl.store(Flags + pid, query_exception.to(tl.int32) | (kv_exception.to(tl.int32) << 1))


# Split-path packer. Pages are block-major (block * HKV + h), followed by
# SENTINEL zero pages. The grid size divides `blocks`, so the retry path's
# head-major page index still selects the packing program for each page.
@triton.jit
def _split_pack_kernel(
    Q,
    K,
    V,
    PK,
    PV,
    Flags,
    FirstUnsafe,
    QFlags,
    NQ,
    HKV: tl.constexpr,
    D: tl.constexpr,
    TOTAL_PAGES: tl.constexpr,
    BS: tl.constexpr,
    SENTINEL: tl.constexpr,
    QBLOCK: tl.constexpr,
    QFLAG_COUNT: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    n, d = tl.arange(0, BS), tl.arange(0, D)
    nvalid: tl.constexpr = TOTAL_PAGES - SENTINEL
    blocks: tl.constexpr = nvalid // HKV
    lanes = tl.arange(0, QBLOCK)
    bad_q = tl.full((QBLOCK,), False, tl.int1)
    q_tiles = tl.cdiv(NQ, QBLOCK)
    if QFlags is not None:
        i = tl.arange(0, triton.next_power_of_2(QFLAG_COUNT))
        q_bad = tl.max(tl.load(QFlags + i, i < QFLAG_COUNT, 0), 0) != 0
        q_tiles = tl.where(q_bad, q_tiles, 0)
    for tile in tl.range(pid, q_tiles, programs):
        pos = tile.to(tl.int64) * QBLOCK + lanes
        value = tl.load(Q + pos, pos < NQ, 0.0)
        bad_q = bad_q | _unsafe_for_paged(value)
    bad_kv = tl.full((BS, D), False, tl.int1)
    for block in tl.range(pid, blocks, programs):
        for h in tl.static_range(0, HKV):
            pos = block * BS + n
            addr = (pos[:, None] * HKV + h) * D + d[None, :]
            kval = tl.load(K + addr)
            vval = tl.load(V + addr)
            unsafe_k = _unsafe_for_paged(kval)
            unsafe_v = _unsafe_for_paged(vval)
            bad_kv = bad_kv | unsafe_k | unsafe_v
            kval = tl.where(unsafe_k, 0.0, kval)
            vval = tl.where(unsafe_v, 0.0, vval)
            page = block * HKV + h
            dest = (page.to(tl.int64) * BS + n[:, None]) * D + d[None, :]
            tl.store(PK + dest, kval)
            tl.store(PV + dest, vval)
    if pid == 0:
        zero = tl.zeros((BS, D), PK.dtype.element_ty)
        for s in tl.static_range(0, SENTINEL):
            dest = ((nvalid + s) * BS + n[:, None].to(tl.int64)) * D + d[None, :]
            tl.store(PK + dest, zero)
            tl.store(PV + dest, zero)
    kv_exception = tl.sum(tl.sum(bad_kv.to(tl.int32), 1), 0) != 0
    if kv_exception:
        for block in tl.range(pid, blocks, programs):
            for h in tl.static_range(0, HKV):
                pos = block * BS + n
                addr = (pos[:, None] * HKV + h) * D + d[None, :]
                kval = tl.load(K + addr)
                vval = tl.load(V + addr)
                unsafe = _unsafe_for_paged(kval) | _unsafe_for_paged(vval)
                token_unsafe = tl.max(unsafe.to(tl.int32), 1) != 0
                first = tl.min(tl.where(token_unsafe, n, BS), 0)
                tl.store(FirstUnsafe + h * blocks + block, first)
    query_exception = tl.sum(bad_q.to(tl.int32), 0) != 0
    tl.store(Flags + pid, query_exception.to(tl.int32) | (kv_exception.to(tl.int32) << 1))


@triton.jit
def page_table_kernel(
    Selected,
    CuQ,
    CuK,
    PageOffsets,
    Table,
    Mask,
    TOTAL_Q: tl.constexpr,
    ROWS: tl.constexpr,
    OFFSET,
    HKV: tl.constexpr,
    TOPK: tl.constexpr,
    BS: tl.constexpr,
    TOTAL_PAGES: tl.constexpr,
    BATCH: tl.constexpr,
):
    rank, n = tl.arange(0, TOPK), tl.arange(0, BS)
    sentinel = TOTAL_PAGES - 1
    pairs: tl.constexpr = ROWS * HKV
    rows_per_program = tl.cdiv(pairs, tl.num_programs(0))
    begin = tl.program_id(0) * rows_per_program
    for pair in tl.range(begin, tl.minimum(begin + rows_per_program, pairs)):
        hk = pair % HKV
        qi = OFFSET + pair // HKV
        query_valid = qi < tl.load(CuQ + BATCH)
        batch = _sequence_for_position(CuQ, tl.where(query_valid, qi, 0), BATCH)
        batch = tl.minimum(batch, BATCH - 1)
        qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
        ks, ke = tl.load(CuK + batch), tl.load(CuK + batch + 1)
        k_len = ke - ks
        if BATCH == 1:
            page_base = hk * ((TOTAL_PAGES - 1) // HKV)
        else:
            page_base = tl.load(PageOffsets + batch) + hk * tl.cdiv(k_len, BS)
        visible = tl.minimum(k_len, ke - ks - (qe - qs) + qi - qs + 1)
        n_visible = tl.cdiv(visible, BS)
        n_pages = tl.cdiv(k_len, BS)
        selected = rank
        page_ok = query_valid & (rank < n_visible)
        if Selected is not None:
            selected = tl.load(Selected + (hk.to(tl.int64) * TOTAL_Q + qi) * TOPK + rank, query_valid, -1)
            page_ok = page_ok & (selected >= 0)
        page_ok = page_ok & (selected < n_visible) & (selected < n_pages)
        # Keep only real visible tokens in selected pages. A partially visible
        # boundary page stays mapped to its real physical page and is masked
        # exactly here, so CANN handles the complete selected set in one call.
        keep = page_ok[:, None] & (selected[:, None] * BS + n[None, :] < visible)
        page = tl.where(page_ok, page_base + selected, sentinel)
        table_row = pair.to(tl.int64) * TOPK
        tl.store(Table + table_row + rank, page)
        tl.store(Mask + (table_row + rank[:, None]) * BS + n[None, :], ~keep)


@triton.jit
def _chunk_pack_pages_and_table_kernel(
    Q,
    K,
    V,
    SafeQ,
    PK,
    PV,
    Flags,
    FirstUnsafe,
    Selected,
    Table,
    TOTAL_Q,
    TOTAL_K,
    NQ,
    HKV: tl.constexpr,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    BS: tl.constexpr,
):
    """Pack sanitized KV pages and build the compact chunk page table.

    Single-sequence short chunk geometry: pages are head-major and selected
    block IDs are checked to be increasing and to end at the causal boundary
    page. A mismatching row uses the sentinel page and requests a native retry.
    """
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    n, d = tl.arange(0, BS), tl.arange(0, D)
    blocks = TOTAL_K // BS
    sentinel = blocks * HKV
    qsize: tl.constexpr = BS * D
    lanes = tl.arange(0, qsize)
    bad_q = tl.full((qsize,), False, tl.int1)
    for tile in tl.range(pid, tl.cdiv(NQ, qsize), programs):
        pos = tile.to(tl.int64) * qsize + lanes
        value = tl.load(Q + pos, pos < NQ, 0.0)
        unsafe = _unsafe_for_paged(value)
        bad_q = bad_q | unsafe
        tl.store(SafeQ + pos, tl.where(unsafe, 0.0, value), pos < NQ)
    bad_kv = tl.full((BS, D), False, tl.int1)
    for task in tl.range(pid, sentinel + 1, programs):
        if task < sentinel:
            hk = task // blocks
            block = task - hk * blocks
            pos = block * BS + n
            addr = (pos[:, None].to(tl.int64) * HKV + hk) * D + d[None, :]
            kval = tl.load(K + addr)
            vval = tl.load(V + addr)
        else:
            kval = tl.full((BS, D), 0, K.dtype.element_ty)
            vval = tl.full((BS, D), 0, V.dtype.element_ty)
        unsafe_k = _unsafe_for_paged(kval)
        unsafe_v = _unsafe_for_paged(vval)
        bad_kv = bad_kv | unsafe_k | unsafe_v
        kval = tl.where(unsafe_k, 0.0, kval)
        vval = tl.where(unsafe_v, 0.0, vval)
        dest = (task.to(tl.int64) * BS + n[:, None]) * D + d[None, :]
        tl.store(PK + dest, kval)
        tl.store(PV + dest, vval)
    kv_exception = tl.sum(tl.sum(bad_kv.to(tl.int32), 1), 0) != 0
    if kv_exception:
        for task in tl.range(pid, sentinel, programs):
            hk = task // blocks
            block = task - hk * blocks
            pos = block * BS + n
            addr = (pos[:, None].to(tl.int64) * HKV + hk) * D + d[None, :]
            kval = tl.load(K + addr)
            vval = tl.load(V + addr)
            unsafe = _unsafe_for_paged(kval) | _unsafe_for_paged(vval)
            token_unsafe = tl.max(unsafe.to(tl.int32), 1) != 0
            first = tl.min(tl.where(token_unsafe, n, BS), 0)
            tl.store(FirstUnsafe + hk * blocks + block, first)
    rank = tl.arange(0, TOPK)
    mismatch = tl.full((), False, tl.int1)
    for pair in tl.range(pid, TOTAL_Q * HKV, programs):
        qi = pair // HKV
        hk = pair - qi * HKV
        source = (hk.to(tl.int64) * TOTAL_Q + qi) * TOPK
        selected = tl.load(Selected + source + rank)
        next_page = tl.load(Selected + source + rank + 1, rank + 1 < TOPK, 0)
        last_visible = (TOTAL_K - TOTAL_Q + qi) // BS
        valid = (selected >= 0) & tl.where(rank + 1 < TOPK, selected < next_page, selected == last_visible)
        valid_row = tl.min(valid.to(tl.int32), 0) != 0
        page = tl.where(valid_row, hk * blocks + selected, sentinel)
        tl.store(Table + pair.to(tl.int64) * TOPK + rank, page)
        mismatch = mismatch | (valid_row == 0)
    query_exception = tl.sum(bad_q.to(tl.int32), 0) != 0
    flags = tl.where(query_exception, 1, 0) | tl.where(kv_exception, 2, 0) | tl.where(mismatch, 4, 0)
    tl.store(Flags + pid, flags)


@triton.jit
def _split_global_table_kernel(
    Selected,
    Table,
    Flags,
    TOTAL: tl.constexpr,
    TAIL: tl.constexpr,
    BLOCKS: tl.constexpr,
    HKV: tl.constexpr,
    GW: tl.constexpr,
    PAD: tl.constexpr,
    BR: tl.constexpr,
    BS: tl.constexpr,
    TOPK: tl.constexpr,
    OUTW: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    r = tl.arange(0, BR)
    g = tl.arange(0, PAD)
    sentinel = BLOCKS * HKV
    mismatch = tl.full((BR,), False, tl.int1)
    for tile in tl.range(pid, tl.cdiv(TAIL, BR), programs):
        tok = tile * BR + r
        valid_row = tok < TAIL
        qi = TOPK * BS + tok
        block = qi // BS
        local_start = block - (TOPK - GW - 2)
        for hk in tl.static_range(0, HKV):
            row = (hk * TOTAL + qi) * TOPK
            # IDs are sorted, distinct and causal. With a full selection, a
            # zero first ID and rank 31 == block - 32 prove the entire suffix.
            # Extra +inf scores can displace forced IDs. Retry those selections
            # natively instead of imposing a different window on the caller.
            first = tl.load(Selected + row, valid_row, 0)
            suffix = tl.load(Selected + row + 1 + GW, valid_row, 0)
            mismatch |= valid_row & ((first != 0) | (suffix != local_start))
            take = valid_row[:, None] & (g[None, :] < GW)
            base = row[:, None] + 1 + g[None, :]
            selected = tl.load(Selected + base, take, -1)
            page = selected * HKV + hk
            legal = (selected > 0) & (selected < local_start[:, None])
            page = tl.where(take & legal, page, sentinel)
            root = tok * HKV + hk
            tl.store(Table + root[:, None] * OUTW + g[None, :], page, valid_row[:, None] & (g[None, :] < GW))
    # Packing and table generation use the same grid on the same stream.
    if tl.max(mismatch.to(tl.int32), 0) != 0:
        tl.store(Flags + pid, tl.load(Flags + pid) | 4)


@triton.jit
def _split_merge_kernel(
    OutLocal,
    LseLocal,
    OutGlobal,
    LseGlobal,
    OFFSET,
    ROWS,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BS: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    GD: tl.constexpr = G * D
    BLOCK: tl.constexpr = BR * GD
    lanes = tl.arange(0, BLOCK)
    rows = tl.arange(0, BR)
    heads = tl.arange(0, G)
    local_base = OFFSET * HKV * GD
    for tile in tl.range(pid, ROWS * HKV // BR, programs):
        seg_base = tile * BR
        ol = tl.load(OutLocal + local_base + seg_base * GD + lanes).to(tl.float32)
        og = tl.load(OutGlobal + seg_base * GD + lanes).to(tl.float32)
        seg = seg_base + rows
        hk = seg % HKV
        tok = OFFSET + seg // HKV
        local_lse_head = ((tok // BS) * HKV + hk)[:, None] * G + heads[None, :]
        global_head = seg[:, None] * G + heads[None, :]
        ll = tl.load(
            LseLocal + local_lse_head * BS + (tok % BS)[:, None],
        ).to(tl.float32)
        lg = tl.load(LseGlobal + global_head).to(tl.float32)
        m = tl.maximum(ll, lg)
        wl, wg = tl.exp(ll - m), tl.exp(lg - m)
        olr = tl.reshape(ol, [BR, G, D])
        ogr = tl.reshape(og, [BR, G, D])
        o = (olr * wl[:, :, None] + ogr * wg[:, :, None]) / (wl + wg)[:, :, None]
        tl.store(
            OutLocal + local_base + seg_base * GD + lanes,
            tl.reshape(o, [BLOCK]).to(OutLocal.dtype.element_ty),
        )


# All visible pages fit until block 64. Beyond that point, the sorted
# selection consists of block zero, 30 global pages and [b - 32, b].
_SPLIT_TOPK = 64
_SPLIT_LOCAL_WIDTH = 1 + 33
_SPLIT_GLOBAL_WIDTH = _SPLIT_TOPK - _SPLIT_LOCAL_WIDTH
# Larger global tiles cut FIA/merge launches while limiting each global
# output tile's L2 footprint before the following merge.
_SPLIT_TILE_Q = 16384


@lru_cache(maxsize=16)
def _split_local_table_for_stream(device, blocks, stream):
    # Immutable and consumed only on this stream; callers hold a strong
    # reference across launch even if another thread evicts it.
    block = torch.arange(blocks, dtype=torch.int32, device=device)[:, None]
    slot = torch.arange(_SPLIT_TOPK, dtype=torch.int32, device=device)[None, :]
    prefix = torch.where(slot <= block, slot, blocks)
    window = torch.where(slot == 0, 0, block - (_SPLIT_LOCAL_WIDTH - 1) + slot)
    window = torch.where(slot < _SPLIT_LOCAL_WIDTH, window, blocks)
    return torch.where(block < _SPLIT_TOPK, prefix, window)


def _split_local_table(device, blocks):
    return _split_local_table_for_stream(device, blocks, torch.npu.current_stream(device))


def _split_local_stage(q, k, v, scale, q_flags=None):
    """Run the shape-only local paged pass and return its owned buffers."""
    total, hq, d = q.shape
    hkv = k.shape[1]
    device = q.device
    block_size = 64
    blocks = total // block_size
    pages = (blocks + 1) * hkv
    cores = triton.runtime.driver.active.utils.get_aivector_core_num()
    table = _split_local_table(device, blocks)
    causal_mask = _dense_causal_mask(device)
    local_lengths = [i * block_size for i in range(1, _SPLIT_TOPK + 1)]
    local_lengths.extend([_SPLIT_LOCAL_WIDTH * block_size] * (blocks - _SPLIT_TOPK))
    pk = torch.empty((pages, block_size, d), device=device, dtype=q.dtype)
    pv = torch.empty_like(pk)
    # Retry maps head-major pages modulo the flag count back to the packer
    # program, so the grid must divide the block count.
    programs = max(i for i in range(min(cores, blocks), 0, -1) if blocks % i == 0)
    flags = torch.empty(programs, dtype=torch.int32, device=device)
    first_unsafe = torch.empty(blocks * hkv, dtype=torch.int32, device=device)
    qflag_count = 0 if q_flags is None else q_flags.numel()
    _split_pack_kernel[(programs,)](
        q, k, v, pk, pv, flags, first_unsafe, q_flags, q.numel(),
        HKV=hkv, D=d, TOTAL_PAGES=pages, BS=block_size,
        SENTINEL=hkv, QBLOCK=8192, QFLAG_COUNT=qflag_count, num_warps=4,
    )
    out_local, lse_local = torch_npu.npu_fused_infer_attention_score(
        q.view(blocks, block_size, hq, d),
        pk.view(blocks + 1, hkv, block_size, d), pv.view(blocks + 1, hkv, block_size, d),
        num_heads=hq, num_key_value_heads=hkv,
        input_layout="BSND", block_table=table, block_size=block_size,
        actual_seq_lengths_kv=local_lengths, atten_mask=causal_mask,
        scale=scale, sparse_mode=3, inner_precise=0, softmax_lse_flag=True,
    )
    return pk, pv, flags, first_unsafe, out_local, lse_local, table, causal_mask


def _split_finish_paged(q, k, v, selected, cuq, cuk, max_q, scale, local):
    total, hq, d = q.shape
    hkv, g = k.shape[1], hq // k.shape[1]
    device = q.device
    block_size = 64
    blocks = total // block_size
    cores = triton.runtime.driver.active.utils.get_aivector_core_num()
    prefix = _SPLIT_TOPK * block_size
    pk, pv, flags, first_unsafe, out_local, lse_local, _table, _causal_mask = local
    rows = (total - prefix) * hkv
    global_table = torch.empty((rows, _SPLIT_GLOBAL_WIDTH), device=device, dtype=torch.int32)
    _split_global_table_kernel[(flags.numel(),)](
        selected, global_table, flags,
        TOTAL=total, TAIL=total - prefix, BLOCKS=blocks, HKV=hkv,
        GW=_SPLIT_GLOBAL_WIDTH, PAD=32, BR=128, BS=block_size,
        TOPK=_SPLIT_TOPK, OUTW=_SPLIT_GLOBAL_WIDTH, num_warps=4,
    )
    # No global call or LSE merge for the causal identity prefix. Every
    # remaining pair has exactly the same number of complete global pages.
    q_rows = q[prefix:].view(rows, 1, g * d)
    out = out_local.contiguous().view_as(q)
    for offset in range(prefix, total, _SPLIT_TILE_Q):
        tile_rows = min(_SPLIT_TILE_Q, total - offset)
        r0, r1 = (offset - prefix) * hkv, (offset - prefix + tile_rows) * hkv
        global_out, global_lse = torch_npu.npu_fused_infer_attention_score(
            q_rows[r0:r1], pk, pv, num_heads=g, num_key_value_heads=1,
            input_layout="BSH", block_table=global_table[r0:r1], block_size=block_size,
            actual_seq_lengths_kv=[_SPLIT_GLOBAL_WIDTH * block_size],
            scale=scale, sparse_mode=0, inner_precise=0, softmax_lse_flag=True,
        )
        merge_br = 16 if d <= 64 else 8
        if (tile_rows * hkv) % merge_br:
            merge_br = 1
        _split_merge_kernel[(cores,)](
            out, lse_local, global_out, global_lse,
            offset, tile_rows,
            HKV=hkv, G=g, D=d, BS=block_size, BR=merge_br,
            num_warps=4,
        )
    return sparse_attention_forward(
        q, k, v, selected, cuq, cuk, max_q, block_size, scale,
        store_lse=False, dense=False, dense_blocks=None, out=out, exception_flags=flags,
        exception_pages=first_unsafe, exception_page_offsets=None,
        selection_is_compact=True, _validated=True,
    )[0]


def _split_paged_inference(q, k, v, selected, cuq, cuk, max_q, scale, q_flags=None, local=None):
    if local is None:
        local = _split_local_stage(q, k, v, scale, q_flags=q_flags)
    return _split_finish_paged(q, k, v, selected, cuq, cuk, max_q, scale, local)


@lru_cache(maxsize=8)
def _aiv_core_count(device_index):
    return triton.runtime.driver.active.utils.get_aivector_core_num()


@lru_cache(maxsize=32)
def _chunk_kv_lengths(total, hkv, max_k, block_size, topk):
    tokens = topk * block_size
    base_length = tokens - block_size
    q_offset = max_k - total
    return [base_length + ((q_offset + qi) % block_size) + 1 for qi in range(total) for _ in range(hkv)]


def paged_inference_chunk(q, k, v, selected, total_q, max_k, softmax_scale):
    """Compact single-sequence chunk route with host-gated exact retry.

    Geometry is validated by the caller: one exact bf16 sequence, block size
    64, topk 64, GQA 16, D 64/128, aligned lengths, default forced window.
    """
    total, hq, d = q.shape
    hkv, g = k.shape[1], hq // k.shape[1]
    block_size, topk = 64, 64
    scale = d ** -0.5 if softmax_scale is None else softmax_scale
    blocks = max_k // block_size
    sentinel = blocks * hkv
    pages = sentinel + 1
    cores = _aiv_core_count(q.device.index)
    programs = min(cores, pages)
    pkv = torch.empty((2, pages, block_size, d), device=q.device, dtype=q.dtype)
    pk, pv = pkv[0], pkv[1]
    safe_q = torch.empty_like(q)
    pairs = total * hkv
    table_offset = (programs + sentinel + 7) & ~7
    scratch = torch.empty((table_offset + pairs * topk,), device=q.device, dtype=torch.int32)
    flags = scratch[:programs]
    first_unsafe = scratch[programs:table_offset]
    table = scratch[table_offset:].view(pairs, topk)
    host_flags = torch.empty((programs,), dtype=torch.int32, pin_memory=True)
    ready = torch.npu.Event()
    _chunk_pack_pages_and_table_kernel[(programs,)](
        q, k, v, safe_q, pk, pv, flags, first_unsafe, selected, table,
        total, max_k, q.numel(),
        HKV=hkv, D=d, TOPK=topk, BS=block_size, num_warps=4,
    )
    host_flags.copy_(flags, non_blocking=True)
    ready.record()
    kv_lengths = _chunk_kv_lengths(total, hkv, max_k, block_size, topk)
    result = torch_npu.npu_fused_infer_attention_score(
        safe_q.view(pairs, 1, g * d),
        pk,
        pv,
        num_heads=g,
        num_key_value_heads=1,
        input_layout="BSH",
        block_table=table,
        block_size=block_size,
        actual_seq_lengths_kv=kv_lengths,
        scale=scale,
        sparse_mode=0,
        inner_precise=0,
        softmax_lse_flag=False,
    )
    result = result[0] if isinstance(result, (tuple, list)) else result
    out = result.contiguous().view(total, hq, d)
    spins = 0
    while not ready.query():
        spins += 1
        if spins > 1_000_000:
            ready.synchronize()
            break
    if any(host_flags.tolist()):
        safe_q_meta = torch.tensor([0, total], dtype=torch.int32, device=q.device)
        safe_k_meta = torch.tensor([0, max_k], dtype=torch.int32, device=q.device)
        return sparse_attention_forward(
            q, k, v, selected, safe_q_meta, safe_k_meta, total, block_size, scale,
            store_lse=False, dense=False, dense_blocks=None, out=out,
            exception_flags=flags, exception_pages=first_unsafe, exception_page_offsets=None,
            selection_is_compact=True, _validated=True,
        )[0]
    return out


def paged_inference(
    q, k, v, selected, cuq, cuk, max_q, softmax_scale, *, dense_blocks=None, split=False, q_flags=None,
    _local=None,
):
    """Run CANN paged attention with exact masked partial pages.

    Sparse selection must contain distinct increasing visible IDs with
    trailing -1 padding. Dense inference generates its identity selection.
    """
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        # The CANN page path writes raw kernel outputs and therefore has no
        # autograd edge. Training is routed to the native path before this
        # point; direct training calls must fail rather than silently detach.
        raise ValueError("Ascend InfLLM-V2 paged inference does not support gradients")
    total, hq, d = q.shape
    hkv = k.shape[1]
    g = hq // hkv
    block_size, tile_q = 64, 1024
    _check_key_tile(block_size, d)
    dense = dense_blocks is not None
    topk = max(16, triton.next_power_of_2(dense_blocks)) if dense else selected.shape[-1]
    scale = d**-0.5 if softmax_scale is None else softmax_scale
    if not -1.0 <= scale <= 1.0:
        return sparse_attention_forward(
            q, k, v, selected, cuq, cuk, max_q, block_size, scale, store_lse=False,
            dense=dense, dense_blocks=dense_blocks, selection_is_compact=True, _validated=True,
        )[0]
    if split:
        return _split_paged_inference(q, k, v, selected, cuq, cuk, max_q, scale, q_flags=q_flags, local=_local)
    cores = triton.runtime.driver.active.utils.get_aivector_core_num()
    batch = cuq.numel() - 1
    # Rounding up each sequence can add at most batch - 1 pages.
    blocks = min(k.shape[0], triton.cdiv(k.shape[0], block_size) + batch - 1)
    pages = 1 + blocks * hkv
    if pages > 2**31 - 1 or pages * block_size * d > 2**31 - 1:
        raise ValueError("page table exceeds int32 indexing")
    # The compact page prefix stays on-device. Materializing a host list as
    # an NPU tensor here would synchronize the selection and compression work.
    page_offsets = None
    if batch > 1:
        page_offsets = torch.empty_like(cuk)
        page_offsets_kernel[(1,)](
            cuk, page_offsets, BATCH=batch, BB=triton.next_power_of_2(batch), HKV=hkv, BS=block_size,
            num_warps=4,
        )
    tokens = topk * block_size
    capacity = min(tile_q, total) * hkv
    # BSH uses a flat GQA head dimension and a [page, token, D] KV cache.
    # Every pair has Q length one and KV head count one, so the views
    # preserve the existing token order without a transpose or a copy.
    pk = torch.empty((pages, block_size, d), device=q.device, dtype=q.dtype)
    pv = torch.empty_like(pk)
    safe_q = torch.empty_like(q)
    flags = torch.empty(min(cores, pages), dtype=torch.int32, device=q.device)
    first_unsafe = torch.empty(pages - 1, dtype=torch.int32, device=q.device)
    pack_kv_pages_kernel[(flags.numel(),)](
        q, k, v, cuk, safe_q, pk, pv, page_offsets, flags, first_unsafe, q.numel(),
        HKV=hkv, D=d, TOTAL_PAGES=pages, BATCH=batch, BS=block_size, num_warps=4,
    )
    out = None
    table = torch.empty((capacity, topk), device=q.device, dtype=torch.int32)
    mask = torch.empty((capacity, tokens), device=q.device, dtype=torch.bool)
    for offset in range(0, total, tile_q):
        rows = min(tile_q, total - offset)
        pairs = rows * hkv
        page_table_kernel[(min(cores, pairs),)](
            selected,
            cuq,
            cuk,
            page_offsets,
            table,
            mask,
            TOTAL_Q=total,
            ROWS=rows,
            OFFSET=offset,
            HKV=hkv,
            TOPK=topk,
            BS=block_size,
            TOTAL_PAGES=pages,
            BATCH=batch,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
        # Keep the logical KV extent within the table width. For one packed
        # sequence it tracks the last query in the tile and includes its
        # partial boundary page; batched/ragged inputs use the uniform bound.
        page_tokens = tokens
        if batch == 1:
            visible = k.shape[0] - total + offset + rows
            covered = triton.cdiv(max(visible, 0), block_size) * block_size
            page_tokens = min(tokens, max(block_size, covered))
        result = torch_npu.npu_fused_infer_attention_score(
            safe_q[offset : offset + rows].view(pairs, 1, g * d),
            pk,
            pv,
            num_heads=g,
            num_key_value_heads=1,
            input_layout="BSH",
            block_table=table[:pairs],
            block_size=block_size,
            actual_seq_lengths_kv=[page_tokens] * pairs,
            atten_mask=mask[:pairs, None, None, :],
            scale=scale,
            sparse_mode=0,
            inner_precise=0,
            softmax_lse_flag=False,
        )
        result = result[0] if isinstance(result, (tuple, list)) else result
        result = result.contiguous().view(rows, hq, d)
        if total == rows and offset == 0:
            out = result
        else:
            if out is None:
                out = torch.empty_like(q)
            out[offset : offset + rows].copy_(result)
    # CANN consumed sanitized inputs. Replace its result only when the
    # original inputs require native softmax semantics, on the same stream.
    return sparse_attention_forward(
        q, k, v, selected, cuq, cuk, max_q, block_size, scale,
        store_lse=False, dense=dense, dense_blocks=dense_blocks, out=out, exception_flags=flags,
        exception_pages=first_unsafe, exception_page_offsets=page_offsets,
        selection_is_compact=True, _validated=True,
    )[0]


@lru_cache(maxsize=16)
def _causal_mask_for_stream(device, stream):
    # Immutable, allocated and consumed only on this stream. Callers hold
    # a strong reference across launch even if another thread evicts it.
    return torch.ones((2048, 2048), device=device, dtype=torch.bool).triu(1)


_RAW_STREAM = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
_STREAM_CACHE = {}
_STREAM_CACHE_LOCK = threading.Lock()
_DENSE_FLAGS_LOCAL = threading.local()


def _stream_ptr(device):
    if _RAW_STREAM is not None and device.index is not None:
        return _RAW_STREAM(device.index)
    return torch.npu.current_stream(device).npu_stream


def _current_stream_cached(device):
    key = (device, _stream_ptr(device))
    stream = _STREAM_CACHE.get(key)
    if stream is None:
        stream = torch.npu.current_stream(device)
        with _STREAM_CACHE_LOCK:
            if len(_STREAM_CACHE) >= 32:
                _STREAM_CACHE.clear()
            _STREAM_CACHE[key] = stream
    return stream


def _dense_causal_mask(device):
    if torch.is_inference_mode_enabled():
        return torch.ones((2048, 2048), device=device, dtype=torch.bool).triu(1)
    return _causal_mask_for_stream(device, _current_stream_cached(device))


def _dense_flags(device, programs):
    if torch.is_inference_mode_enabled():
        return torch.empty((programs + 1,), device=device, dtype=torch.int32)
    flags = getattr(_DENSE_FLAGS_LOCAL, "flags", None)
    if flags is None or flags.device != device or flags.numel() != programs + 1:
        flags = torch.empty((programs + 1,), device=device, dtype=torch.int32)
        _DENSE_FLAGS_LOCAL.flags = flags
    return flags


def _dense_host_flags(programs):
    if torch.is_inference_mode_enabled():
        return torch.empty((programs + 1,), dtype=torch.int32, pin_memory=True)
    host = getattr(_DENSE_FLAGS_LOCAL, "host_flags", None)
    if host is None or host.numel() != programs + 1:
        host = torch.empty((programs + 1,), dtype=torch.int32, pin_memory=True)
        _DENSE_FLAGS_LOCAL.host_flags = host
    return host


@triton.jit
def _dense_nonfinite_kernel(
    Q, K, V, Flags, NQ, NK, NV, B: tl.constexpr, CuQ=None, CuK=None, QLEN=0, KLEN=0,
):
    pid, programs = tl.program_id(0), tl.num_programs(0)
    lane = tl.arange(0, B)
    bad = tl.full((B,), False, tl.int1)
    max_n = tl.maximum(NQ, tl.maximum(NK, NV)).to(tl.int64)
    for tile in tl.range(pid, tl.cdiv(max_n, B), programs):
        pos = tile.to(tl.int64) * B + lane
        xq = tl.load(Q + pos, pos < NQ, 0.0)
        xk = tl.load(K + pos, pos < NK, 0.0)
        xv = tl.load(V + pos, pos < NV, 0.0)
        bad = bad | _unsafe_for_paged(xq) | _unsafe_for_paged(xk) | _unsafe_for_paged(xv)
    tl.store(Flags + pid, tl.max(bad.to(tl.int32), axis=0))
    if CuQ is not None:  # noqa: SIM102 - the Stage 1 scan has no length pointers
        if pid == 0:
            valid = (tl.load(CuQ) == 0) & (tl.load(CuQ + 1) == QLEN)
            valid &= (tl.load(CuK) == 0) & (tl.load(CuK + 1) == KLEN)
            tl.store(Flags + programs, valid.to(tl.int32))


def dense_inference(q, k, v, cu_q, cu_k, max_q, scale, block_size, blocks):
    """Fast single-sequence dense attention through CANN with native fallback."""
    device = q.device
    cores = triton.runtime.driver.active.utils.get_aivector_core_num()
    programs = min(cores, triton.cdiv(max(q.numel(), k.numel()), 4096))
    # Combine eager bounds validation and numerical fallback in one read.
    flags = _dense_flags(device, programs)
    host_flags = _dense_host_flags(programs)
    try:
        _dense_nonfinite_kernel[(programs,)](
            q, k, v, flags, q.numel(), k.numel(), v.numel(), 2048,
            cu_q, cu_k, q.shape[0], k.shape[0], num_warps=2,
        )
        # Publish the scan result into pinned host memory and overlap operand
        # setup with the device work instead of blocking the stream.
        host_flags.fill_(-1)
        host_flags.copy_(flags, non_blocking=True)
        mask = _dense_causal_mask(device)
        hq, d = q.shape[1:]
        if q.shape[0] == k.shape[0]:
            q_view = q.view(1, q.shape[0], hq, d)
            k_view = k.view(1, k.shape[0], k.shape[1], d)
            v_view = v.view(1, v.shape[0], v.shape[1], d)
        spins = 0
        while host_flags[-1].item() == -1:
            spins += 1
            if spins > 1_000_000:
                _current_stream_cached(device).synchronize()
                break
        status = host_flags.tolist()
        while -1 in status:
            spins += 1
            if spins > 1_000_000:
                _current_stream_cached(device).synchronize()
                status = host_flags.tolist()
                break
            status = host_flags.tolist()
        if status[-1] != 1:
            raise ValueError("cu_seqlens must start at zero and end at the packed token count")
        if any(status[:-1]):
            safe_q = torch.arange(2, device=device, dtype=torch.int32) * max_q
            safe_k = torch.arange(2, device=device, dtype=torch.int32) * k.shape[0]
            return sparse_attention_forward(
                q, k, v, None, safe_q, safe_k, max_q, block_size, scale, store_lse=False,
                dense=True, dense_blocks=blocks, selection_is_compact=True, _validated=True,
            )[0]
        if q.shape[0] == k.shape[0]:
            result = torch_npu.npu_fusion_attention(
                q_view,
                k_view,
                v_view,
                head_num=hq,
                input_layout="BSND",
                atten_mask=mask,
                scale=scale,
                keep_prob=1.0,
                sparse_mode=3,
                inner_precise=2,
            )
            out = result[0] if isinstance(result, (tuple, list)) else result
            out = out[0]
        else:
            result = torch_npu.npu_fusion_attention(
                q,
                k,
                v,
                head_num=hq,
                input_layout="TND",
                atten_mask=mask,
                scale=scale,
                keep_prob=1.0,
                sparse_mode=3,
                inner_precise=2,
                actual_seq_qlen=[q.shape[0]],
                actual_seq_kvlen=[k.shape[0]],
            )
            out = result[0] if isinstance(result, (tuple, list)) else result
        return out.contiguous()
    except BaseException:
        _current_stream_cached(device).synchronize()
        raise
