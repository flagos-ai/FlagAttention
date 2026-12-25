# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Device-side page routing for packed inference and exact causal tail masking."""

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
    TOKEN_MAJOR: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    n, d = tl.arange(0, BS), tl.arange(0, D)
    blocks = TOTAL_PAGES - 1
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
    for task in tl.range(pid, blocks + (0 if TOKEN_MAJOR else 1), programs):
        if task < blocks:
            kval, vval = _load_kv_page(K, V, CuK, PageOffsets, task, n, d, HKV, D, TOTAL_PAGES, BATCH, BS)
        else:
            kval = tl.full((BS, D), 0, K.dtype.element_ty)
            vval = tl.full((BS, D), 0, V.dtype.element_ty)
        unsafe_k = _unsafe_for_paged(kval)
        unsafe_v = _unsafe_for_paged(vval)
        bad_kv = bad_kv | unsafe_k | unsafe_v
        kval = tl.where(unsafe_k, 0.0, kval)
        vval = tl.where(unsafe_v, 0.0, vval)
        if TOKEN_MAJOR:
            per_head: tl.constexpr = blocks // HKV
            token = task % per_head * BS + n
            dest = (token[:, None] * HKV + task // per_head) * D + d[None, :]
        else:
            dest = (task.to(tl.int64) * BS + n[:, None]) * D + d[None, :]
        tl.store(PK + dest, kval)
        tl.store(PV + dest, vval)
    kv_exception = tl.sum(tl.sum(bad_kv.to(tl.int32), 1), 0) != 0
    # Each page is owned by task % programs in both passes. A set KV flag
    # guarantees initialized token positions for every page that program owns.
    if kv_exception:
        for task in tl.range(pid, blocks, programs):
            kval, vval = _load_kv_page(K, V, CuK, PageOffsets, task, n, d, HKV, D, TOTAL_PAGES, BATCH, BS)
            unsafe = _unsafe_for_paged(kval) | _unsafe_for_paged(vval)
            token_unsafe = tl.max(unsafe.to(tl.int32), 1) != 0
            first = tl.min(tl.where(token_unsafe, n, BS), 0)
            tl.store(FirstUnsafe + task, first)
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
    for pair in tl.range(tl.program_id(0), ROWS * HKV, tl.num_programs(0)):
        hk = pair % HKV
        qi = OFFSET + pair // HKV
        batch = _sequence_for_position(CuQ, qi, BATCH)
        qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
        ks, ke = tl.load(CuK + batch), tl.load(CuK + batch + 1)
        if BATCH == 1:
            page_base = hk * ((TOTAL_PAGES - 1) // HKV)
        else:
            page_base = tl.load(PageOffsets + batch) + hk * tl.cdiv(ke - ks, BS)
        visible = ke - ks - (qe - qs) + qi - qs + 1
        selected = rank
        legal = rank < tl.cdiv(visible, BS)
        if Selected is not None:
            selected = tl.load(Selected + (hk.to(tl.int64) * TOTAL_Q + qi) * TOPK + rank)
            legal = legal & (selected >= 0)
        valid = legal & (selected < tl.cdiv(visible, BS))
        page = tl.where(valid, page_base + selected, sentinel)
        tl.store(Table + pair * TOPK + rank, page)
        active = valid[:, None] & (selected[:, None] * BS + n[None, :] < visible)
        tl.store(Mask + (pair.to(tl.int64) * TOPK + rank[:, None]) * BS + n[None, :], ~active)


@triton.jit
def _merge_regions_kernel(
    Local,
    LocalLSE,
    Remote,
    RemoteLSE,
    Out,
    count,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BS: tl.constexpr,
):
    heads, dims = tl.arange(0, G), tl.arange(0, D)
    lanes = heads[:, None] * D + dims[None, :]
    for pair in tl.range(tl.program_id(0), count, tl.num_programs(0)):
        row, hk = pair // HKV, pair % HKV
        # Local rows are grouped by page and KV head. Restore token order.
        local = (row // BS * HKV + hk) * BS + row % BS
        a = tl.load(Local + local * G * D + lanes).to(tl.float32)
        b = tl.load(Remote + pair * G * D + lanes).to(tl.float32)
        la = tl.load(LocalLSE + local * G + heads)
        lb = tl.load(RemoteLSE + pair * G + heads)
        maximum = tl.maximum(la, lb)
        wa, wb = tl.exp(la - maximum), tl.exp(lb - maximum)
        merged = (a * wa[:, None] + b * wb[:, None]) / (wa + wb)[:, None]
        tl.store(Out + pair * G * D + lanes, merged)


def _shared_local_attention(q, pk, pv, selected, out, flags, causal, scale, cores):
    """Share the contiguous half of each page list across a full query block."""
    hkv, total, topk = selected.shape
    bs, d = pk.shape[-2], q.shape[-1]
    g = q.shape[1] // hkv
    half = topk // 2
    prefix = topk * bs
    pages = total // bs
    shifts = torch.arange(hkv, dtype=torch.int32, device=q.device) * pages
    starts = torch.arange(topk, pages, dtype=torch.int32, device=q.device) + 1 - half
    ranks = torch.arange(half, dtype=torch.int32, device=q.device)
    local_table = (starts[:, None, None] + shifts[None, :, None] + ranks).reshape(-1, half)
    remote_table = selected[:, prefix:, :half].transpose(0, 1).contiguous()
    remote_table.add_(shifts[None, :, None])
    remote_table = remote_table.view(-1, half)

    # A tie with another +inf score can displace a forced page. Since IDs
    # increase strictly, checking the first shared ID proves the entire suffix.
    first = selected[:, prefix:, half].reshape(hkv, -1, bs)
    missing = (first != starts[None, :, None]).any()
    flags[:1].add_(missing.to(torch.int32) * 4)  # Bit 2 is distinct from Q/KV safety flags.

    # All page lists have the same length. BSH accepts one value for the batch.
    kv_lengths = [half * bs]
    # Bound attention workspace independently of sequence length.
    for start in range(0, pages - topk, 64):
        chunks = min(64, pages - topk - start)
        begin = prefix + start * bs
        queries = q[begin : begin + chunks * bs]
        packed = queries.view(chunks, bs, hkv, g * d).transpose(1, 2).contiguous()
        local, lse = torch_npu.npu_fused_infer_attention_score(
            packed.view(-1, bs, g * d), pk, pv,
            block_table=local_table[start * hkv : (start + chunks) * hkv], block_size=bs,
            actual_seq_lengths_kv=kv_lengths,
            num_heads=g, num_key_value_heads=1, input_layout="BSH", scale=scale,
            atten_mask=causal, sparse_mode=3, inner_precise=0, softmax_lse_flag=True,
        )
        local_lse = lse.transpose(1, 2).contiguous()
        # Independent page lists let all queries in this batch share one launch.
        pairs = chunks * bs * hkv
        pos = start * bs * hkv
        remote, remote_lse = torch_npu.npu_fused_infer_attention_score(
            queries.view(pairs, 1, g * d), pk, pv,
            block_table=remote_table[pos : pos + pairs], block_size=bs,
            actual_seq_lengths_kv=kv_lengths,
            num_heads=g, num_key_value_heads=1, input_layout="BSH", scale=scale,
            sparse_mode=0, inner_precise=0, softmax_lse_flag=True,
        )
        _merge_regions_kernel[(min(cores, pairs),)](
            local, local_lse, remote, remote_lse, out[begin:], pairs, hkv, g, d, bs,
        )
        del packed, local, lse, local_lse, remote, remote_lse


def paged_inference(
    q, k, v, selected, cuq, cuk, max_q, softmax_scale, kv_lengths, *, dense_blocks=None, share_local=False,
):
    """Mask each partial final page at token granularity in the CANN call.

    The selector returns all visible blocks while they fit in Top-K,
    then distinct increasing IDs. Dense inference uses identity selection.
    """
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        # The CANN page path writes raw kernel outputs and therefore has no
        # autograd edge. Training is routed to the native path before this
        # point; direct training calls must fail rather than silently detach.
        raise ValueError("Ascend InfLLM-V2 paged inference does not support gradients")
    total, hq, d = q.shape
    hkv = k.shape[1]
    g = hq // hkv
    block_size, tile_q = 64, 512
    _check_key_tile(block_size, d)
    dense = dense_blocks is not None
    topk = max(16, triton.next_power_of_2(dense_blocks)) if dense else selected.shape[-1]
    scale = d**-0.5 if softmax_scale is None else softmax_scale
    if not -1.0 <= scale <= 1.0:
        return sparse_attention_forward(
            q, k, v, selected, cuq, cuk, max_q, block_size, scale, store_lse=False,
            dense=dense, dense_blocks=dense_blocks, selection_is_compact=True, _validated=True,
        )[0]
    cores = triton.runtime.driver.active.utils.get_aivector_core_num()
    batch = cuq.numel() - 1
    pages = 1 + sum(triton.cdiv(length, block_size) for length in kv_lengths) * hkv
    if pages > 2**31 - 1:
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
    prefix = min(total, tokens) if batch == 1 and total == k.shape[0] else 0
    # A single dense call can read token-major KV directly. Other batches
    # need head-major pages for independent per-query block tables.
    token_major = prefix == total
    pk = torch.empty((pages, block_size, d), device=q.device, dtype=q.dtype)
    pv = torch.empty_like(pk)
    safe_q = torch.empty_like(q)
    flags = torch.empty(min(cores, pages), dtype=torch.int32, device=q.device)
    first_unsafe = torch.empty(pages - 1, dtype=torch.int32, device=q.device)
    pack_kv_pages_kernel[(flags.numel(),)](
        q, k, v, cuk, safe_q, pk, pv, page_offsets, flags, first_unsafe, q.numel(),
        HKV=hkv, D=d, TOTAL_PAGES=pages, BATCH=batch, BS=block_size, TOKEN_MAJOR=token_major, num_warps=4,
    )
    # In a single full sequence, every visible block fits in Top-K up to
    # this point. Use a single causal prefill instead of one page list per query.
    single_call = token_major or (prefix == 0 and total <= tile_q)
    out = None if single_call else torch.empty_like(q)
    if prefix:
        size = min(prefix, 2048)
        causal = torch.ones((size, size), device=q.device, dtype=torch.bool).triu_(1)
        if token_major:
            kp = pk[:-1].view(1, -1, hkv, d)[:, :prefix]
            vp = pv[:-1].view(1, -1, hkv, d)[:, :prefix]
        else:
            kp = pk[:-1].view(1, hkv, -1, d)[:, :, :prefix].transpose(1, 2).contiguous()
            vp = pv[:-1].view(1, hkv, -1, d)[:, :, :prefix].transpose(1, 2).contiguous()
        first = torch_npu.npu_fused_infer_attention_score(
            safe_q[None, :prefix], kp, vp, atten_mask=causal, num_heads=hq, num_key_value_heads=hkv,
            input_layout="BSND", scale=scale, sparse_mode=2 if prefix >= 2048 else 0, next_tokens=0,
        )[0]
        if out is None:
            out = first[0]
        else:
            out[:prefix].copy_(first[0])
        del first, kp, vp
        if share_local and total > prefix and total % block_size == 0 and g == 16 and q.dtype == torch.bfloat16:
            # Both local and remote attention consume CANN's paged NZ layout.
            pk = pk.view(pages, block_size, 1, d // 16, 16).permute(0, 2, 3, 1, 4).contiguous()
            pv = pv.view(pages, block_size, 1, d // 16, 16).permute(0, 2, 3, 1, 4).contiguous()
            _shared_local_attention(safe_q, pk, pv, selected, out, flags, causal, scale, cores)
            prefix = total
    capacity = min(tile_q, total - prefix) * hkv
    if capacity:
        table = torch.empty((capacity, topk), device=q.device, dtype=torch.int32)
        mask = torch.empty((capacity, tokens), device=q.device, dtype=torch.bool)
    for offset in range(prefix, total, tile_q):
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
        page_tokens = tokens
        if batch == 1:
            visible = k.shape[0] - total + offset + rows
            page_tokens = min(tokens, triton.cdiv(visible, block_size) * block_size)
        result = torch_npu.npu_fused_infer_attention_score(
            safe_q[offset : offset + rows].view(pairs, 1, g * d),
            pk,
            pv,
            num_heads=g,
            num_key_value_heads=1,
            input_layout="BSH",
            block_table=table[:pairs],
            block_size=block_size,
            actual_seq_lengths_kv=[page_tokens],
            atten_mask=mask[:pairs, None, None, :],
            scale=scale,
            sparse_mode=0,
            inner_precise=0,
        )
        value = result[0].view(rows, hq, d)
        if out is None:
            out = value
        else:
            out[offset : offset + rows].copy_(value)
    # CANN consumed sanitized inputs. Replace its result only when the
    # original inputs require native softmax semantics, on the same stream.
    return sparse_attention_forward(
        q, k, v, selected, cuq, cuk, max_q, block_size, scale,
        store_lse=False, dense=dense, dense_blocks=dense_blocks, out=out, exception_flags=flags,
        exception_pages=first_unsafe, exception_page_offsets=page_offsets,
        selection_is_compact=True, _validated=True,
    )[0]
