# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Split-KV decode for SM90, D=128 and contiguous groups of eight query heads.

The schedule only fixes the *number* of splits per request. A captured
graph reads the active lengths and page table on every launch. K is staged
through TMA. The V load produces the register operand V.T of V.T @ P.T.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

_MESHES = {2: tle.device_mesh({"block_cluster": [("cluster_x", 2)]})}


@triton.jit
def _combine_cluster(
    Out,
    rank,
    qrow,
    valid,
    values,
    local_lse,
    multiplier,
    D: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    mesh: tl.constexpr,
):
    # Even an empty rank publishes a zero tile and -inf. All ranks must
    # enter both barriers and finish the remote reads before any CTA exits.
    r = tl.arange(0, R)
    d = tl.arange(0, D)
    info = tle.gpu.alloc([R], dtype=tl.float32, nv_mma_shared_layout=False)
    buf = tle.gpu.alloc([D, R], dtype=tl.bfloat16, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(info, (r,)), local_lse)
    tl.store(tle.gpu.local_ptr(buf, tl.broadcast(d[:, None], r[None, :])), values.to(tl.bfloat16))
    tle.distributed_barrier(mesh)
    columns = rank * (D // C) + tl.arange(0, D // C)
    peak = tl.full((R,), -float("inf"), tl.float32)
    stats = ()
    pieces = ()
    for z in tl.static_range(C):
        remote_l = tle.remote(info, z, scope=mesh)
        l = tl.load(tle.gpu.local_ptr(remote_l, (r,)))
        stats += (l,)
        peak = tl.maximum(peak, l)
        remote_v = tle.remote(buf, z, scope=mesh)
        col = tl.load(tle.gpu.local_ptr(remote_v, tl.broadcast(columns[:, None], r[None, :])))
        pieces += (col,)
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    zt = tl.zeros((R,), tl.float32)
    yt = tl.zeros((D // C, R), tl.float32)
    for z in tl.static_range(C):
        wt = tl.exp2(stats[z] - peak)
        zt += wt
        yt += wt[None, :] * pieces[z].to(tl.float32)
    tle.distributed_barrier(mesh)
    result = tl.trans(yt * (multiplier / tl.where(zt > 0, zt, 1.0))[None, :])
    tl.store(Out + qrow[:, None] * D + columns[None, :], result, mask=valid[:, None])


@triton.jit
def _page_id(table, index, stop, cache_pages):
    # Replays may replace the page table without returning to Python.
    page = tl.load(table + index, mask=index < stop, other=-1)
    return tl.where((page >= 0) & (page < cache_pages), page, -1)


@triton.jit
def _fetch_keys(
    K, tile, ready, first, second, pitch, row, col, Q, D: tl.constexpr, BK: tl.constexpr, BYTES: tl.constexpr
):
    k0 = tle.gpu.alloc([64, D], dtype=Q.dtype.element_ty, alias=tile)
    tle.gpu.copy(K, k0, [64, D], [first * pitch + row, col], barrier=ready[0])
    if BK == 128:
        k1 = tle.gpu.alloc([64, D], dtype=Q.dtype.element_ty, alias=tile, alias_offset_bytes=BYTES)
        tle.gpu.copy(K, k1, [64, D], [second * pitch + row, col], barrier=ready[1])


@triton.jit
def _split_decode(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    Pages,
    Lens,
    Tasks,
    Tmp,
    Lse,
    Out,
    k_page,
    k_token,
    k_head,
    v_page,
    v_token,
    v_head,
    ks_page,
    ks_group,
    ks_head,
    map_stride,
    max_length,
    cache_pages,
    H: tl.constexpr,
    M: tl.constexpr,
    FMT: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
    MERGE: tl.constexpr,
    C: tl.constexpr,
    mesh: tl.constexpr,
    STREAM_V: tl.constexpr,
    UNIFORM: tl.constexpr,
    quota_hint,
):
    # FMT: 0 BF16, 1 FP8 per-token Q/K + per-head V, 2 FP8 per-token Q + scalar K/V.
    tl.static_assert(FMT != 0 or BK == 64)
    pid = tl.program_id(0)
    task = pid // C
    kvh = task % H
    sid = task // H
    if C > 1:
        req = sid
        seg = tle.shard_id(mesh, "cluster_x")
        quota = C
    elif MERGE and UNIFORM:
        quota = quota_hint
        req = sid // quota
        seg = sid % quota
    elif MERGE:
        req = tl.load(Tasks + sid * 4)
        seg = tl.load(Tasks + sid * 4 + 1)
        quota = tl.load(Tasks + sid * 4 + 2)
    else:
        req = sid
        seg = 0
        quota = 1
    length = tl.load(Lens + req)
    length = tl.where((length >= M) & (length <= max_length), length, 0)
    ntiles = (length + BK - 1) // BK
    # A direct output must still be overwritten for an empty replay.
    # Cluster members must enter the barriers even with zero work.
    if C == 1 and MERGE:
        if seg >= ntiles:
            return
    # Distribute whole tiles, including a potentially partial last tile.
    unit = ntiles // quota
    extra = ntiles - unit * quota
    first = seg * unit + tl.minimum(extra, seg)
    count = unit + (seg < extra).to(tl.int32)
    start = first * (BK // 64)
    stop = tl.minimum((length + 63) // 64, start + count * (BK // 64))

    row = tl.arange(0, R)
    valid = row < M * 8
    qtime = row // 8
    qrow = (req * M + qtime) * (H * 8) + kvh * 8 + row % 8
    d = tl.arange(0, D)
    n = tl.arange(0, BK)
    q = tl.load(Q + qrow[:, None] * D + d[None, :], mask=valid[:, None], other=0.0)
    # log2(e) / sqrt(128) keeps the accumulator in base-2 units.
    FACTOR: tl.constexpr = 1.4426950408889634 / 11.313708498984761
    if FMT != 0:
        scale = tl.load(QS + qrow, mask=valid, other=0.0).to(tl.float32) * FACTOR
        if FMT == 2:
            scale *= tl.load(KS)
            v_scale = tl.load(VS)
        else:
            v_scale = tl.load(VS + kvh)
    else:
        v_scale = 1.0
    acc = tl.zeros((D, R), tl.float32)
    mx = tl.full((R,), -float("inf"), tl.float32)
    denom = tl.zeros((R,), tl.float32)
    qs = tle.gpu.alloc([R, D], dtype=Q.dtype.element_ty, init_value=q)

    # A single K tile suffices. Wait for QK readers, then use TMA to
    # fetch the next tile while this warp group runs softmax and PV.
    kb = tle.gpu.alloc([BK, D], dtype=Q.dtype.element_ty)
    BYTES: tl.constexpr = (2 if FMT == 0 else 1) * 64 * D
    ready = tle.gpu.alloc_barriers(num_barriers=BK // 64, arrive_count=1, expect_bytes=BYTES)
    tl.debug_barrier()
    table = Pages + req * map_stride
    phys0 = _page_id(table, start, stop, cache_pages)
    if BK == 128:
        phys1 = _page_id(table, start + 1, stop, cache_pages)
    else:
        phys1 = 0
    if count > 0:
        _fetch_keys(K, kb, ready, phys0, phys1, k_page, kvh * k_head, kvh * k_token, Q, D, BK, BYTES)
    for it in tl.range(0, count, num_stages=1):
        page = start + it * (BK // 64)
        nxt = page + BK // 64
        next0 = _page_id(table, nxt, stop, cache_pages)
        if BK == 128:
            next1 = _page_id(table, nxt + 1, stop, cache_pages)
            phys = tl.where(n < 64, phys0, phys1).to(tl.int64)
            vo = phys * v_page + kvh * v_head + (n % 64) * v_token
        else:
            next1 = 0
            phys = phys0.to(tl.int64)
            vo = phys * v_page + kvh * v_head + n * v_token
        if FMT == 1:
            key_s = tl.load(
                KS + tl.maximum(phys, 0) * ks_page + ((n % 64) // 32) * ks_group + kvh * ks_head + n % 32
            )
        # A masked weight cannot suppress a NaN in an unused cache line.
        v_valid = (phys >= 0) & (n < length - page * 64)
        if not STREAM_V:
            value = tl.load(V + vo[None, :] + d[:, None], mask=v_valid[None, :], other=0.0)
        for k in tl.static_range(BK // 64):
            tle.gpu.barrier_wait(ready[k], phaseIdx=it)
        scores = tle.gpu.wgmma(kb, qs, trans_b=True, out_dtype=tl.float32)
        if STREAM_V:
            # Keep K available for reuse. Issue the streaming V read
            # after dispatching QK, before consuming the scores.
            value = tl.load(
                V + vo[None, :] + d[:, None],
                mask=v_valid[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
        scores = tle.gpu.wgmma_wait(0, scores)
        tl.debug_barrier()
        if FMT == 1:
            scores *= key_s[:, None]
        if FMT != 0:
            scores *= scale[None, :]
        else:
            scores *= FACTOR
        if (page * 64 + BK > length - M + 1) | (phys0 < 0) | (phys1 < 0):
            visible = page * 64 + n[:, None] <= length - M + qtime[None, :]
            scores = tl.where(visible & v_valid[:, None], scores, -float("inf"))
        if it + 1 < count:
            _fetch_keys(K, kb, ready, next0, next1, k_page, kvh * k_head, kvh * k_token, Q, D, BK, BYTES)
        current = tl.maximum(mx, tl.max(scores, 0))
        safe = tl.where(current == -float("inf"), 0.0, current)
        alpha = tl.exp2(mx - safe)
        if FMT == 0:
            p = tl.exp2(scores - safe[None, :])
        else:
            # Fold the factor 256 into the exponent and the FP32 denominator.
            p = tl.exp2(scores + (8.0 - safe)[None, :])
        prob = tle.gpu.alloc([R, BK], dtype=Q.dtype.element_ty, init_value=tl.trans(p.to(Q.dtype.element_ty)))
        acc = acc * alpha[None, :]
        acc = tle.gpu.wgmma(value, prob, acc, trans_b=True, out_dtype=tl.float32)
        denom = denom * alpha + tl.sum(p, 0)
        acc = tle.gpu.wgmma_wait(0, acc)
        mx = current
        phys0 = next0
        if BK == 128:
            phys1 = next1
    inv = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    if C > 1:
        _combine_cluster(Out, seg, qrow, valid, acc * inv[None, :], mx + tl.log2(denom), v_scale, D, R, C, mesh)
    else:
        normalized = tl.trans(acc * (inv * v_scale)[None, :])
        if MERGE:
            # Adjacent splits of one output row share contiguous storage.
            # Keep the reduction order independent of the launch order.
            if UNIFORM:
                begin = req * quota
            else:
                begin = tl.load(Tasks + sid * 4 + 3)
            part = begin.to(tl.int64) * (H * M * 8) + (kvh * M * 8 + row) * quota + seg
            tl.store(Tmp + part[:, None] * D + d[None, :], normalized, mask=valid[:, None])
            tl.store(Lse + part, mx + tl.log2(denom), mask=valid)
        else:
            tl.store(Out + qrow[:, None] * D + d[None, :], normalized, mask=valid[:, None])


@triton.jit
def _reduce_partials(
    Tmp, Lse, first, kvh, r, d, used, quota, Hkv: tl.constexpr, M: tl.constexpr, D: tl.constexpr, N: tl.constexpr
):
    s = tl.arange(0, N)
    base = first * (Hkv * M * 8) + (kvh * M * 8 + r) * quota + s
    lse = tl.load(Lse + base, mask=s < used, other=-float("inf"))
    v = tl.load(Tmp + base.to(tl.int64)[:, None] * D + d[None, :], mask=s[:, None] < used, other=0.0)
    peak = tl.max(lse, axis=0)
    w = tl.exp2(lse - tl.where(peak == -float("inf"), 0.0, peak))
    denom = tl.sum(w, 0)
    return tl.sum(v.to(tl.float32) * w[:, None], 0) * (1.0 / tl.where(denom > 0, denom, 1.0))


@triton.jit
def _merge_decode(
    Tmp,
    Lse,
    Out,
    Lens,
    Begins,
    max_length,
    BK: tl.constexpr,
    Hkv: tl.constexpr,
    M: tl.constexpr,
    PAD: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    UNIFORM: tl.constexpr,
    quota_hint,
):
    ix = tl.program_id(0)
    row = ix // (D // TD)
    d = (ix % (D // TD)) * TD + tl.arange(0, TD)
    seq = row // (M * 8)
    req, kvh = seq // Hkv, seq % Hkv
    r = row % (M * 8)
    length = tl.load(Lens + req)
    length = tl.where((length >= M) & (length <= max_length), length, 0)
    if UNIFORM:
        first = req * quota_hint
        quota = quota_hint
    else:
        first = tl.load(Begins + req)
        quota = tl.load(Begins + req + 1) - first
    used = tl.minimum((length + BK - 1) // BK, quota)
    dst = (req * M + r // 8) * Hkv * 8 + kvh * 8 + r % 8
    # A few very long contexts should not inflate the reduction of
    # short contexts in the same batch.
    if PAD > 16 and used <= 16:
        result = _reduce_partials(Tmp, Lse, first, kvh, r, d, used, quota, Hkv, M, D, 16)
        tl.store(Out + dst * D + d, result)
        return
    result = _reduce_partials(Tmp, Lse, first, kvh, r, d, used, quota, Hkv, M, D, PAD)
    tl.store(Out + dst * D + d, result)


@dataclass
class DecodePlan:
    variant: str
    mtp: int
    tasks: torch.Tensor
    starts: torch.Tensor
    tmp: torch.Tensor
    lse: torch.Tensor
    output: torch.Tensor
    nsplit: int
    tile: int
    cluster: int
    td: int
    uniform: bool
    stream_v: bool
    route: str
    signature: tuple

    def is_reset(self) -> bool:
        # Disjoint split outputs need no atomics or persistent counters.
        return True

    def run_split_kv(self, inputs, *, variant):
        with torch.cuda.device(inputs.q.device):
            return _run(inputs, self, variant=variant)


def _supported(x, variant):
    """Select packed GQA8 tensors. Other layouts retain the existing backend."""
    q, k, v = x.q, x.k_cache, x.v_cache
    bf16 = variant.startswith("bf16")
    dtype = torch.bfloat16 if bf16 else torch.float8_e4m3fn
    if not q.is_cuda or any(t.dtype != dtype or t.device != q.device for t in (q, k, v)):
        return False
    if q.ndim != 3 or not q.is_contiguous() or k.ndim != 4 or k.shape != v.shape:
        return False
    h = k.shape[2]
    if h < 1 or q.shape[1:] != (8 * h, 128) or k.shape[0] < 1 or k.shape[1:] != (64, h, 128):
        return False
    allowed = (1, 2, 3) if bf16 else (1, 2, 4)
    if not x.batch or x.mtp not in allowed:
        return False
    if x.kv_lens.ndim != 1 or not x.kv_lens.is_contiguous():
        return False
    if x.block_ids.ndim != 2 or x.block_ids.shape[0] != x.batch or x.block_ids.stride(1) != 1:
        return False
    if any(t.dtype != torch.int32 or t.device != q.device for t in (x.block_ids, x.kv_lens)):
        return False
    if v.stride(-1) != 1 or k.stride(-1) != 1 or k.data_ptr() % 16:
        return False
    pitch = k.stride(1)
    if pitch < 128 or pitch % 16 or k.stride(0) % pitch:
        return False
    hnd = pitch < k.stride(2)
    if hnd:
        if k.stride(2) < 64 * pitch or k.stride(2) % pitch:
            return False
    elif k.stride(2) != 128 or pitch < 128 * h:
        return False
    if k.stride(0) < ((h - 1) * k.stride(2) + 63 * pitch + 128):
        return False
    if bf16:
        if x.layout not in ("NHD", "HND"):
            return False
        v_hnd = v.stride(1) < v.stride(2)
        return h == 1 or (v_hnd == hnd and hnd == (x.layout == "HND"))
    qs, ks, vs = x.q_scale, x.k_scale, x.v_scale
    if any(t.device != q.device for t in (qs, ks, vs)):
        return False
    if qs.dtype != torch.float32 or not qs.is_contiguous() or qs.numel() != q.numel() // 128:
        return False
    if vs.dtype != torch.float32 or not vs.is_contiguous():
        return False
    if variant.startswith("fp8_kv"):
        return vs.numel() == ks.numel() == 1 and ks.dtype == torch.float32
    if vs.numel() != h or ks.ndim != 4 or ks.shape[:3] != (k.shape[0], 2, h) or ks.stride(-1) != 1:
        return False
    if ks.dtype == torch.float32:
        return ks.shape[-1] == 32
    return (
        ks.dtype in (torch.float8_e4m3fn, torch.uint8, torch.int8)
        and ks.shape[-1] == 128
        and ks.data_ptr() % 4 == 0
        and all(stride % 4 == 0 for stride in ks.stride()[:3])
    )


def _shape(x, variant):
    arrays = [x.q, x.k_cache, x.v_cache, x.kv_lens, x.block_ids]
    if not variant.startswith("bf16"):
        arrays.extend([x.q_scale, x.k_scale, x.v_scale])
    meta = tuple((t.device, t.shape, t.stride(), t.dtype) for t in arrays)
    return (
        meta,
        x.k_cache.data_ptr() % 16,
        getattr(x, "layout", None),
        x.k_scale.data_ptr() % 4 if variant.startswith("fp8_qk") else 0,
    )


def _geometry(lengths, m, h, sm, bf16):
    # Count whole 64-token pages across independent KV groups. A 32-row
    # GQA tile spends more registers on the accumulator than a narrow tile.
    n_pages = [(n + 63) // 64 for n in lengths]
    groups = len(lengths) * h
    total = sum(n_pages) * h
    peak = max(n_pages)
    per_sm = triton.cdiv(total, sm)
    pair = not bf16 and m >= 4
    tile = 128 if pair else 64
    # At high occupancy, splitting a moderately even batch only increases
    # scratch traffic. Keep the long tail parallel even at high batch sizes.
    even = peak * groups <= 2 * total
    if peak <= 2:
        return peak, 64, 1
    if groups * 4 >= sm * 7 and even:
        return peak, tile, 1
    # A pair of CTAs can merge short contexts without another launch.
    if 4 <= peak <= 12 and groups * 4 >= sm and groups < sm * 2:
        return peak, 64 if bf16 else 128, 2
    dense = peak * groups * 4 <= total * 5
    tail = peak * groups >= total * 4
    if tail:
        if per_sm <= 4:
            pages = 2
        elif per_sm > 24 and (pair or bf16):
            pages = 2 * triton.cdiv(total, sm * 4)
        elif bf16:
            pages = 4 * triton.cdiv(total, sm * 12)
        elif pair:
            pages = max(6, min(8, 2 * triton.cdiv(total, sm * 6)))
        else:
            pages = 8 if per_sm > 18 and peak * groups >= total * 8 else 4 if per_sm <= 16 else 6
            while pages < 8 and sum((p + pages - 1) // pages for p in n_pages) * h > 4 * sm:
                pages += 1
    else:
        target = 4 if not bf16 and (m == 1 or m == 2 and dense) else 2 if dense or (bf16 and m <= 2 and even) else 3
        if target == 4 and dense:
            pages = triton.cdiv(total, sm * target)
        else:
            pages = 2 * triton.cdiv(total, sm * 2 * target)
        if m >= 3 and target == 3 and even:
            # The 32-row kernels can keep three CTAs per SM on H100.
            # Rounding each request up independently could leave a
            # nearly empty final wave. Count actual jobs before launching.
            while pages < 32 and sum((p + pages - 1) // pages for p in n_pages) * h > 3 * sm:
                pages += 2
    return max(2, min(32, pages)), tile, 1


def _merge_width(peak, rows, sm):
    # One warp per output stripe, with at most 8192 partial values.
    # A few long rows require additional CTAs along the head dimension.
    if peak <= 16:
        return 128
    if 2 * rows <= sm:
        return 8
    if peak > 128 or (peak > 64 and rows < 3 * sm):
        return 32
    return 64


def _schedule(lengths, counts, bk, device):
    """Send a single packed table to the GPU, longest segments first."""
    offsets = [0]
    buckets = {}
    for req, (length, quota) in enumerate(zip(lengths, counts)):
        unit, extra = divmod((length + bk - 1) // bk, quota)
        begin = offsets[-1]
        offsets.append(begin + quota)
        if extra:
            bucket = buckets.setdefault(unit + 1, [])
            for seg in range(extra):
                bucket.extend((req, seg, quota, begin))
        if extra < quota:
            bucket = buckets.setdefault(unit, [])
            for seg in range(extra, quota):
                bucket.extend((req, seg, quota, begin))
    packed = array("i")
    for size in sorted(buckets, reverse=True):
        packed.extend(buckets[size])
    packed.extend(offsets)
    buffer = torch.frombuffer(packed, dtype=torch.int32).to(device, non_blocking=True)
    end = 4 * offsets[-1]
    return buffer[:end].view(-1, 4), buffer[end:]


def try_prepare(x, *, variant):
    """Build the split schedule once, outside the captured region."""
    if not _supported(x, variant):
        return None
    lengths = x.kv_lens.tolist()
    m = x.mtp
    h = x.k_cache.shape[2]
    device = x.q.device
    if min(lengths) < m or max(lengths) > 64 * x.block_ids.shape[1]:
        raise ValueError("each KV length must include all query tokens and fit the page table")
    props = torch.cuda.get_device_properties(device)
    sm = props.multi_processor_count
    pages, bk, cluster = _geometry(lengths, m, h, sm, variant.startswith("bf16"))
    # Each request has a fixed split count. Derive the tile ranges from
    # device-resident lengths on every replay. The grid stays unchanged.
    if cluster > 1:
        counts = [1] * x.batch
    else:
        span = max(64 * pages, bk)
        counts = [min(256, (n + span - 1) // span) for n in lengths]
    nsplit = max(counts)
    uniform = nsplit == min(counts)
    output = torch.empty_like(x.q, dtype=torch.bfloat16)

    # Unused arguments are eliminated at compile time. With equal quotas
    # the kernel derives the request and split index directly from its ID.
    tmp = output
    lse = starts = tasks = x.kv_lens
    if nsplit > 1:
        ntask = sum(counts)
        if not uniform:
            tasks, starts = _schedule(lengths, counts, bk, device)
        tmp = torch.empty((ntask, h, m * 8, 128), dtype=torch.bfloat16, device=device)
        lse = torch.empty((ntask, h, m * 8), dtype=torch.float32, device=device)
    # When one matrix fits in L2 but the pair competes for space, use a
    # low eviction priority for V. Reserve a third of L2 for Q, scales,
    # partials and competing traffic. A replay only changes the hit rate.
    capacity = getattr(props, "L2_cache_size", 0) * 2 // 3
    payload = sum(lengths) * h * 128 * x.q.element_size()
    stream_v = nsplit > 1 and payload <= capacity < 2 * payload
    td = _merge_width(nsplit, x.batch * h * m * 8, sm)
    route = f"paged/{bk}/cluster{cluster}/{pages * 64}/n{nsplit}/r1x{td}"
    if stream_v:
        route += "/stream-v"
    return DecodePlan(
        variant=variant,
        mtp=m,
        tasks=tasks,
        starts=starts,
        tmp=tmp,
        lse=lse,
        output=output,
        nsplit=nsplit,
        tile=bk,
        cluster=cluster,
        td=td,
        uniform=uniform,
        stream_v=stream_v,
        route=route,
        signature=_shape(x, variant),
    )


def _run(x, w, *, variant):
    if w.variant != variant or _shape(x, variant) != w.signature:
        raise ValueError("HY3 decode workspace and input metadata must agree")
    fmt = 0 if variant.startswith("bf16") else 1 if variant.startswith("fp8_qk") else 2
    k = x.k_cache
    h = k.shape[2]
    m = x.mtp
    qs = ks = vs = x.kv_lens
    scale_strides = (0, 0, 0)
    if fmt:
        qs, ks, vs = x.q_scale, x.k_scale, x.v_scale
        if fmt == 1:
            ks = ks.view(torch.float32)
            scale_strides = ks.stride()[:3]

    # The physical page stride can include packed K scales. Do not assume
    # that the page following 64 K rows immediately contains the next K.
    hnd = k.stride(1) < k.stride(2)
    pitch = k.stride(1)
    page = k.stride(0) // pitch
    head = k.stride(2) // pitch if hnd else 0
    length = (k.shape[0] - 1) * page + (h - 1) * head + 64
    desc = TensorDescriptor(k, [length, 128 if hnd else h * 128], [pitch, 1], [64, 128])
    c = w.cluster
    merging = w.nsplit > 1
    # With a TLE block mesh the launch grid counts clusters, not CTAs.
    jobs = x.batch * w.nsplit if w.uniform else w.tasks.shape[0]
    _split_decode[(jobs * h,)](
        x.q,
        desc,
        x.v_cache,
        qs,
        ks,
        vs,
        x.block_ids,
        x.kv_lens,
        w.tasks,
        w.tmp,
        w.lse,
        w.output,
        page,
        0 if hnd else 128,
        head,
        *x.v_cache.stride()[:3],
        *scale_strides,
        x.block_ids.stride(0),
        x.block_ids.shape[1] * 64,
        k.shape[0],
        h,
        m,
        fmt,
        128,
        triton.next_power_of_2(m * 8),
        w.tile,
        merging,
        c,
        _MESHES.get(c),
        w.stream_v,
        w.uniform,
        w.nsplit,
        num_warps=4,
        num_stages=1,
    )
    if merging:
        rows = x.batch * h * m * 8
        _merge_decode[(rows * (128 // w.td),)](
            w.tmp,
            w.lse,
            w.output,
            x.kv_lens,
            w.starts,
            x.block_ids.shape[1] * 64,
            w.tile,
            h,
            m,
            triton.next_power_of_2(w.nsplit),
            128,
            w.td,
            w.uniform,
            w.nsplit,
            num_warps=1,
            num_stages=1,
        )
    return w.output
