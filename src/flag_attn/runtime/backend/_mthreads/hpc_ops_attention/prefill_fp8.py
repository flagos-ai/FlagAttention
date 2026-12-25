# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Paged E4M3 attention with Tencent's 128-token block mask."""

from enum import IntEnum

import torch
import triton
import triton.language as tl
from triton.language.extra.musa import libdevice

from .contracts import check_paged, compiler_options, destination

_PREFILL_OPTIONS = compiler_options(
    enable_backend_opt=True,
    exp2_vector_width=4,
    exp2_native=True,
    fp8_downcast_burst4=True,
    local_max_vector_width=4,
    fp32_vector_width=4,
    mp31_vector_arithmetic=True,
)


# Limit register pressure when a 64-row tile holds per-token scales or a sparse page list.
_WIDE_PREFILL_OPTIONS = {**_PREFILL_OPTIONS, **compiler_options(maxnreg=160)}


class QuantType(IntEnum):
    QPERTOKEN_PERHEAD_KPERTOKEN_PERHEAD_VPERHEAD = 0
    QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR = 1


@triton.jit
def _read_matrix(ptr, origin, valid, stride):
    # Mask byte loads before reinterpreting the E4M3 storage on MP31.
    columns = tl.arange(0, 128)
    addresses = origin[:, None] + columns[None, :] * stride
    if valid is None:
        raw = tl.load(ptr.to(tl.pointer_type(tl.uint8)) + addresses)
        return raw.to(tl.float8e4nv, bitcast=True)
    else:
        bits = tl.load(ptr.to(tl.pointer_type(tl.uint8)) + addresses, valid[:, None], 0)
        return bits.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _accumulate_tile(
    K,
    V,
    Sk,
    query,
    gain,
    page,
    pos,
    kv,
    present,
    t,
    frontier,
    page_pair,
    peak,
    mass,
    numer,
    sk: tl.constexpr,
    sv: tl.constexpr,
    ssk: tl.constexpr,
    TOKEN: tl.constexpr,
):
    keys = _read_matrix(K, page * sk[0] + pos * sk[1] + kv * sk[2], present, sk[3])
    if page_pair is not None:
        # MP31 SQMMA distributes columns eight apart to each lane. Read
        # V row 8 * (i % 16) + i // 16 for packed weight column i.
        idx = tl.arange(0, 128)
        vpos = (idx % 8) * 8 + (idx // 16)
        vp = tl.where((idx % 16) < 8, page_pair[0], page_pair[1])
        if page.dtype == tl.int64:
            vp = vp.to(tl.int64)
        values = _read_matrix(V, vp * sv[0] + vpos * sv[1] + kv * sv[2], present, sv[3])
    else:
        values = _read_matrix(V, page * sv[0] + pos * sv[1] + kv * sv[2], present, sv[3])
    if TOKEN:
        addr = page * ssk[0] + (pos // 32) * ssk[1] + kv * ssk[2] + (pos % 32) * ssk[3]
        if present is None:
            scales = tl.load(Sk + addr)
        else:
            scales = tl.load(Sk + addr, present, 0.0)
    logits = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
    if TOKEN:
        logits *= scales[None, :]
    logits *= gain[:, None]
    if present is not None:
        logits = tl.where(present[None, :] & (t[None, :] <= frontier[:, None]), logits, -float("inf"))
    next_peak = tl.maximum(peak, tl.max(logits, axis=1))
    anchor = tl.where(next_peak > -float("inf"), next_peak, 0.0)
    correction = tl.exp2(peak - anchor)
    # As on Hopper, shift both numerator and denominator by 2**8.
    # Only the matrix operand is rounded to E4M3.
    weights = tl.exp2(logits - anchor[:, None]) * 256.0
    mass = mass * correction + tl.sum(weights, axis=1)
    packed = weights.to(tl.float8e4nv)
    if page_pair is not None:
        # Write sixteen FP8 weights per lane together after softmax.
        packed = packed.reshape(query.shape[0], 16, 8).permute(0, 2, 1).reshape(query.shape[0], 128)
    numer = tl.dot(packed, values, numer * correction[:, None], out_dtype=tl.float32)
    return next_peak, mass, numer


@triton.jit
def _full_tile(
    K,
    V,
    Sk,
    query,
    gain,
    lo,
    hi,
    kv,
    peak,
    mass,
    numer,
    sk: tl.constexpr,
    sv: tl.constexpr,
    ssk: tl.constexpr,
    TOKEN: tl.constexpr,
    NARROW: tl.constexpr,
):
    cols = tl.arange(0, 128)
    pid = tl.where(cols < 64, lo, hi)
    if not NARROW:
        pid = pid.to(tl.int64)
    return _accumulate_tile(
        K, V, Sk, query, gain, pid, cols % 64, kv, None, None, None, (lo, hi), peak, mass, numer, sk, sv, ssk, TOKEN
    )


@triton.jit
def _paged_prefill(
    Q,
    K,
    V,
    Sq,
    Sk,
    Sv,
    Cu,
    Map,
    Length,
    Mask,
    Y,
    sq,
    sk: tl.constexpr,
    sv: tl.constexpr,
    ssq,
    ssk: tl.constexpr,
    smap: tl.constexpr,
    sc,
    sl,
    svalue,
    max_pages,
    physical_pages,
    mask_rows,
    width,
    HQ: tl.constexpr,
    GROUP: tl.constexpr,
    PAGE: tl.constexpr,
    TOKEN: tl.constexpr,
    NARROW: tl.constexpr,
    M: tl.constexpr,
):
    # Start with the longest causal windows. Each tile fits inside a single 128-row mask block.
    b = tl.program_id(2).to(tl.int64)
    # Neighbouring dense heads reuse KV pages at the same query position.
    # Sparse tiles for one head can instead share a 128-row mask.
    if Mask is None:
        h = tl.program_id(0)
        tile_id = tl.program_id(1)
    else:
        tile_id = tl.program_id(0)
        # Keep a head's query tiles together and interleave KV heads.
        head = tl.program_id(1)
        kv_heads = HQ // GROUP
        h = (head % kv_heads) * GROUP + head // kv_heads
    kv = h // GROUP
    begin = tl.load(Cu + b * sc).to(tl.int64)
    nq = tl.load(Cu + (b + 1) * sc) - begin
    part = tl.cdiv(nq, M) - 1 - tile_id
    if part < 0:
        return
    nk = tl.load(Length + b * sl)
    row = part * M + tl.arange(0, M)
    frontier = (nk - nq + row).to(tl.int32)
    query = _read_matrix(Q, (begin + row) * sq[0] + h * sq[1], row < nq, sq[2])
    gain = tl.load(Sq + b * ssq[0] + h * ssq[1] + row * ssq[2], row < nq, 0.0)
    gain *= 1.4426950408889634 / 11.313708498984761
    if not TOKEN:
        gain *= tl.load(Sk)
    last = tl.minimum(nk, nk - nq + (part + 1) * M)
    blocks = tl.cdiv(last, 128)
    if Mask is not None:
        mask_base = ((b * HQ + h) * mask_rows + part * M // 128) * width
        # The first block beyond a short mask is implicitly present.
        blocks = tl.minimum(blocks, width + 1)

    peak = tl.full((M,), -float("inf"), tl.float32)
    mass = tl.zeros((M,), tl.float32)
    numer = tl.zeros((M, 128), tl.float32)
    # Validate the fully causal prefix once per query tile. A selected missing page
    # sends the whole tile through the checked loop below.
    prefix = 0
    if PAGE == 64:
        base = Map + b * smap[0]
        limit = tl.minimum(blocks, (nk - nq + part * M + 1) // 128)
        count = tl.maximum(0, tl.minimum(limit, max_pages // 2)).to(tl.int32)
        invalid = 0
        for start in tl.range(0, count * 2, 512, num_stages=1):
            ids = start + tl.arange(0, 512)
            phys = tl.load(base + ids.to(tl.int64) * smap[1], ids < count * 2, 0)
            bad = (phys < 0) | (phys >= physical_pages)
            if Mask is not None:
                # A skipped pair is never dereferenced by the bitmap traversal.
                selected = tl.load(Mask + mask_base + ids // 2, ids // 2 < width, 1)
                bad = bad & (selected != 0)
            invalid |= tl.max(bad.to(tl.int32), 0)
        prefix = tl.where(invalid == 0, count, 0)
        if Mask is None:
            for tile in tl.range(0, prefix, num_stages=1):
                left_id = tile.to(tl.int64) * 2
                lo = tl.load(base + left_id * smap[1])
                hi = tl.load(base + (left_id + 1) * smap[1])
                peak, mass, numer = _full_tile(
                    K, V, Sk, query, gain, lo, hi, kv, peak, mass, numer, sk, sv, ssk, TOKEN, NARROW
                )
        else:
            # Pack 32 mask entries and fetch their page pairs together. Visit
            # set bits from low to high to preserve online FP8 rounding order.
            for start in tl.range(0, prefix, 32, num_stages=1):
                bit = tl.arange(0, 32)
                index = start + bit
                on = tl.load(Mask + mask_base + index, (index < prefix) & (index < width), 1)
                bits = tl.sum(tl.where((on != 0) & (index < prefix), 1 << bit, 0), 0).to(tl.uint32)
                left = index.to(tl.int64) * 2
                phys_lo = tl.load(base + left * smap[1], index < prefix, 0)
                phys_hi = tl.load(base + (left + 1) * smap[1], index < prefix, 0)
                while bits != 0:
                    lane = tl.full((1,), 0, tl.int32) + (libdevice.ffs(bits.to(tl.int32)) - 1)
                    bits = bits & (bits - 1)
                    lo = tl.sum(tl.gather(phys_lo, lane, axis=0), axis=0)
                    hi = tl.sum(tl.gather(phys_hi, lane, axis=0), axis=0)
                    peak, mass, numer = _full_tile(
                        K, V, Sk, query, gain, lo, hi, kv, peak, mass, numer, sk, sv, ssk, TOKEN, NARROW
                    )
    for block in tl.range(prefix, blocks.to(tl.int32), num_stages=1):
        keep = True
        if Mask is not None:
            keep = tl.load(Mask + mask_base + block, block < width, 1) != 0
        if keep:
            col = tl.arange(0, 128)
            t = block * 128 + col
            if PAGE == 64:
                base = Map + b * smap[0]
                left = block * 2
                a = tl.load(base + left.to(tl.int64) * smap[1], left < max_pages, -1)
                z = tl.load(base + (left + 1).to(tl.int64) * smap[1], left + 1 < max_pages, -1)
                page = tl.where(col < 64, a, z)
            else:
                logical = t // PAGE
                page = tl.load(Map + b * smap[0] + logical.to(tl.int64) * smap[1], (logical < max_pages) & (t < nk), -1)
            present = (t < nk) & (page >= 0) & (page < physical_pages)
            if not NARROW:
                page = page.to(tl.int64)
            pos = col % PAGE
            peak, mass, numer = _accumulate_tile(
                K, V, Sk, query, gain, page, pos, kv, present, t, frontier, None, peak, mass, numer, sk, sv, ssk, TOKEN
            )
    scale = tl.load(Sv + kv * svalue) if TOKEN else tl.load(Sv)
    # A valid query with no selected keys has undefined softmax (NaN).
    norm = tl.where(mass > 0.0, scale / mass, float("nan"))
    target = ((begin + row) * HQ + h) * 128
    tl.store(Y + target[:, None] + tl.arange(0, 128)[None, :], numer * norm[:, None], row[:, None] < nq)


def attention_with_kvcache_blocksparse_prefill_fp8(
    q,
    kcache,
    vcache,
    qscale,
    kscale,
    vscale,
    cu_seqlens_q,
    block_ids,
    seqlens_kvcache,
    max_seqlens_q,
    quant_type=QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR,
    block_mask=None,
    output=None,
    *,
    sparsity_bucket=None,
):
    group = check_paged(
        q,
        kcache,
        vcache,
        block_ids,
        seqlens_kvcache,
        torch.float8_e4m3fn,
        (32, 64),
        qscale,
        kscale,
        vscale,
        cu_seqlens_q,
        block_mask,
        output,
    )
    mode = QuantType(getattr(quant_type, "value", quant_type))
    batch, capacity = block_ids.shape
    pages, page, heads, _ = kcache.shape
    if cu_seqlens_q.shape != (batch + 1,) or cu_seqlens_q.dtype != torch.int32 or max_seqlens_q <= 0:
        raise ValueError("expected int32 cumulative query lengths and positive max_seqlens_q")
    if qscale.ndim != 3 or qscale.shape[:2] != (batch, q.size(1)) or qscale.size(2) < max_seqlens_q:
        raise ValueError("qscale must cover every query in [batch, heads, padded length]")
    if qscale.dtype != torch.float32 or vscale.dtype != torch.float32:
        raise TypeError("Q and V scales must use FP32")
    token = mode == QuantType.QPERTOKEN_PERHEAD_KPERTOKEN_PERHEAD_VPERHEAD
    if token:
        if kscale.dtype in (torch.float8_e4m3fn, torch.uint8):
            kscale = kscale.view(torch.float32)
        if kscale.shape != (pages, page // 32, heads, 32) or vscale.shape != (heads,):
            raise ValueError("expected grouped per-token K scales and per-head V scales")
    elif kscale.numel() != 1 or vscale.numel() != 1:
        raise ValueError("per-tensor K and V require one scale each")
    if kscale.dtype != torch.float32:
        raise TypeError("K scales must store FP32 values")
    mask_rows = triton.cdiv(max_seqlens_q, 128)
    width = 0
    if block_mask is not None:
        if block_mask.ndim != 4 or block_mask.shape[:3] != (batch, q.size(1), mask_rows) or not block_mask.size(3):
            raise ValueError("invalid block_mask geometry")
        if block_mask.dtype != torch.uint8 or not block_mask.is_contiguous():
            raise ValueError("block_mask must be contiguous uint8")
        if sparsity_bucket is not None and sparsity_bucket not in range(4):
            raise ValueError("invalid mask density bucket")
        width = block_mask.size(3)
    # Cache strides are in elements. Bound their offsets conservatively in bytes.
    narrow = all(x.untyped_storage().nbytes() < 2**31 for x in (kcache, vcache, kscale))
    rows = page
    options = _WIDE_PREFILL_OPTIONS if rows == 64 else _PREFILL_OPTIONS
    result = destination(q, output)
    with torch.musa.device(q.device):
        tiles = triton.cdiv(max_seqlens_q, rows)
        grid = (q.size(1), tiles, batch) if block_mask is None else (tiles, q.size(1), batch)
        _paged_prefill[grid](
            q,
            kcache,
            vcache,
            qscale,
            kscale,
            vscale,
            cu_seqlens_q,
            block_ids,
            seqlens_kvcache,
            block_mask,
            result,
            q.stride(),
            kcache.stride(),
            vcache.stride(),
            qscale.stride(),
            kscale.stride(),
            block_ids.stride(),
            cu_seqlens_q.stride(0),
            seqlens_kvcache.stride(0),
            vscale.stride(0) if token else 0,
            capacity,
            pages,
            mask_rows,
            width,
            q.size(1),
            group,
            page,
            token,
            narrow,
            rows,
            num_warps=rows // 8,
            num_stages=1,
            **options,
        )
    return result
