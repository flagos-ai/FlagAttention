# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HY3 paged FP8 prefill on SM90 using TLE-Struct.

A producer warp group prefetches V while K is staged via TMA. Two consumers
own 64 query rows each. The caller's cache and scale storage stay untouched.
"""

import torch
import triton
import triton.language as tl

from flag_attn.hpc_ops_attention.prefill.attention_blocksparse_prefill_fp8 import (
    _check_inputs,
    _prepare_launch_context,
    _quant_type_value,
    attention_with_kvcache_blocksparse_prefill_fp8_triton,
)
from flag_attn.utils import has_triton_tle, is_sm90_device

_BLOCK_M = 128
_BLOCK_N = 128
_HEAD_DIM = 128


def _load_tle_hopper_dependencies():
    if not has_triton_tle(
        3,
        6,
        0,
        required_api=(
            "gpu.alloc",
            "gpu.alloc_barrier",
            "gpu.alloc_barriers",
            "gpu.barrier_arrive",
            "gpu.barrier_wait",
            "gpu.copy",
            "gpu.local_ptr",
            "gpu.warp_specialize",
            "gpu.wgmma",
            "gpu.wgmma_wait",
        ),
    ):
        return None, None
    try:
        import triton.experimental.tle.language as tle_module
        from triton._C.libtriton.gluon_ir import GluonOpBuilder
        from triton.language.core import builtin
        from triton.tools.tensor_descriptor import TensorDescriptor
    except (ImportError, AttributeError, RuntimeError) as exc:
        return None, exc
    if not hasattr(GluonOpBuilder, "create_fence_async_shared"):
        return None, AttributeError("async shared-memory fence unavailable")
    return (tle_module, builtin, TensorDescriptor), None


_TLE_HOPPER_DEPENDENCIES, _TLE_HOPPER_IMPORT_ERROR = _load_tle_hopper_dependencies()
_HAS_TLE_HOPPER = _TLE_HOPPER_DEPENDENCIES is not None

if _HAS_TLE_HOPPER:
    tle, triton_builtin, TensorDescriptor = _TLE_HOPPER_DEPENDENCIES

    @triton_builtin
    def _publish_v(_semantic=None):
        # TLE 0.7.0 does not infer the proxy fence across warp_specialize
        # roles. Emit the native IR operation at the producer's insertion
        # point, before synchronizing the writers and signaling V ready.
        from triton._C.libtriton.gluon_ir import GluonOpBuilder

        ir_builder = _semantic.builder
        fence_builder = GluonOpBuilder(ir_builder.get_context())
        fence_builder.restore_insertion_point(ir_builder.get_insertion_point())
        fence_builder.set_loc(ir_builder.get_loc())
        fence_builder.create_fence_async_shared(False)

    @triton.jit
    def _read_v(v, physical, heads, head, valid, PAGE: tl.constexpr, HND: tl.constexpr):
        # Each lane fetches four-byte words. Adjacent lanes cover one
        # 32-byte sector, and a 4x4 block is transposed in registers.
        phys = tl.maximum(0, physical).to(tl.int64)
        if HND:
            offset = (phys * heads + head) * PAGE * 128
            pitch = 32
        else:
            offset = (phys * PAGE * heads + head) * 128
            pitch = tl.multiple_of(heads * 32, 32)
        base = (v + offset).to(tl.pointer_type(tl.uint32))
        i = tl.arange(0, 32 * (PAGE // 4))
        col = i % 8 + i // (8 * (PAGE // 4)) * 8
        row = (i // 8) % (PAGE // 4)
        block = base + col + row * 4 * pitch
        # Do not feed uninitialized padding to PV, even with zero P.
        x0 = tl.load(block, mask=row * 4 < valid, other=0)
        x1 = tl.load(block + pitch, mask=row * 4 + 1 < valid, other=0)
        x2 = tl.load(block + 2 * pitch, mask=row * 4 + 2 < valid, other=0)
        x3 = tl.load(block + 3 * pitch, mask=row * 4 + 3 < valid, other=0)
        return row, col, x0, x1, x2, x3

    @triton.jit
    def _put_v(groups, dst, PAGE: tl.constexpr, INTERLEAVE: tl.constexpr):
        # The word view has the same 128-byte row and swizzle as the
        # FP8 WGMMA operand. It aliases the destination without a copy.
        words = tle.gpu.alloc([128, 32], dtype=tl.uint32, alias=dst)
        N: tl.constexpr = 128 // PAGE
        for part in tl.static_range(N):
            if INTERLEAVE:
                # Lanes sharing a global sector would otherwise write the
                # same bank. Pair pages 64 tokens apart and swap the write
                # order on odd lanes. The physical tile stays unchanged.
                lo = groups[part % (N // 2)]
                hi = groups[part % (N // 2) + N // 2]
                half = part // (N // 2)
                row, col = lo[0], lo[1]
                odd = (col // 4) % 2
                pos = row + (part % (N // 2)) * (PAGE // 4) + (odd ^ half) * 16
                data = ()
                for k in tl.static_range(4):
                    data += (tl.where(odd == half, lo[2 + k], hi[2 + k]),)
                x0, x1, x2, x3 = data
            else:
                row, col, x0, x1, x2, x3 = groups[part]
                pos = row + part * (PAGE // 4)
            for j in tl.static_range(4):
                word = (
                    ((x0 >> (j * 8)) & 255)
                    | (((x1 >> (j * 8)) & 255) << 8)
                    | (((x2 >> (j * 8)) & 255) << 16)
                    | (((x3 >> (j * 8)) & 255) << 24)
                )
                tl.store(tle.gpu.local_ptr(words, (col * 4 + j, pos)), word)

    @triton.jit
    def _tile(cu, lengths, heads, kv_heads, q_tiles, total):
        # Visit the causal frontier first to reduce the final, uneven wave.
        rev = total - 1 - tl.program_id(0)
        height = total // q_tiles
        tile = rev // height
        bh = rev % height
        b = bh // heads
        h = bh % heads
        kh = h // (heads // kv_heads)
        first = tl.load(cu + b)
        nq = tl.load(cu + b + 1) - first
        nk = tl.load(lengths + b)
        tile = tile - (q_tiles - (nq + 127) // 128)
        begin = tl.maximum(tile, 0) * 128
        stop = nk - nq + tl.minimum(nq, begin + 128)
        blocks = tl.where(tile >= 0, tl.maximum(0, (stop + 127) // 128), 0)
        return b, h, kh, first, nq, nk, tile, begin, blocks

    @triton.jit
    def _compact(mask, limit, width, stride, ids, CAP: tl.constexpr):
        # Kb can omit the final, implicitly enabled tile. Scan chunks in
        # ascending order to preserve the online-softmax evaluation order.
        SCAN: tl.constexpr = 256 if CAP > 256 else CAP
        if CAP == 1:
            tl.store(tle.gpu.local_ptr(ids, (0,)), 0)
            return tl.where((limit > 0) & (tl.load(mask) != 0), 1, 0)
        count = 0
        for start in tl.range(0, CAP, SCAN, num_stages=1):
            k = start + tl.arange(0, SCAN)
            enabled = tl.load(mask + k * stride, mask=k < tl.minimum(limit, width), other=0) != 0
            keep = enabled | ((k == width) & (k < limit))
            flags = keep.to(tl.int32)
            slot = count + tl.cumsum(flags, 0) - flags
            tl.store(tle.gpu.local_ptr(ids, (tl.minimum(slot, CAP - 1),)), k, mask=keep)
            count += tl.sum(flags, 0)
        return count

    @triton.jit
    def _produce(
        Q,
        QS,
        K,
        V,
        KS,
        cu,
        lengths,
        pages,
        mask,
        q,
        qs,
        k,
        vt,
        ks,
        ids,
        count,
        list_ready,
        q_done,
        qs_done,
        k_done,
        ks_done,
        v_done,
        k_free,
        v_free,
        producer_sync,
        pb,
        pp,
        mb,
        mh,
        mq,
        mk,
        mask_width,
        table_width,
        cache_pages,
        heads,
        kv_heads,
        q_tiles,
        total,
        PAGE: tl.constexpr,
        HND: tl.constexpr,
        TOKEN: tl.constexpr,
        MASKED: tl.constexpr,
        CAP: tl.constexpr,
        STAGES: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        N: tl.constexpr = 128 // PAGE
        b, h, kh, first, nq, nk, tile, begin, nblocks = _tile(cu, lengths, heads, kv_heads, q_tiles, total)
        for half in tl.static_range(2):
            offset = begin + half * 64
            tle.gpu.copy(Q, q.slot(half), [64, 128], [first + offset, h * 128], barrier=q_done[half])
            tle.gpu.copy(QS, qs.slot(half), [1, 64], [b * heads + h, offset], barrier=qs_done[half])

        if MASKED:
            row = mask + b * mb + h * mh + tl.maximum(tile, 0) * mq
            n = _compact(row, nblocks, mask_width, mk, ids, CAP)
            tl.store(tle.gpu.local_ptr(count, (0,)), n)
            tle.gpu.barrier_wait(producer_sync)
            tle.gpu.barrier_arrive(list_ready, phaseIdx=0)
            size = tl.load(tle.gpu.local_ptr(count, (0,)))
        else:
            size = nblocks
        rank = tl.program_id(1) if SPLITS > 1 else 0
        size = (size + SPLITS - 1 - rank) // SPLITS

        table = pages + b * pb
        num_pages = tl.minimum((nk + PAGE - 1) // PAGE, table_width)
        for step in tl.range(0, size, num_stages=1):
            # Stripe the active list so sparse and dense tiles share the same schedule.
            seq = step * SPLITS + rank
            block = tl.load(tle.gpu.local_ptr(ids, (seq,))) if MASKED else seq
            start = block * N
            stage, phase = step % STAGES, step // STAGES
            physical = ()
            for part in tl.static_range(N):
                index = tl.load(table + (start + part) * pp, mask=start + part < num_pages, other=-1)
                # TMA zero-fills out-of-bounds rows. Also suppress the
                # ordinary V load for missing or stale physical pages.
                physical += (tl.where((index >= 0) & (index < cache_pages), index, -1),)

            # The register loads are independent of both shared-memory
            # rings. Start them before waiting for the old K or V slot.
            values = ()
            for part in tl.static_range(N):
                valid = tl.where(physical[part] >= 0, nk - (start + part) * PAGE, 0)
                values += (_read_v(V, physical[part], kv_heads, kh, valid, PAGE, HND),)

            tle.gpu.barrier_wait(k_free[stage], phaseIdx=phase)
            for part in tl.static_range(N):
                page = physical[part]
                dest = tle.gpu.alloc(
                    [PAGE, 128], dtype=tl.float8e4nv, alias=k.slot(stage), alias_offset_bytes=part * PAGE * 128
                )
                if HND:
                    coord = [(page * kv_heads + kh) * PAGE, 0]
                else:
                    coord = [page * PAGE, kh * 128]
                tle.gpu.copy(K, dest, [PAGE, 128], coord, barrier=k_done[stage * N + part])
            if TOKEN:
                for part in tl.static_range(N):
                    target = tle.gpu.alloc(
                        [PAGE // 32, 32], dtype=tl.float32, alias=ks.slot(stage), alias_offset_bytes=part * PAGE * 4
                    )
                    tle.gpu.copy(
                        KS,
                        target,
                        [PAGE // 32, 32],
                        [physical[part] * (PAGE // 32), kh * 32],
                        barrier=ks_done[stage * N + part],
                    )

            tle.gpu.barrier_wait(v_free[stage], phaseIdx=phase)
            _put_v(values, vt.slot(stage), PAGE, not TOKEN and not MASKED)
            _publish_v()
            tle.gpu.barrier_wait(producer_sync)
            tle.gpu.barrier_arrive(v_done[stage], phaseIdx=phase)

    @triton.jit
    def _consume(
        O,
        out,
        kscale,
        vscale,
        cu,
        lengths,
        Lse,
        qrows,
        q,
        qs,
        k,
        vt,
        ks,
        ids,
        count,
        list_ready,
        q_done,
        qs_done,
        k_done,
        ks_done,
        v_done,
        k_free,
        v_free,
        stride_o,
        heads,
        kv_heads,
        q_tiles,
        total,
        HALF: tl.constexpr,
        PAGE: tl.constexpr,
        TOKEN: tl.constexpr,
        MASKED: tl.constexpr,
        STAGES: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        N: tl.constexpr = 128 // PAGE
        LOG_SCALE: tl.constexpr = 1.4426950408889634 / 11.313708498984761
        b, h, kh, first, nq, nk, tile, begin, nblocks = _tile(cu, lengths, heads, kv_heads, q_tiles, total)
        offset = begin + HALF * 64
        rows = tl.arange(0, 64)
        cols = tl.arange(0, 128)
        frontier = nk - nq + offset

        tle.gpu.barrier_wait(q_done[HALF], phaseIdx=0)
        tle.gpu.barrier_wait(qs_done[HALF], phaseIdx=0)
        if MASKED:
            tle.gpu.barrier_wait(list_ready, phaseIdx=0)
            size = tl.load(tle.gpu.local_ptr(count, (0,)))
        else:
            size = nblocks
        rank = tl.program_id(1) if SPLITS > 1 else 0
        size = (size + SPLITS - 1 - rank) // SPLITS

        scale = tl.load(tle.gpu.local_ptr(qs.slot(HALF), (rows * 0, rows))) * LOG_SCALE
        if not TOKEN:
            scale *= tl.load(kscale)
        # Delay the positive row multiplier until after the max reduction.
        # For signed or zero scale inputs apply it before masking instead.
        scale = tl.where(offset + rows < nq, scale, 1.0)
        positive = tl.min(scale, 0) > 0.0
        factor = tl.where(positive, scale, 1.0)
        maximum = tl.full((64,), -float("inf"), tl.float32)
        denominator = tl.zeros((64,), tl.float32)
        acc = tl.zeros((64, 128), tl.float32)

        for step in tl.range(0, size, num_stages=1):
            seq = step * SPLITS + rank
            block = tl.load(tle.gpu.local_ptr(ids, (seq,))) if MASKED else seq
            stage, phase = step % STAGES, step // STAGES
            for part in tl.static_range(N):
                tle.gpu.barrier_wait(k_done[stage * N + part], phaseIdx=phase)
            scores = tle.gpu.wgmma(q.slot(HALF), k.slot(stage), trans_b=True, out_dtype=tl.float32)
            if TOKEN:
                for part in tl.static_range(N):
                    tle.gpu.barrier_wait(ks_done[stage * N + part], phaseIdx=phase)
                key_scale = tl.load(tle.gpu.local_ptr(ks.slot(stage), (cols // 32, cols % 32)))
            scores = tle.gpu.wgmma_wait(0, scores)
            tle.gpu.barrier_arrive(k_free[stage], phaseIdx=phase)
            if TOKEN:
                scores *= key_scale[None, :]
            if not positive:
                scores *= scale[:, None]

            # Only a frontier tile needs a causal predicate. Writes from
            # padded query rows are suppressed in the epilogue.
            if block * 128 + 127 > frontier:
                keep = block * 128 + cols[None, :] <= frontier + rows[:, None]
                scores = tl.where(keep, scores, -float("inf"))

            new_max = tl.maximum(maximum, tl.max(scores, 1) * factor)
            safe = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(maximum - safe)
            # Keep the exact factor 2**8 in the FP32 normalizer as well as
            # the FP8 numerator. Fully masked rows keep zero probability.
            p = tl.exp2(scores * factor[:, None] + (8.0 - safe)[:, None])
            acc *= alpha[:, None]
            prob = p.to(tl.float8e4nv)
            tle.gpu.barrier_wait(v_done[stage], phaseIdx=phase)
            acc = tle.gpu.wgmma(prob, vt.slot(stage), acc, trans_b=True, out_dtype=tl.float32)
            denominator = denominator * alpha + tl.sum(p, 1)
            acc = tle.gpu.wgmma_wait(0, acc)
            tle.gpu.barrier_arrive(v_free[stage], phaseIdx=phase)
            maximum = new_max

        if SPLITS > 1:
            partial = rank * qrows + first + offset
            row_ids = (partial + rows) * heads + h
            tl.store(Lse + row_ids, maximum + tl.log2(denominator), mask=(tile >= 0) & (offset + rows < nq))
        else:
            partial = first + offset
        value_scale = tl.load(vscale + kh) if TOKEN else tl.load(vscale)
        inv = value_scale / tl.where(denominator > 0, denominator, 1.0)
        result = (acc * inv[:, None]).to(tl.bfloat16)
        if (tile >= 0) & (offset + 64 <= nq):
            O.store((partial, h * 128), result)
        else:
            address = out + (partial + rows[:, None]).to(tl.int64) * stride_o + h * 128 + cols[None, :]
            tl.store(address, result, mask=(tile >= 0) & (offset + rows[:, None] < nq))

    @triton.jit
    def _hy3_paged_prefill(
        Q,
        QS,
        K,
        V,
        KS,
        O,
        kscale,
        vscale,
        cu,
        pages,
        lengths,
        mask,
        out,
        pb,
        pp,
        mb,
        mh,
        mq,
        mk,
        stride_o,
        heads,
        kv_heads,
        mask_width,
        table_width,
        cache_pages,
        q_tiles,
        total,
        Lse,
        qrows,
        PAGE: tl.constexpr,
        HND: tl.constexpr,
        TOKEN: tl.constexpr,
        MASKED: tl.constexpr,
        CAP: tl.constexpr,
        STAGES: tl.constexpr,
        REGS: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        N: tl.constexpr = 128 // PAGE
        q = tle.gpu.alloc([2, 64, 128], dtype=tl.float8e4nv)
        qs = tle.gpu.alloc([2, 1, 64], dtype=tl.float32)
        k = tle.gpu.alloc([STAGES, 128, 128], dtype=tl.float8e4nv)
        ks = tle.gpu.alloc([STAGES, 4, 32], dtype=tl.float32)
        vt = tle.gpu.alloc([STAGES, 128, 128], dtype=tl.float8e4nv)
        # TLE 0.7.0 can fold a full-width local scatter to a contiguous
        # store, discarding prefix ranks. Make the backing allocation
        # larger than a scan chunk. TLE requires power-of-two extents.
        LIST: tl.constexpr = 2 * CAP if CAP <= 256 else CAP
        ids = tle.gpu.alloc([LIST], dtype=tl.int32, nv_mma_shared_layout=False)
        count = tle.gpu.alloc([1], dtype=tl.int32, nv_mma_shared_layout=False)
        list_ready = tle.gpu.alloc_barrier(arrive_count=1)
        q_done = tle.gpu.alloc_barriers(num_barriers=2, arrive_count=1, expect_bytes=64 * 128)
        qs_done = tle.gpu.alloc_barriers(num_barriers=2, arrive_count=1, expect_bytes=64 * 4)
        k_done = tle.gpu.alloc_barriers(num_barriers=STAGES * N, arrive_count=1, expect_bytes=PAGE * 128)
        ks_done = tle.gpu.alloc_barriers(num_barriers=STAGES * N, arrive_count=1, expect_bytes=PAGE * 4)
        v_done = tle.gpu.alloc_barriers(num_barriers=STAGES, arrive_count=1)
        k_free = tle.gpu.alloc_barriers(num_barriers=STAGES, arrive_count=2, init=tle.gpu.READY)
        v_free = tle.gpu.alloc_barriers(num_barriers=STAGES, arrive_count=2, init=tle.gpu.READY)
        producer_sync = tle.gpu.alloc_barrier(arrive_count=128)

        shared = (q, qs, k, vt, ks, ids, count, list_ready, q_done, qs_done, k_done, ks_done, v_done, k_free, v_free)
        common = (
            (O, out, kscale, vscale, cu, lengths, Lse, qrows) + shared + (stride_o, heads, kv_heads, q_tiles, total)
        )
        produce = (
            (Q, QS, K, V, KS, cu, lengths, pages, mask)
            + shared
            + (
                producer_sync,
                pb,
                pp,
                mb,
                mh,
                mq,
                mk,
                mask_width,
                table_width,
                cache_pages,
                heads,
                kv_heads,
                q_tiles,
                total,
            )
        )
        tle.gpu.warp_specialize(
            [
                (_produce, produce + (PAGE, HND, TOKEN, MASKED, CAP, STAGES, SPLITS)),
                (_consume, common + (0, PAGE, TOKEN, MASKED, STAGES, SPLITS)),
                (_consume, common + (1, PAGE, TOKEN, MASKED, STAGES, SPLITS)),
            ],
            [4, 4],
            [REGS, REGS],
        )

    @triton.jit
    def _merge_prefill(Parts, Lse, O, rows, SPLITS: tl.constexpr):
        row = tl.program_id(0)
        offsets = row + tl.arange(0, SPLITS) * rows
        d = tl.arange(0, 128)
        stats = tl.load(Lse + offsets)
        peak = tl.max(stats, 0)
        safe = tl.where(peak == -float("inf"), 0.0, peak)
        weights = tl.exp2(stats - safe)
        z = tl.sum(weights, 0)
        partials = tl.load(Parts + offsets[:, None] * 128 + d[None, :])
        value = tl.sum(partials.to(tl.float32) * weights[:, None], 0)
        tl.store(O + row * 128 + d, value / tl.where(z > 0.0, z, 1.0))


def _split_count(total_tiles: int, block_limit: int, num_sms: int) -> int:
    # Fill otherwise idle SMs while keeping at least 16 logical KV tiles per split.
    limit = min(16, num_sms // total_tiles, block_limit // 16)
    return 1 if limit < 2 else 1 << (limit.bit_length() - 1)


def _attention_with_kvcache_blocksparse_prefill_fp8_hopper_impl(
    q: torch.Tensor,
    kcache: torch.Tensor,
    vcache: torch.Tensor,
    qscale: torch.Tensor,
    kscale: torch.Tensor,
    vscale: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block_ids: torch.Tensor,
    seqlens_kvcache: torch.Tensor,
    max_seqlens_q: int,
    quant_type=1,
    block_mask: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    *,
    sparsity_bucket: int | None = None,
) -> torch.Tensor:
    """Run the selected SM90 TLE-Struct/TMA implementation.

    Capability checks are performed by the public selector before this
    implementation is entered.
    """
    quant_type_value = _quant_type_value(quant_type)
    _check_inputs(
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
        quant_type_value,
        block_mask,
        output,
    )

    launch = _prepare_launch_context(
        q,
        kcache,
        kscale,
        block_ids,
        max_seqlens_q,
        quant_type_value,
        block_mask,
        output,
        sparsity_bucket,
    )
    output = launch.output
    kscale_kernel = launch.kscale
    num_batch = launch.num_batch
    num_head_q = launch.num_head_q
    num_head_kv = launch.num_head_kv
    page_size = launch.page_size
    kv_layout = launch.kv_layout
    if q.shape[0] == 0 or num_head_q == 0:
        return output
    if kcache.shape[0] == 0 or launch.max_kv_tokens == 0:
        return output.zero_()

    num_q_tiles = triton.cdiv(max_seqlens_q, _BLOCK_M)
    total_tiles = num_q_tiles * num_head_q * num_batch
    capacity = 1
    tiles = triton.cdiv(launch.max_kv_tokens, _BLOCK_N)
    if launch.has_mask:
        tiles = min(tiles, launch.num_mask_kv_tiles + 1)
        capacity = triton.next_power_of_2(tiles)
        if capacity > 16384:
            # Keep list storage at or below 64 KiB per CTA, including on oversized page tables.
            return attention_with_kvcache_blocksparse_prefill_fp8_triton(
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
                quant_type,
                block_mask,
                output,
                sparsity_bucket=sparsity_bucket,
            )
    splits = 1
    if tiles >= 32:
        sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
        splits = _split_count(total_tiles, tiles, sm_count)
    if splits > 1:
        partials = torch.empty((splits * q.shape[0], num_head_q, 128), device=q.device, dtype=torch.bfloat16)
        lse = torch.empty((splits * q.shape[0], num_head_q), device=q.device, dtype=torch.float32)
    else:
        partials = output
        lse = vscale

    # A metadata view with a non-unit stride must still be interpreted by logical index.
    cu_seqlens_q = cu_seqlens_q.contiguous()
    seqlens_kvcache = seqlens_kvcache.contiguous()
    vscale = vscale.contiguous()
    desc_q = TensorDescriptor(
        q,
        shape=[q.shape[0], num_head_q * _HEAD_DIM],
        strides=[q.stride(0), 1],
        block_shape=[_BLOCK_M // 2, _HEAD_DIM],
    )
    desc_qs = TensorDescriptor(
        qscale,
        shape=[num_batch * num_head_q, qscale.shape[2]],
        strides=[qscale.stride(1), 1],
        block_shape=[1, _BLOCK_M // 2],
    )
    # A contiguous singleton view can have any leading stride. Both the
    # TMA store and the tail store must address the actual destination,
    # including when the user's output is replaced by split scratch.
    row_stride = partials.stride(0) if partials.shape[0] > 1 else num_head_q * _HEAD_DIM
    desc_o = TensorDescriptor(
        partials,
        shape=[partials.shape[0], num_head_q * _HEAD_DIM],
        strides=[row_stride, 1],
        block_shape=[_BLOCK_M // 2, _HEAD_DIM],
    )
    if kv_layout == 0:
        cache_desc_shape = [
            kcache.shape[0] * page_size,
            num_head_kv * _HEAD_DIM,
        ]
    else:
        cache_desc_shape = [
            kcache.shape[0] * num_head_kv * page_size,
            _HEAD_DIM,
        ]
    desc_k = TensorDescriptor(
        kcache,
        shape=cache_desc_shape,
        strides=[kcache.stride(1), 1],
        block_shape=[page_size, _HEAD_DIM],
    )
    scale_groups_per_page = page_size // 32
    if quant_type_value == 0:
        desc_ks = TensorDescriptor(
            kscale_kernel,
            shape=[
                kcache.shape[0] * scale_groups_per_page,
                num_head_kv * 32,
            ],
            strides=[kscale_kernel.stride(1), 1],
            block_shape=[scale_groups_per_page, 32],
        )
    else:
        # The per-tensor specialization removes every use of this descriptor;
        # supply a valid descriptor type so the kernel signature stays uniform.
        desc_ks = TensorDescriptor(
            kcache,
            shape=cache_desc_shape,
            strides=[kcache.stride(1), 1],
            block_shape=[scale_groups_per_page, 32],
        )

    # Two slots leave space for K scales. Scalar K/V quantization has
    # enough room for a deeper ring without spilling the producer.
    stages = 4 if quant_type_value == 1 and capacity <= 8192 and tiles >= 8 * splits else 2
    _hy3_paged_prefill[(total_tiles, splits)](
        desc_q,
        desc_qs,
        desc_k,
        vcache,
        desc_ks,
        desc_o,
        kscale_kernel,
        vscale,
        cu_seqlens_q,
        block_ids,
        seqlens_kvcache,
        launch.mask_arg,
        partials,
        *block_ids.stride(),
        *launch.mask_strides,
        row_stride,
        num_head_q,
        num_head_kv,
        launch.num_mask_kv_tiles,
        block_ids.shape[1],
        kcache.shape[0],
        num_q_tiles,
        total_tiles,
        lse,
        q.shape[0],
        PAGE=page_size,
        HND=bool(kv_layout),
        TOKEN=quant_type_value == 0,
        MASKED=launch.has_mask,
        CAP=capacity,
        SPLITS=splits,
        STAGES=stages,
        REGS=208 if quant_type_value == 0 else 192,
        num_warps=4,
        num_stages=2,
    )
    if splits > 1:
        rows = q.shape[0] * num_head_q
        _merge_prefill[(rows,)](partials, lse, output, rows, splits, num_warps=1 if splits <= 8 else 2, num_stages=1)
    return output


def _hopper_prefill_available(device: torch.device) -> bool:
    """Return whether the Hopper implementation may be entered."""
    return _HAS_TLE_HOPPER and device.type == "cuda" and is_sm90_device(device)


def _hopper_prefill_layout_compatible(
    q: torch.Tensor,
    kcache: torch.Tensor,
    vcache: torch.Tensor,
    qscale: torch.Tensor,
    kscale: torch.Tensor,
    output: torch.Tensor | None,
    max_seqlens_q: int,
    quant_type: object,
) -> bool:
    """Check TMA layout requirements before entering the Hopper implementation."""
    try:
        quant_type_value = _quant_type_value(quant_type)
        if q.ndim != 3 or q.stride(2) != 1 or q.stride(1) != _HEAD_DIM:
            return False
        if output is not None and (output.ndim != 3 or output.stride(2) != 1 or output.stride(1) != _HEAD_DIM):
            return False
        # TMA base addresses and row strides must be 16-byte aligned.
        tensors = (q, kcache, vcache, qscale)
        if quant_type_value == 0:
            tensors += (kscale,)
        if output is not None:
            tensors += (output,)
        if any(t.data_ptr() % 16 for t in tensors) or q.stride(0) % 16:
            return False
        if qscale.ndim != 3:
            return False
        expected_qs_strides = (
            q.shape[1] * qscale.shape[2],
            qscale.shape[2],
            1,
        )
        if qscale.shape[2] < max_seqlens_q or qscale.shape[2] % 4 != 0 or tuple(qscale.stride()) != expected_qs_strides:
            return False
        if kcache.ndim != 4 or vcache.ndim != 4:
            return False
        page_size = kcache.shape[1]
        num_head_kv = kcache.shape[2]
        kv_layout = int(kcache.stride(1) < kcache.stride(2))
        expected_nhd = (
            page_size * num_head_kv * _HEAD_DIM,
            num_head_kv * _HEAD_DIM,
            _HEAD_DIM,
            1,
        )
        expected_hnd = (
            num_head_kv * page_size * _HEAD_DIM,
            _HEAD_DIM,
            page_size * _HEAD_DIM,
            1,
        )
        expected_cache_strides = expected_hnd if kv_layout else expected_nhd
        if tuple(kcache.stride()) != expected_cache_strides or tuple(vcache.stride()) != expected_cache_strides:
            return False
        if quant_type_value == 0:
            if kscale.element_size() == 1:
                if kscale.shape[-1] % 4 != 0:
                    return False
                kscale = kscale.view(torch.float32)
            scale_groups_per_page = page_size // 32
            expected_shape = (kcache.shape[0], scale_groups_per_page, num_head_kv, 32)
            expected_strides = (
                scale_groups_per_page * num_head_kv * 32,
                num_head_kv * 32,
                32,
                1,
            )
            if tuple(kscale.shape) != expected_shape or tuple(kscale.stride()) != expected_strides:
                return False
    except (IndexError, RuntimeError, TypeError, ValueError):
        return False
    return True


def _hopper_prefill_compatible(
    q: torch.Tensor,
    kcache: torch.Tensor,
    vcache: torch.Tensor,
    qscale: torch.Tensor,
    kscale: torch.Tensor,
    output: torch.Tensor | None,
    max_seqlens_q: int,
    quant_type: object,
) -> bool:
    return _hopper_prefill_available(q.device) and _hopper_prefill_layout_compatible(
        q,
        kcache,
        vcache,
        qscale,
        kscale,
        output,
        max_seqlens_q,
        quant_type,
    )


def attention_with_kvcache_blocksparse_prefill_fp8_hopper(
    q: torch.Tensor,
    kcache: torch.Tensor,
    vcache: torch.Tensor,
    qscale: torch.Tensor,
    kscale: torch.Tensor,
    vscale: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block_ids: torch.Tensor,
    seqlens_kvcache: torch.Tensor,
    max_seqlens_q: int,
    quant_type=1,
    block_mask: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    *,
    sparsity_bucket: int | None = None,
) -> torch.Tensor:
    """Select Hopper BSA when available, otherwise use portable Triton."""
    if not _hopper_prefill_compatible(q, kcache, vcache, qscale, kscale, output, max_seqlens_q, quant_type):
        return attention_with_kvcache_blocksparse_prefill_fp8_triton(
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
            quant_type,
            block_mask,
            output,
            sparsity_bucket=sparsity_bucket,
        )
    with torch.cuda.device(q.device):
        return _attention_with_kvcache_blocksparse_prefill_fp8_hopper_impl(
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
            quant_type,
            block_mask,
            output,
            sparsity_bucket=sparsity_bucket,
        )


attention_with_kvcache_blocksparse_prefill_fp8_tle = attention_with_kvcache_blocksparse_prefill_fp8_hopper


def attention_with_kvcache_blocksparse_prefill_fp8(
    q: torch.Tensor,
    kcache: torch.Tensor,
    vcache: torch.Tensor,
    qscale: torch.Tensor,
    kscale: torch.Tensor,
    vscale: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block_ids: torch.Tensor,
    seqlens_kvcache: torch.Tensor,
    max_seqlens_q: int,
    quant_type=1,
    block_mask: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    *,
    sparsity_bucket: int | None = None,
) -> torch.Tensor:
    """Select the SM90 implementation before launch and propagate kernel errors."""
    return attention_with_kvcache_blocksparse_prefill_fp8_hopper(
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
        quant_type,
        block_mask,
        output,
        sparsity_bucket=sparsity_bucket,
    )
