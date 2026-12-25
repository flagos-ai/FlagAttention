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

"""C550 BF16 decode with independent MTP task maps and ordered split-K accumulation."""

from dataclasses import replace

import torch
import triton
import triton.language as tl

from flag_attn.hpc_ops_attention.decode import PureTritonMTPWorkspace
from flag_attn.hpc_ops_attention.decode.assign_task import (
    PURE_TRITON_TASK_STRIDE,
    PURE_TRITON_TILE_N,
    assign_pure_triton_task_map_kernel,
    launch_pure_triton_task_map,
)
from flag_attn.hpc_ops_attention.decode.inputs import BLOCK_SIZE, DynamicBF16Inputs

_TASK_STRIDE = tl.constexpr(PURE_TRITON_TASK_STRIDE)


@triton.jit
def _select_ptr(ptrs, index):
    ptr = ptrs[0]
    for i in tl.static_range(1, len(ptrs)):
        ptr = tl.where(index == i, ptrs[i], ptr)
    return ptr


@triton.jit
def _task_base(worker, MAX_TASKS: tl.constexpr, INDEX: tl.constexpr):
    # The map stores int32 fields, but its slot offsets can exceed 2**31 elements.
    return (worker * tl.full((), MAX_TASKS, INDEX) + 1) * _TASK_STRIDE


@triton.jit
def _assign_worker(
    LENGTHS, TASK_MAP, worker, shift,
    BATCH: tl.constexpr, HEADS: tl.constexpr, WORKERS: tl.constexpr,
    TILE: tl.constexpr, MIN_TILES: tl.constexpr, MAX_TASKS: tl.constexpr,
    SCHED_INTS: tl.constexpr, JOBS: tl.constexpr, LENS_STRIDE: tl.constexpr,
    INDEX: tl.constexpr, EXTRA_CTAS: tl.constexpr = False,
):
    # Intersect each worker's tile range with jobs in KV-head-major order.
    job = tl.arange(0, JOBS)
    valid = job < HEADS * BATCH
    lengths = tl.load(LENGTHS + (job % BATCH).to(tl.int64) * LENS_STRIDE, mask=valid, other=0)
    lengths = tl.where(valid, lengths - shift, 0)
    tiles = tl.cdiv(lengths, TILE)
    ends = tl.cumsum(tiles, axis=0)
    starts = ends - tiles
    quota = tl.maximum(tl.cdiv(tl.sum(tiles, axis=0), WORKERS), MIN_TILES)
    left = worker * quota
    right = left + quota
    lo = tl.maximum(left, starts)
    hi = tl.minimum(right, ends)
    active = hi > lo
    rank = tl.cumsum(active.to(tl.int32), axis=0) - 1
    offset = (lo - starts) * TILE
    n = tl.minimum(lengths - offset, (hi - lo) * TILE)
    first_worker = starts // quota
    start = _task_base(worker, MAX_TASKS, INDEX)
    task = TASK_MAP + start + rank * _TASK_STRIDE
    tl.store(task, job // BATCH, mask=active)
    tl.store(task + 1, job % BATCH, mask=active)
    tl.store(task + 2, worker - first_worker, mask=active)
    tl.store(task + 3, offset, mask=active)
    tl.store(task + 4, n, mask=active)
    tl.store(task + 5, n, mask=active)
    tl.store(task + 6, hi - lo, mask=active)
    tl.store(task + 7, n // TILE, mask=active)
    tl.store(task + 8, hi == ends, mask=active)
    tl.store(task + 9, 0, mask=active)
    tl.store(task + 10, 0, mask=active)
    tl.store(task + 11, 0, mask=active)
    terminator = TASK_MAP + start + tl.sum(active.to(tl.int32), axis=0) * _TASK_STRIDE
    # Extra CTAs have no task-map slots, including terminators.
    if not EXTRA_CTAS or worker < WORKERS:
        tl.store(terminator, -1)
        tl.store(terminator + 1, -1)
    if worker == 0:
        tl.store(TASK_MAP, quota + 1)
        tl.store(TASK_MAP + 1, WORKERS)
        tl.store(TASK_MAP + 2, HEADS)
        tl.store(TASK_MAP + 3, BATCH)
        tl.store(TASK_MAP + 4, SCHED_INTS * 4)
        counts = TASK_MAP + _task_base(WORKERS, MAX_TASKS, INDEX)
        # Empty rows retain the previous split count, initially -1.
        splits = tl.cdiv(ends, quota) - first_worker
        tl.store(counts + job, splits, mask=valid & (tiles > 0))
    return active, rank, first_worker, offset, n, starts, quota


@triton.jit
def _build_task_map(
    LENGTHS, TASK_MAP, FIRST_SHIFT: tl.constexpr, LENS_STRIDE: tl.constexpr,
    BATCH: tl.constexpr, HEADS: tl.constexpr, WORKERS: tl.constexpr,
    TILE: tl.constexpr, MIN_TILES: tl.constexpr, MAX_TASKS: tl.constexpr,
    SCHED_INTS: tl.constexpr, JOBS: tl.constexpr, WIDE: tl.constexpr,
):
    worker = tl.program_id(0)
    token = tl.program_id(1)
    # The causal shift is relative to the full MTP request, including the tail group.
    shift = FIRST_SHIFT - token if FIRST_SHIFT else 0
    task_map = _select_ptr(TASK_MAP, token)
    _assign_worker(
        LENGTHS, task_map, worker, shift, BATCH, HEADS, WORKERS, TILE, MIN_TILES, MAX_TASKS,
        SCHED_INTS, JOBS, LENS_STRIDE, tl.int64 if WIDE else tl.int32,
    )


@triton.jit
def _build_wide_task_map(
    LENGTHS, TASK_MAP, BATCH: tl.constexpr, HEADS: tl.constexpr, WORKERS: tl.constexpr,
    MIN_PROCESS_LEN: tl.constexpr, MAX_TASKS: tl.constexpr, SCHED_INTS: tl.constexpr,
):
    # Widen the row stride before the portable scheduler multiplies it by the CTA id.
    assign_pure_triton_task_map_kernel(
        LENGTHS, TASK_MAP, BATCH, HEADS, WORKERS, MIN_PROCESS_LEN, tl.full((), MAX_TASKS, tl.int64), SCHED_INTS,
    )


@triton.jit
def _materialize_lengths(
    LENGTHS, EFFECTIVE, FIRST_SHIFT, BATCH, LENS_STRIDE, BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.program_id(1)
    length = tl.load(LENGTHS + idx.to(tl.int64) * LENS_STRIDE, mask=idx < BATCH, other=0)
    tl.store(EFFECTIVE + token * BATCH + idx, length - (FIRST_SHIFT - token), mask=idx < BATCH)


def _schedule(lengths, workspace, hkv, *, other_maps=(), first_shift=0):
    batch = lengths.numel()
    lens_stride = lengths.stride(0)
    maps = (workspace.task_map, *other_maps)
    wide = any(t.untyped_storage().nbytes() >= (1 << 32) for t in maps)
    jobs = triton.next_power_of_2(batch * hkv)
    if jobs > 1024:
        if first_shift or lens_stride != 1:
            effective = lengths.new_empty((len(maps), batch))
            _materialize_lengths[(triton.cdiv(batch, 256), len(maps))](
                lengths, effective, first_shift, batch, lens_stride, BLOCK=256,
            )
        else:
            effective = (lengths,)
        for i, task_map in enumerate(maps):
            if wide:
                _build_wide_task_map[(1,)](
                    effective[i], task_map, batch, hkv, workspace.num_ctas, workspace.min_process_len,
                    workspace.max_tasks, workspace.sched_ints, num_warps=1, num_stages=1, scenario="noaddropt",
                )
                continue
            launch_pure_triton_task_map(
                effective[i], task_map, num_head_kv=hkv, num_ctas=workspace.num_ctas,
                min_process_len=workspace.min_process_len, max_tasks=workspace.max_tasks,
                sched_ints=workspace.sched_ints,
            )
        return maps
    _build_task_map[(workspace.num_ctas, len(maps))](
        lengths, maps, first_shift, lens_stride, batch, hkv, workspace.num_ctas,
        PURE_TRITON_TILE_N, max(1, workspace.min_process_len // PURE_TRITON_TILE_N),
        workspace.max_tasks, workspace.sched_ints, jobs, wide,
        num_warps=1 if jobs <= 64 else 4, num_stages=1, scenario="noaddropt" if wide else "",
    )
    return maps


@triton.jit
def _ordered_combine(
    partial_ptr, lse_ptr, n_chunks,
    SO_SC: tl.constexpr, SL_SC: tl.constexpr, D: tl.constexpr, NUM_CTAS: tl.constexpr, INDEX: tl.constexpr,
):
    # Keep the portable FP32 accumulation order even when unrolling.
    chunks = tl.arange(0, NUM_CTAS).to(INDEX)
    values = tl.load(lse_ptr + chunks * SL_SC, mask=chunks < n_chunks, other=-float("inf"))
    max_lse = tl.max(values, axis=0)
    safe_max = tl.where(max_lse == -float("inf"), 0.0, max_lse)
    denom = tl.zeros((), tl.float32)
    out = tl.zeros((D,), tl.float32)
    chunk = tl.full((), 0, INDEX)
    while chunk + 8 <= n_chunks:
        for j in tl.static_range(8):
            value = tl.load(lse_ptr + (chunk + j) * SL_SC)
            partial = tl.load(partial_ptr + (chunk + j) * SO_SC)
            weight = tl.exp(value - safe_max)
            out += weight * partial
            denom += weight
        chunk += 8
    while chunk < n_chunks:
        value = tl.load(lse_ptr + chunk * SL_SC)
        partial = tl.load(partial_ptr + chunk * SO_SC)
        weight = tl.exp(value - safe_max)
        out += weight * partial
        denom += weight
        chunk += 1
    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    return tl.where(denom > 0.0, out / safe_denom, 0.0)


@triton.jit
def _masked_first_pv(v, operand, pv, local_n, length, upper):
    # Mask V for the earlier token too, since zero times NaN still propagates.
    masked = tl.where(local_n[None, :] < length, v, tl.full((), 0.0, v.dtype))
    first = tl.dot(masked, tl.trans(operand), out_dtype=tl.float32)
    return tl.where(upper[None, :], pv, first)


@triton.jit
def _metax_decode_splitk_kernel(
    Q, K, V, BLOCK_IDS, TASK_MAP, SPLIT_OUT, SPLIT_LSE,
    LENGTHS, INLINE: tl.constexpr, SPLIT_D: tl.constexpr, PAIR: tl.constexpr,
    DIRECT, O_SB: tl.constexpr, O_SH: tl.constexpr, O_SD: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr, GROUP_M: tl.constexpr, D: tl.constexpr,
    PAGE_SIZE: tl.constexpr, MAX_BLOCKS: tl.constexpr, MAX_TASKS: tl.constexpr,
    BLOCK_N: tl.constexpr, WIDE: tl.constexpr, IDS_SB: tl.constexpr, IDS_SP: tl.constexpr,
    Q_SB: tl.constexpr, Q_SH: tl.constexpr, Q_SD: tl.constexpr,
    K_SBLOCK: tl.constexpr, K_STOKEN: tl.constexpr, K_SHEAD: tl.constexpr, K_SD: tl.constexpr,
    V_SBLOCK: tl.constexpr, V_STOKEN: tl.constexpr, V_SHEAD: tl.constexpr, V_SD: tl.constexpr,
    SO_SB: tl.constexpr, SO_SC: tl.constexpr, SO_SH: tl.constexpr,
    SL_SB: tl.constexpr, SL_SC: tl.constexpr, SL_SK: tl.constexpr, SL_SH: tl.constexpr,
):
    tl.static_assert(PAGE_SIZE == BLOCK_N)
    if PAIR:
        tl.static_assert(HEADS_PER_GROUP == 8 and GROUP_M == 16 and SPLIT_D)
        nt: tl.constexpr = len(Q)
        primaries: tl.constexpr = (nt + 1) // 2
        workers = tl.num_programs(0) // nt
        pid = tl.program_id(0)
        right = pid >= workers * primaries
        idx = tl.where(right, pid - workers * primaries, pid)
        width = tl.where(right, nt // 2, primaries)
        token = 2 * (idx % width) + right.to(tl.int32)
        cta = idx // width
        mate = token ^ 1
        peer_live = mate < nt
        peer_map = _select_ptr(TASK_MAP, mate)
        q_peer = _select_ptr(Q, mate)
        out_peer = _select_ptr(SPLIT_OUT, mate)
        lse_peer = _select_ptr(SPLIT_LSE, mate)
    else:
        token = tl.program_id(0) % len(Q)
        cta = tl.program_id(0) // len(Q)
    Q = _select_ptr(Q, token)
    TASK_MAP = _select_ptr(TASK_MAP, token)
    SPLIT_OUT = _select_ptr(SPLIT_OUT, token)
    SPLIT_LSE = _select_ptr(SPLIT_LSE, token)
    group_block = tl.program_id(1)
    offs_h = group_block * GROUP_M + tl.arange(0, GROUP_M)
    if PAIR:
        upper = offs_h >= HEADS_PER_GROUP
        offs_h = offs_h % HEADS_PER_GROUP
    else:
        valid_h = offs_h < HEADS_PER_GROUP
    TILE_D: tl.constexpr = D // 2 if SPLIT_D else D
    INDEX: tl.constexpr = tl.int64 if WIDE else tl.int32
    offs_d = tl.arange(0, TILE_D).to(INDEX)
    offs_n = tl.arange(0, BLOCK_N)
    dot_scale = tl.rsqrt(tl.full((), D, tl.float32))
    SINGLE_PASS: tl.constexpr = False if INLINE is None else INLINE[5]
    if INLINE is not None:
        BATCH: tl.constexpr = INLINE[0]
        WORKERS: tl.constexpr = INLINE[1]
        MIN_TILES: tl.constexpr = INLINE[2]
        SCHED_INTS: tl.constexpr = INLINE[3]
        JOBS: tl.constexpr = INLINE[4]
        LENS_STRIDE: tl.constexpr = INLINE[6]
        assigned, rank, first, starts, sizes, tile_begins, quota = _assign_worker(
            LENGTHS, TASK_MAP, cta, 0, BATCH, 1, WORKERS, BLOCK_N, MIN_TILES, MAX_TASKS, SCHED_INTS, JOBS,
            LENS_STRIDE, INDEX, EXTRA_CTAS=SINGLE_PASS,
        )
        if SINGLE_PASS:
            # Extra CTAs own split zero of jobs starting inside a worker's tile range.
            jobs = tl.arange(0, JOBS)
            primary = assigned & (rank == 0)
            if cta < WORKERS:
                job = tl.max(tl.where(primary, jobs, 0), axis=0)
                part = tl.max(tl.where(primary, cta - first, 0), axis=0)
                begin = tl.max(tl.where(primary, starts, 0), axis=0)
                length = tl.max(tl.where(primary, sizes, 0), axis=0)
            else:
                job = cta - WORKERS
                part = 0
                begin = 0
                gap = tl.max(tl.where(jobs == job, tile_begins, 0), axis=0) % quota
                n = tl.load(LENGTHS + job.to(tl.int64) * LENS_STRIDE)
                length = tl.where(gap > 0, tl.minimum(n, (quota - gap) * BLOCK_N), 0)
            if length <= 0:
                return
            limit = 1
        elif DIRECT is not None:
            tl.static_assert(not SPLIT_D and MAX_BLOCKS <= MIN_TILES)
            # A sequence no longer than one quota can cross at most one worker boundary.
            first_tile = tl.max(tl.where(tl.arange(0, JOBS) == cta, tile_begins, 0), axis=0)
            span = (quota - first_tile % quota) * BLOCK_N
            length = tl.load(LENGTHS + cta.to(tl.int64) * LENS_STRIDE, mask=cta < BATCH, other=0)
            limit = (length > 0).to(tl.int32) + (length > span).to(tl.int32)
            result = tl.zeros((GROUP_M, TILE_D), tl.float32)
            last_lse = tl.full((GROUP_M,), -float("inf"), tl.float32)
        else:
            limit = tl.sum(assigned.to(tl.int32), axis=0)
    else:
        limit = MAX_TASKS
    slot = 0
    has_task = True
    while (slot < limit) & has_task:
        if DIRECT is not None:
            hkv = 0
            batch = cta
            chunk = slot
            seq_start = chunk * span
            seq_len = tl.where(slot == 0, tl.minimum(length, span), length - span)
        elif SINGLE_PASS:
            hkv = 0
            batch = job
            chunk = part
            seq_start = begin
            seq_len = length
        elif INLINE is not None:
            keep = assigned & (rank == slot)
            hkv = 0
            batch = tl.max(tl.where(keep, tl.arange(0, JOBS), 0), axis=0)
            chunk = tl.max(tl.where(keep, cta - first, 0), axis=0)
            seq_start = tl.max(tl.where(keep, starts, 0), axis=0)
            seq_len = tl.max(tl.where(keep, sizes, 0), axis=0)
        else:
            task = _task_base(cta, MAX_TASKS, INDEX) + slot * _TASK_STRIDE
            hkv = tl.load(TASK_MAP + task)
            batch = tl.load(TASK_MAP + task + 1)
            has_task = hkv >= 0
        compute = has_task
        if PAIR:
            # Slots after the peer's terminator may be stale.
            peer_head = tl.load(peer_map + task, mask=peer_live, other=-1)
            peer_live = peer_live & (peer_head >= 0)
            chunk = tl.load(TASK_MAP + task + 2)
            seq_start = tl.load(TASK_MAP + task + 3)
            own = tl.load(TASK_MAP + task + 4, mask=has_task, other=0)
            other = tl.load(peer_map + task + 4, mask=peer_live, other=0)
            same = peer_live & (peer_head == hkv) & (tl.load(peer_map + task + 1) == batch)
            same = same & (tl.load(peer_map + task + 2) == chunk) & (tl.load(peer_map + task + 3) == seq_start)
            gap = tl.where(right, own - other, other - own)
            same = same & ((gap == 0) | ((gap == 1) & (tl.minimum(own, other) % BLOCK_N != 0)))
            # On a match only the earlier CTA writes both tokens.
            compute = has_task & ((~right) | (~same))
        if compute:
            if PAIR:
                seq_len = tl.where(same, other, own)
                row_lengths = tl.where(upper, seq_len, own)
                valid_h = (~upper) | same
            elif INLINE is None:
                chunk = tl.load(TASK_MAP + task + 2)
                seq_start = tl.load(TASK_MAP + task + 3)
                seq_len = tl.load(TASK_MAP + task + 4)
            hq = hkv * HEADS_PER_GROUP + offs_h
            batch_idx = batch.to(INDEX)
            kv_head = hkv.to(INDEX) if INLINE is None else 0
            q_offset = batch_idx * Q_SB + hq.to(INDEX) * Q_SH
            q_rows = Q + q_offset
            if PAIR:
                q_rows = tl.where(upper, q_peer + q_offset, q_rows)
            q = tl.load(q_rows[:, None] + offs_d[None, :] * Q_SD, mask=valid_h[:, None], other=0)
            if SPLIT_D:
                q_hi = tl.load(
                    q_rows[:, None] + (TILE_D + offs_d[None, :]) * Q_SD, mask=valid_h[:, None], other=0
                )
            m_i = tl.full((GROUP_M,), -float("inf"), tl.float32)
            l_i = tl.zeros((GROUP_M,), tl.float32)
            acc_t = tl.zeros((TILE_D, GROUP_M), tl.float32)
            if SPLIT_D:
                acc_hi = tl.zeros((TILE_D, GROUP_M), tl.float32)
            start = 0
            while start < seq_len:
                for j in tl.static_range(4 if SINGLE_PASS else 1):
                    if j == 0 or start < seq_len:
                        local_n = start + offs_n
                        page = (seq_start + start) // PAGE_SIZE
                        pos = offs_n.to(INDEX)
                        valid_n = local_n < seq_len
                        page_ptr = BLOCK_IDS + batch_idx * IDS_SB + page.to(INDEX) * IDS_SP
                        physical = tl.load(page_ptr).to(tl.int64)
                        k_rows = K + physical * K_SBLOCK + pos * K_STOKEN + kv_head * K_SHEAD
                        v_rows = V + physical * V_SBLOCK + pos * V_STOKEN + kv_head * V_SHEAD
                        k = tl.load(k_rows[:, None] + offs_d[None, :] * K_SD, mask=valid_n[:, None], other=0)
                        if DIRECT is not None:
                            v_t = tl.load(v_rows[None, :] + offs_d[:, None] * V_SD, mask=valid_n[None, :], other=0)
                        dot = tl.dot(k, tl.trans(q))
                        if SPLIT_D:
                            k_hi = tl.load(
                                k_rows[:, None] + (offs_d[None, :] + TILE_D) * K_SD, mask=valid_n[:, None], other=0
                            )
                            v_t = tl.load(v_rows[None, :] + offs_d[:, None] * V_SD, mask=valid_n[None, :], other=0)
                            dot = tl.dot(k_hi, tl.trans(q_hi), dot)
                        scores = tl.trans(dot)
                        scores *= dot_scale
                        if PAIR:
                            valid = valid_h[:, None] & (local_n[None, :] < row_lengths[:, None])
                        else:
                            valid = valid_h[:, None] & valid_n[None, :]
                        scores = tl.where(valid, scores, -float("inf"))
                        if INLINE is not None and not SPLIT_D and DIRECT is None:
                            v_t = tl.load(v_rows[None, :] + offs_d[:, None] * V_SD, mask=valid_n[None, :], other=0)
                        tile_max = tl.max(scores, axis=1)
                        m_new = tl.maximum(m_i, tile_max)
                        active = m_new != -float("inf")
                        safe_new = tl.where(active, m_new, 0.0)
                        safe_old = tl.where(m_i == -float("inf"), safe_new, m_i)
                        p = tl.where(active[:, None], tl.exp(scores - safe_new[:, None]), 0.0)
                        alpha = tl.where(active, tl.exp(safe_old - safe_new), 0.0)
                        l_i = l_i * alpha + tl.sum(p, axis=1)
                        if INLINE is None and not SPLIT_D:
                            v_t = tl.load(v_rows[None, :] + offs_d[:, None] * V_SD, mask=valid_n[None, :], other=0)
                        operand = p.to(tl.bfloat16)
                        acc_t *= alpha[None, :]
                        pv = tl.dot(v_t, tl.trans(operand), out_dtype=tl.float32)
                        if PAIR:
                            if (start + BLOCK_N > own) & (seq_len > own):
                                pv = _masked_first_pv(v_t, operand, pv, local_n, own, upper)
                        acc_t += pv
                        if SPLIT_D:
                            v_hi = tl.load(
                                v_rows[None, :] + (offs_d[:, None] + TILE_D) * V_SD, mask=valid_n[None, :], other=0
                            )
                            acc_hi *= alpha[None, :]
                            pv = tl.dot(v_hi, tl.trans(operand), out_dtype=tl.float32)
                            if PAIR:
                                if (start + BLOCK_N > own) & (seq_len > own):
                                    pv = _masked_first_pv(v_hi, operand, pv, local_n, own, upper)
                            acc_hi += pv
                        m_i = m_new
                        start += BLOCK_N
            has_value = l_i > 0.0
            partial = tl.trans(acc_t) / l_i[:, None]
            partial = tl.where(has_value[:, None], partial, 0.0)
            lse = tl.where(has_value, tl.log(l_i) + m_i, -float("inf"))
            chunk_idx = chunk.to(INDEX)
            out_offset = batch_idx * SO_SB + chunk_idx * SO_SC + hq.to(INDEX) * SO_SH
            out_rows = SPLIT_OUT + out_offset
            if PAIR:
                out_rows = tl.where(upper, out_peer + out_offset, out_rows)
            tl.store(out_rows[:, None] + offs_d[None, :], partial, mask=valid_h[:, None])
            if SPLIT_D:
                hi = tl.trans(acc_hi) / l_i[:, None]
                hi = tl.where(has_value[:, None], hi, 0.0)
                tl.store(out_rows[:, None] + TILE_D + offs_d[None, :], hi, mask=valid_h[:, None])
            lse_offset = batch_idx * SL_SB + chunk_idx * SL_SC + kv_head * SL_SK + offs_h.to(INDEX) * SL_SH
            lse_rows = SPLIT_LSE + lse_offset
            if PAIR:
                lse_rows = tl.where(upper, lse_peer + lse_offset, lse_rows)
            tl.store(lse_rows, lse, mask=valid_h)
            if DIRECT is not None:
                result = partial
                last_lse = lse
        slot += 1
    if DIRECT is not None:
        if cta < BATCH:
            row = cta.to(INDEX)
            if limit != 1:
                # Read retained counts only for empty rows. Worker 0 may still be writing live counts.
                counts = _task_base(WORKERS, MAX_TASKS, INDEX)
                n_chunks = tl.load(TASK_MAP + counts + cta, mask=limit == 0, other=2)
                tl.debug_barrier()
                for head in range(0, HEADS_PER_GROUP):
                    lse_ptr = SPLIT_LSE + row * SL_SB + head.to(INDEX) * SL_SH
                    partial_ptr = SPLIT_OUT + row * SO_SB + head.to(INDEX) * SO_SH + offs_d
                    out_ptr = DIRECT + row * O_SB + head.to(INDEX) * O_SH + offs_d * O_SD
                    combined = _ordered_combine(partial_ptr, lse_ptr, n_chunks, SO_SC, SL_SC, D, WORKERS, INDEX)
                    tl.store(out_ptr, combined)
            else:
                # Match the reducer's positive-zero initializer.
                keep = (last_lse > -float("inf")) & (last_lse < float("inf"))
                result = tl.where(keep[:, None], result + 0.0, 0.0)
                direct_rows = DIRECT + row * O_SB + offs_h.to(INDEX) * O_SH
                tl.store(direct_rows[:, None] + offs_d[None, :] * O_SD, result, mask=valid_h[:, None])


@triton.jit
def _metax_splitk_combine_kernel(
    SPLIT_OUT, SPLIT_LSE, TASK_MAP, OUT, PACKED, MTP: tl.constexpr, H_Q: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr, D: tl.constexpr,
    MAX_TASKS: tl.constexpr, NUM_CTAS: tl.constexpr, WIDE: tl.constexpr,
    SO_SB: tl.constexpr, SO_SC: tl.constexpr, SO_SH: tl.constexpr,
    SL_SB: tl.constexpr, SL_SC: tl.constexpr, SL_SK: tl.constexpr, SL_SH: tl.constexpr,
    O_SB: tl.constexpr, O_SH: tl.constexpr, O_SD: tl.constexpr,
):
    token = tl.program_id(2)
    TASK_MAP = _select_ptr(TASK_MAP, token)
    SPLIT_OUT = _select_ptr(SPLIT_OUT, token)
    SPLIT_LSE = _select_ptr(SPLIT_LSE, token)
    OUT = _select_ptr(OUT, token)
    INDEX: tl.constexpr = tl.int64 if WIDE else tl.int32
    batch = tl.program_id(0).to(INDEX)
    hq = tl.program_id(1).to(INDEX)
    hkv = hq // HEADS_PER_GROUP
    offs_d = tl.arange(0, D).to(INDEX)
    counts = _task_base(NUM_CTAS, MAX_TASKS, INDEX)
    batch_count = tl.load(TASK_MAP + 3)
    n_chunks = tl.load(TASK_MAP + counts + hkv * batch_count + batch)
    lse_ptr = SPLIT_LSE + batch * SL_SB + hkv * SL_SK + (hq % HEADS_PER_GROUP) * SL_SH
    partial_ptr = SPLIT_OUT + batch * SO_SB + hq * SO_SH + offs_d
    out_ptr = OUT + batch * O_SB + hq * O_SH + offs_d * O_SD
    result = _ordered_combine(partial_ptr, lse_ptr, n_chunks, SO_SC, SL_SC, D, NUM_CTAS, INDEX)
    tl.store(out_ptr, result)
    if PACKED is not None:
        tl.store(PACKED + ((batch * MTP + token) * H_Q + hq) * D + offs_d, result)


def _validate_workspace(inputs, parts):
    # Validate all tokens before any group can modify the workspace.
    batch = inputs.batch
    hq, dim = inputs.q.shape[1:]
    hkv = inputs.k_cache.shape[2]
    if hq % hkv:
        raise ValueError("query heads must be divisible by KV heads")
    if inputs.block_ids.shape[0] != batch:
        raise ValueError("block_ids must have one row per batch item")

    first = parts[0]
    for part in parts:
        if part.quant_type != "bf16":
            raise ValueError(f"Expected a BF16 decode workspace, got {part.quant_type!r}")
        if (
            part.out.shape != (batch, hq, dim)
            or part.out.device != inputs.q.device
            or part.heads_per_group != hq // hkv
            or part.split_out.shape != (batch, first.num_ctas, hq, dim)
            or part.split_lse.shape != (batch, first.num_ctas, hkv, part.padded_heads_per_group)
            or part.max_tasks != first.max_tasks
            or part.task_map.numel() < first.sched_ints
        ):
            raise ValueError(
                "Decode workspace is incompatible with the input batch, heads or device. "
                "Call hy3_attention_prepare again."
            )

    # Each CTA reserves its last task slot for the terminator.
    if batch * hkv * inputs.block_ids.shape[1] > first.num_ctas * (first.max_tasks - 1):
        raise ValueError("Page table exceeds decode workspace capacity. Call hy3_attention_prepare again.")


def _decode_group(tokens, parts, *, mtp=1, token_start=0, packed=None):
    single = mtp == 1
    inputs, workspace = tokens[0], parts[0]
    q, k, v = inputs.q, inputs.k_cache, inputs.v_cache
    hq, hkv = q.shape[1], k.shape[2]

    gqa8 = hq == 8 and hkv == 1 and q.shape[-1] == 128 and inputs.batch <= 64
    min_tiles = max(1, workspace.min_process_len // PURE_TRITON_TILE_N)
    capacity = min(inputs.block_ids.numel(), k.shape[0])
    grid_pages = workspace.num_ctas * min_tiles
    small = single and gqa8 and capacity <= grid_pages
    pair = (
        2 <= len(tokens) <= mtp <= 4 and gqa8 and inputs.kv_lens.is_contiguous()
        and inputs.kv_lens.dtype == torch.int32 and capacity > grid_pages // 2
    )
    split_d = pair or (single and gqa8 and not small)
    inline = None
    parallel_dynamic = (
        single and gqa8 and isinstance(inputs, DynamicBF16Inputs)
        and inputs.block_ids.shape[1] > min_tiles
    )
    if small or parallel_dynamic:
        inline = (
            inputs.batch, workspace.num_ctas, min_tiles, workspace.sched_ints,
            triton.next_power_of_2(inputs.batch), parallel_dynamic, inputs.kv_lens.stride(0),
        )
        maps = (workspace.task_map,)
    else:
        maps = _schedule(
            inputs.kv_lens, workspace, hkv, other_maps=tuple(p.task_map for p in parts[1:]),
            first_shift=mtp - 1 - token_start,
        )
    partials = tuple(p.split_out for p in parts)
    lses = tuple(p.split_lse for p in parts)
    outputs = tuple(p.out for p in parts)
    queries = tuple(t.q for t in tokens)
    group_m = 16
    programs = workspace.num_ctas * len(tokens)
    if parallel_dynamic:
        programs += inputs.batch
    grid = (programs, triton.cdiv(workspace.heads_per_group, group_m))
    direct = None
    if small and inputs.block_ids.shape[1] <= min_tiles:
        direct = workspace.out
    # MACA cpasync can narrow 64-bit offsets. Check backing storage even for small views.
    wide_workspace = any(t.untyped_storage().nbytes() >= (1 << 32) for t in (*maps, *partials, *lses, *outputs))
    wide = wide_workspace or any(
        t.untyped_storage().nbytes() >= (1 << 32) for t in (q, k, v, inputs.block_ids, inputs.kv_lens)
    )
    _metax_decode_splitk_kernel[grid](
        queries, k, v, inputs.block_ids, maps, partials, lses,
        inputs.kv_lens, inline, split_d, pair, direct, *workspace.out.stride(),
        workspace.heads_per_group, group_m, q.shape[-1],
        BLOCK_SIZE, inputs.block_ids.shape[1], workspace.max_tasks, PURE_TRITON_TILE_N,
        wide, *inputs.block_ids.stride(), *q.stride(), *k.stride(), *v.stride(),
        *workspace.split_out.stride()[:3], *workspace.split_lse.stride(),
        num_warps=4, num_stages=1, pipeline="cpasync",
        scenario="noaddropt" if wide else "",
    )
    if direct is not None:
        return direct
    _metax_splitk_combine_kernel[(inputs.batch, hq, len(tokens))](
        partials, lses, maps, outputs, packed, mtp, hq,
        workspace.heads_per_group, q.shape[-1],
        workspace.max_tasks, workspace.num_ctas, wide_workspace,
        *workspace.split_out.stride()[:3], *workspace.split_lse.stride(),
        *workspace.out.stride(),
        num_warps=1, num_stages=1, scenario="noaddropt" if wide_workspace else "",
    )
    return workspace.out


def attention_decode_bf16(inputs, workspace):
    mtp = inputs.mtp
    if isinstance(workspace, PureTritonMTPWorkspace):
        parts = workspace.workspaces
        if mtp != len(parts):
            raise ValueError("MTP count does not match the prepared decode workspace")
    else:
        if mtp != 1:
            raise NotImplementedError("the portable decode intentionally supports MTP=1 only")
        parts = (workspace,)

    _validate_workspace(inputs, parts)
    if mtp == 1:
        return _decode_group((inputs,), parts)

    q = inputs.q.view(inputs.batch, mtp, *inputs.q.shape[1:])
    packed = parts[0].out.new_empty(inputs.q.shape)
    # A launch shares strides, but the packed batch stride always spans all MTP tokens.
    layouts = {(p.out.stride(), p.split_out.stride(), p.split_lse.stride()) for p in parts}
    group_size = 4 if len(layouts) == 1 else 1
    for start in range(0, mtp, group_size):
        group = parts[start:start + group_size]
        rows = range(start, start + len(group))
        tokens = tuple(replace(inputs, q=q[:, j]) for j in rows)
        dest = packed[start:] if start else packed
        _decode_group(tokens, group, mtp=mtp, token_start=start, packed=dest)
    return packed
