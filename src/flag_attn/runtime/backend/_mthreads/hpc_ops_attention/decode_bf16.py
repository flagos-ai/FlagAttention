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

"""MUSA BF16 paged decode with split-KV scheduling and reduction."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import triton
import triton.language as tl

from .contracts import check_paged, compiler_options, destination

_DECODE_WARPS = 4
_DECODE_OPTIONS = compiler_options(enable_backend_opt=True)


@triton.jit
def _split_counts(
    Length, ls, batch, capacity, HEADS: tl.constexpr, BUDGET: tl.constexpr, STATIC: tl.constexpr, B: tl.constexpr
):
    # Recompute compact split offsets on every replay, including graph replay.
    seq = tl.arange(0, B)
    n = tl.load(Length + seq * ls, seq < batch, 0)
    tiles = tl.cdiv(tl.maximum(1, tl.minimum(n, capacity)), 64)
    if STATIC:
        tiles = tl.max(tiles, 0) + tl.zeros((B,), tl.int32)
    tiles = tl.where(seq < batch, tiles, 0)
    span = tl.maximum(2, tl.cdiv(tl.sum(tiles.to(tl.int64), 0) * HEADS, BUDGET))
    return tl.minimum(256, tl.cdiv(tiles, span)).to(tl.int32)


@triton.jit
def schedule_segments(
    Length,
    Starts,
    ls,
    batch,
    capacity,
    HEADS: tl.constexpr,
    BUDGET: tl.constexpr,
    STATIC: tl.constexpr,
    B: tl.constexpr,
):
    counts = _split_counts(Length, ls, batch, capacity, HEADS, BUDGET, STATIC, B)
    ids = tl.arange(0, B)
    tl.store(Starts, 0)
    tl.store(Starts + ids + 1, tl.cumsum(counts, 0), ids < batch)


@triton.jit
def decode_segments(
    Q,
    K,
    V,
    Map,
    Length,
    Starts,
    batch,
    B: tl.constexpr,
    BUDGET: tl.constexpr,
    STATIC: tl.constexpr,
    Partial,
    LSE,
    Out,
    qs,
    ks,
    vs,
    ms,
    ls,
    capacity,
    cache_size,
    uniform_splits,
    PAGE: tl.constexpr,
    STEPS: tl.constexpr,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    ADD: tl.constexpr,
):
    job = tl.program_id(0)
    head = tl.program_id(1)
    if BUDGET:
        # Every CTA computes its own assignment from the live device lengths.
        counts = _split_counts(Length, ls, batch, capacity, HEADS, BUDGET, STATIC, B)
        ids = tl.arange(0, B)
        ends = tl.cumsum(counts, 0)
        # Only the subsequent merge reads this table. One CTA publishes it.
        if (job == 0) & (head == 0):
            tl.store(Starts, 0)
            tl.store(Starts + ids + 1, ends, ids < batch)
        begins = ends - counts
        match = (begins <= job) & (job < ends)
        parts = tl.sum(tl.where(match, counts, 0), 0)
        if parts == 0:
            return
        seq = tl.sum(tl.where(match, ids, 0), 0)
        first = tl.sum(tl.where(match, begins, 0), 0)
        segment = job - first
    elif Starts is None:
        seq = job // uniform_splits
        segment = job % uniform_splits
        parts = uniform_splits
        first = seq * parts
    else:
        ids = tl.arange(0, B)
        ends = tl.load(Starts + ids + 1, ids < batch, 2147483647)
        seq = tl.sum((ends <= job).to(tl.int32), 0)
        if seq >= batch:
            return
        first = tl.load(Starts + seq)
        parts = tl.load(Starts + seq + 1) - first
        segment = job - first

    length = tl.load(Length + seq * ls) + ADD
    length = tl.where((length >= STEPS) & (length <= capacity), length, 0)
    # Repartition whole 64-token tiles on replay. The first remainder
    # segments each take one extra tile; no tile crosses a split boundary.
    tiles = tl.cdiv(length, 64)
    span = tiles // parts
    remainder = tiles % parts
    lo = segment * span + tl.minimum(segment, remainder)
    hi = lo + span + (segment < remainder).to(tl.int32)
    if Partial is not None:
        if segment >= tiles:
            return

    r = tl.arange(0, ROWS)
    d = tl.arange(0, 128)
    use = r < GROUP * STEPS
    token = seq.to(tl.int64) * STEPS + r // GROUP
    qhead = head * GROUP + r % GROUP
    qoffset = token * qs[0] + qhead * qs[1]
    q = tl.load(Q + qoffset[:, None] + d[None, :] * qs[2], use[:, None], 0.0)
    best = tl.full((ROWS,), -float("inf"), tl.float32)
    weight = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, 128), tl.float32)
    for tile in tl.range(lo, hi, num_stages=1):
        position = tile * 64 + tl.arange(0, 64)
        local = position % PAGE
        if PAGE == 64:
            phys_id = tl.load(Map + seq.to(tl.int64) * ms[0] + tile * ms[1]).to(tl.int64)
            live = (phys_id >= 0) & (phys_id < cache_size) & (position < length)
            phys = phys_id + tl.full((64,), 0, tl.int64)
        else:
            slot = seq.to(tl.int64) * ms[0] + (position // PAGE) * ms[1]
            phys = tl.load(Map + slot, position < length, -1).to(tl.int64)
            live = (phys >= 0) & (phys < cache_size)
        kb = phys * ks[0] + local * ks[1] + head * ks[2]
        vb = phys * vs[0] + local * vs[1] + head * vs[2]
        keys = tl.load(K + kb[:, None] + d[None, :] * ks[3], live[:, None], 0.0)
        score = tl.dot(q, tl.trans(keys), out_dtype=tl.float32) * (1.4426950408889634 / 11.313708498984761)
        # Zero the tail on the V load as well: zero weights cannot suppress NaNs.
        values = tl.load(V + vb[:, None] + d[None, :] * vs[3], live[:, None], 0.0)
        visible = position[None, :] <= (length - STEPS + r // GROUP)[:, None]
        score = tl.where(visible & live[None, :], score, -float("inf"))
        high = tl.maximum(best, tl.max(score, axis=1))
        safe = tl.where(high == -float("inf"), 0.0, high)
        decay = tl.exp2(best - safe)
        probability = tl.exp2(score - safe[:, None])
        weight = weight * decay + tl.sum(probability, axis=1)
        acc = tl.dot(probability.to(tl.bfloat16), values, acc * decay[:, None], out_dtype=tl.float32)
        best = high
    normalized = acc / tl.where(weight > 0, weight, 1.0)[:, None]
    if Partial is None:
        address = (token * HEADS * GROUP + qhead) * 128
        tl.store(Out + address[:, None] + d[None, :], normalized, use[:, None])
    else:
        # Keep each row's split statistics contiguous regardless of job order.
        idx = first.to(tl.int64) * HEADS * STEPS * GROUP + (head * STEPS * GROUP + r) * parts + segment
        tl.store(LSE + idx, best + tl.log2(weight), use)
        tl.store(Partial + idx[:, None] * 128 + d[None, :], normalized, use[:, None])


@triton.jit
def merge_segments(
    Partial,
    LSE,
    Starts,
    Length,
    Out,
    ls,
    capacity,
    uniform_splits,
    STEPS: tl.constexpr,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    ADD: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    dst = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    seq = dst // (STEPS * HEADS * GROUP)
    within = (dst // GROUP % HEADS) * STEPS * GROUP + (dst // (HEADS * GROUP) % STEPS) * GROUP + dst % GROUP
    if Starts is None:
        count = uniform_splits
        first = seq * count
    else:
        first = tl.load(Starts + seq).to(tl.int64)
        count = tl.load(Starts + seq + 1) - first
    length = tl.load(Length + seq * ls) + ADD
    length = tl.where((length >= STEPS) & (length <= capacity), length, 0)
    ids = tl.arange(0, BLOCK)
    valid = ids < tl.minimum(count, tl.cdiv(length, 64))
    idx = first * STEPS * HEADS * GROUP + within * count + ids
    stat = tl.load(LSE + idx, valid, -float("inf"))
    peak = tl.max(stat, axis=0)
    w = tl.exp2(stat - tl.where(peak == -float("inf"), 0.0, peak))
    norm = tl.sum(w, axis=0)
    x = tl.load(Partial + idx[:, None] * 128 + cols[None, :], valid[:, None], 0.0)
    result = tl.sum(x * w[:, None], axis=0) / tl.where(norm > 0, norm, 1.0)
    tl.store(Out + dst * 128 + cols, result)


@dataclass
class DecodePlan:
    variant: str
    shape: tuple
    steps: int
    added: int
    output: torch.Tensor
    budget: int
    schedule_separately: bool
    starts: torch.Tensor | None
    partial: torch.Tensor | None
    lse: torch.Tensor | None
    total: int
    peak: int

    def is_reset(self):
        # Every active segment has a unique destination. No inter-CTA counters.
        return True


def _partition(lengths, heads, device, minimum):
    tiles = [triton.cdiv(n, 64) for n in lengths]
    units = torch.musa.get_device_properties(device).multi_processor_count
    # Target four tasks per SM across KV heads to limit partial output and merge costs.
    span = max(triton.cdiv(minimum, 64), triton.cdiv(sum(tiles) * heads, 4 * units))
    return [min(256, triton.cdiv(n, span)) for n in tiles]


def _signature(q, k, table, lengths):
    return q.shape, k.shape, table.shape, lengths.shape, q.device


def _plan(q, k, v, table, lens, variant, *, included=True, split=True, task_map=None, output=None, replay=False):
    group = check_paged(q, k, v, table, lens, torch.bfloat16, (16, 32, 64), output, task_map)
    batch = lens.numel()
    steps, rem = divmod(q.size(0), batch)
    if rem or not steps:
        raise ValueError("each request must have the same positive number of query rows")
    if steps > 5 or group not in (4, 8):
        raise NotImplementedError("HY3 BF16 supports 1-5 rows and GQA groups of 4 or 8")
    added = 0 if included else steps
    # Validate the initial lengths once. Replays schedule directly from device lengths.
    lengths = [x + added for x in lens.tolist()]
    if min(lengths) < steps or max(lengths) > table.size(1) * k.size(1):
        raise ValueError("KV lengths must include the query and fit in the page table")
    heads = k.size(2)
    budget = 0
    schedule_separately = False
    starts = partial = lse = None
    if replay:
        # Each request rounds up by less than one split. Reserve the wave
        # budget plus one slot per request, independent of the initial lengths.
        props = torch.musa.get_device_properties(q.device)
        budget = 4 * props.multi_processor_count
        # Each CTA scans one length per request. Share a single scan when
        # the batch no longer fits in one element per decode thread.
        schedule_separately = batch > _DECODE_WARPS * props.warp_size
        peak = min(256, triton.cdiv(budget, heads), triton.cdiv(table.size(1) * k.size(1), 128))
        total = min(batch * peak, batch + triton.cdiv(budget, heads))
        starts = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
    elif task_map is not None:
        if not split:
            raise ValueError("task_map requires splitk")
        quotas = _read_quotas(task_map, lengths, heads, steps, included)
        peak, total = max(quotas), sum(quotas)
        starts = torch.tensor(list(accumulate(quotas, initial=0)), dtype=torch.int32, device=q.device)
    else:
        peak = _partition([max(lengths)] * batch, heads, q.device, 128)[0] if split else 1
        total = batch * peak
    if peak > 1:
        lse = torch.empty(total * steps * q.size(1), device=q.device, dtype=torch.float32)
        partial = torch.empty((lse.numel(), 128), device=q.device, dtype=torch.float32)
    return DecodePlan(
        variant,
        _signature(q, k, table, lens),
        steps,
        added,
        destination(q, output),
        budget,
        schedule_separately,
        starts,
        partial,
        lse,
        total,
        peak,
    )


def _execute(q, k, v, table, lens, plan):
    heads = k.size(2)
    group = q.size(1) // heads
    cap = table.size(1) * k.size(1)
    rows = max(16, triton.next_power_of_2(plan.steps * group))
    with torch.musa.device(q.device):
        batch = lens.numel()
        batch_block = triton.next_power_of_2(batch)
        fused_budget = plan.budget
        if plan.schedule_separately:
            schedule_segments[(1,)](
                lens,
                plan.starts,
                lens.stride(0),
                batch,
                cap,
                heads,
                plan.budget,
                plan.variant == "bf16_static",
                batch_block,
                **_DECODE_OPTIONS,
            )
            fused_budget = 0
        decode_segments[(plan.total, heads)](
            q,
            k,
            v,
            table,
            lens,
            plan.starts,
            batch,
            batch_block,
            fused_budget,
            plan.variant == "bf16_static",
            plan.partial,
            plan.lse,
            plan.output,
            q.stride(),
            k.stride(),
            v.stride(),
            table.stride(),
            lens.stride(0),
            cap,
            k.size(0),
            plan.peak,
            k.size(1),
            plan.steps,
            group,
            heads,
            rows,
            plan.added,
            num_warps=_DECODE_WARPS,
            num_stages=1,
            **_DECODE_OPTIONS,
        )
        if plan.peak > 1:
            width = 32
            merge_segments[(q.size(0) * q.size(1), 128 // width)](
                plan.partial,
                plan.lse,
                plan.starts,
                lens,
                plan.output,
                lens.stride(0),
                cap,
                plan.peak,
                plan.steps,
                group,
                heads,
                plan.added,
                triton.next_power_of_2(plan.peak),
                width,
                num_warps=4,
                **_DECODE_OPTIONS,
            )
    return plan.output


def prepare(inputs, *, variant):
    if variant not in ("bf16_static", "bf16_dynamic"):
        raise NotImplementedError(f"MUSA HY3 decode supports BF16, got {variant}")
    return _plan(inputs.q, inputs.k_cache, inputs.v_cache, inputs.block_ids, inputs.kv_lens, variant, replay=True)


def _run(inputs, plan, variant):
    q, k, v = inputs.q, inputs.k_cache, inputs.v_cache
    table, lens = inputs.block_ids, inputs.kv_lens
    if plan.variant != variant or plan.shape != _signature(q, k, table, lens):
        raise ValueError("decode geometry or variant changed after preparation")
    check_paged(q, k, v, table, lens, torch.bfloat16, (16, 32, 64))
    return _execute(q, k, v, table, lens, plan)


def decode_static(inputs, workspace):
    return _run(inputs, workspace, "bf16_static")


def decode_dynamic(inputs, workspace):
    return _run(inputs, workspace, "bf16_dynamic")


# Backend-specific int32 task descriptor: capacities, assigned geometry,
# then one (effective length, segment count) pair per request.
_TAG = 0x485933
_HEADER = 8


def get_attention_decode_task_workspace(max_num_batch, max_seqlen, num_head_kv, min_process_len=512):
    if min(max_num_batch, max_seqlen, num_head_kv, min_process_len) < 1:
        raise ValueError("task capacities must be positive")
    header = [_TAG, max_num_batch, max_seqlen, num_head_kv, 0, 0, 0, 0]
    return torch.tensor(header + [0] * (2 * max_num_batch), device="musa", dtype=torch.int32).view(torch.int8)


def _descriptor(task_map):
    if (
        task_map.device.type != "musa"
        or task_map.dtype not in (torch.int8, torch.int32)
        or not task_map.is_contiguous()
    ):
        raise ValueError("expected a contiguous MUSA byte or int32 task map")
    words = task_map.reshape(-1).view(torch.int32)
    header = words[:_HEADER].tolist()
    if len(header) != _HEADER or header[0] != _TAG or words.numel() != _HEADER + 2 * header[1]:
        raise ValueError("invalid MUSA HY3 task descriptor")
    return words, header


def assign_attention_decode_task(num_seq_kvcache, task_map, num_head_kv, mtp, new_kv_included, min_process_len=512):
    """The schedule API takes query rows, while the decode API takes draft tokens."""
    words, header = _descriptor(task_map)
    if num_seq_kvcache.ndim != 1 or num_seq_kvcache.dtype != torch.int32:
        raise TypeError("expected one int32 length per request")
    if num_seq_kvcache.device.type != "cpu" and num_seq_kvcache.device != task_map.device:
        raise ValueError("lengths must be on CPU or the task map device")
    if not 1 <= mtp <= 5 or min_process_len < 1 or num_head_kv != header[3]:
        raise ValueError("invalid schedule geometry")
    lengths = [n + (0 if new_kv_included else mtp) for n in num_seq_kvcache.tolist()]
    if not 0 < len(lengths) <= header[1] or min(lengths) < mtp or max(lengths) > header[2]:
        raise ValueError("lengths exceed task workspace capacity")
    quotas = _partition(lengths, num_head_kv, task_map.device, min_process_len)
    data = [len(lengths), mtp, int(new_kv_included), min_process_len]
    for n, count in zip(lengths, quotas):
        data.extend((n, count))
    words[4 : 4 + len(data)].copy_(torch.tensor(data, device=words.device, dtype=torch.int32))
    return task_map


def _read_quotas(task_map, lengths, heads, steps, included):
    words, header = _descriptor(task_map)
    pairs = words[_HEADER : _HEADER + 2 * len(lengths)].tolist()
    if header[3:7] != [heads, len(lengths), steps, int(included)] or pairs[::2] != lengths:
        raise ValueError("stale or incompatible task map")
    quotas = pairs[1::2]
    if not all(1 <= n <= 256 for n in quotas):
        raise ValueError("invalid split counts")
    return quotas


def attention_decode_bf16(
    q,
    kcache,
    vcache,
    block_ids,
    num_seq_kvcache,
    mtp=0,
    new_kv_included=False,
    splitk=True,
    task_map=None,
    split_flag=None,
    output=None,
):
    """Tencent BF16 entry point. The cache must already contain the current rows."""
    if q.size(0) != (mtp + 1) * num_seq_kvcache.numel():
        raise ValueError("expected mtp + 1 queries per request")
    # A separate merge launch supplies synchronization on MP31. Caller-owned
    # completion counters stay in their initial state.
    if split_flag is not None and (
        split_flag.device != q.device
        or split_flag.dtype != torch.int32
        or split_flag.shape != (num_seq_kvcache.numel(), kcache.size(2))
        or not split_flag.is_contiguous()
    ):
        raise ValueError("expected int32 completion counters for each request and KV head")
    variant = "bf16_dynamic" if task_map is not None else "bf16_static"
    plan = _plan(
        q,
        kcache,
        vcache,
        block_ids,
        num_seq_kvcache,
        variant,
        included=new_kv_included,
        split=splitk,
        task_map=task_map,
        output=output,
    )
    return _execute(q, kcache, vcache, block_ids, num_seq_kvcache, plan)
