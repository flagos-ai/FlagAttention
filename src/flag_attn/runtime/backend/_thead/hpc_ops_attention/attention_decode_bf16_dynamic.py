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

"""Paged dynamic split-K decode for T-Head ZW810E."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

# PPU-specific schedule, shared across KV heads. Do not reuse CUDA task buffers.
_MAGIC = 0x50505531
_HEADER = 12


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _view_task_map_as_int32(task_map):
    if task_map.dtype not in (torch.int8, torch.int32) or not task_map.is_contiguous():
        raise TypeError("task_map must be contiguous int8 or int32")
    if task_map.numel() * task_map.element_size() % 4 or task_map.data_ptr() % 4:
        raise ValueError("task_map must be aligned to int32")
    words = task_map.view(torch.int32).reshape(-1)
    if words.numel() < _HEADER + 2:
        raise ValueError("task_map is too small")
    return words


def get_attention_decode_task_workspace(max_num_batch, max_seqlen, num_head_kv, min_process_len=512):
    """Allocate the PPU task descriptor and room for batch split offsets."""
    if not 1 <= max_num_batch <= 2048 or min(max_seqlen, num_head_kv, min_process_len) < 1:
        raise ValueError("invalid batch, sequence, KV heads or minimum process length")
    # Reserve one prefix per batch boundary. Round the byte size up to a multiple of 48.
    size = _HEADER * (1 + (max_num_batch + _HEADER) // _HEADER)
    words = torch.zeros(size, dtype=torch.int32, device="cuda")
    words[:_HEADER] = torch.tensor(
        [size // _HEADER - 1, 1, num_head_kv, max_num_batch, size * 4, 0, _MAGIC, max_seqlen, 0, 0, 0, 0],
        dtype=torch.int32,
    )
    return words.view(torch.int8)


@triton.jit
def _build_decode_task_map_kernel(
    LENGTHS,
    TASK_MAP,
    batch,
    length_stride,
    kv_heads,
    signed_mtp,
    added_tokens,
    chunk_tokens,
    HEADER_WORDS: tl.constexpr,
    BLOCK_BATCH: tl.constexpr,
):
    # A single program covers the whole batch (at most 2048 sequences).
    seq = tl.arange(0, BLOCK_BATCH)
    valid = seq < batch
    lengths = tl.load(LENGTHS + seq.to(tl.int64) * length_stride, valid, 0) + added_tokens
    counts = tl.where(valid, tl.maximum(1, tl.cdiv(lengths, chunk_tokens)), 0)
    ends = tl.cumsum(counts, axis=0)
    tl.store(TASK_MAP + 5, tl.max(counts, axis=0))
    tl.store(TASK_MAP + 8, batch)
    tl.store(TASK_MAP + 9, kv_heads)
    tl.store(TASK_MAP + 10, chunk_tokens)
    tl.store(TASK_MAP + 11, signed_mtp)
    tl.store(TASK_MAP + HEADER_WORDS, 0)
    tl.store(TASK_MAP + HEADER_WORDS + 1 + seq, ends, valid)


def assign_attention_decode_task(num_seq_kvcache, task_map, num_head_kv, mtp, new_kv_included, min_process_len=512):
    """Refresh the split offsets in place. Here mtp counts all query rows.

    Reuse the same buffer and split configuration on graph replay. Changes
    to the split size or query geometry require a new prepared workspace.
    """
    words = _view_task_map_as_int32(task_map)
    batch = num_seq_kvcache.numel()
    if num_seq_kvcache.ndim != 1 or num_seq_kvcache.dtype != torch.int32:
        raise ValueError("expected int32 KV lengths, one per sequence")
    if not 1 <= mtp <= 5 or min_process_len < 1 or not 1 <= batch <= 2048:
        raise ValueError("invalid query count, minimum process length or batch")
    if batch + 1 > words.numel() - _HEADER:
        raise ValueError("task_map cannot hold the requested batch")
    if num_seq_kvcache.device.type != "cpu" and num_seq_kvcache.device != task_map.device:
        raise ValueError("lengths and task_map must be on the same device")
    chunk = _ceil_div(min_process_len, 64) * 64
    added_tokens = 0 if new_kv_included else mtp
    signed_mtp = mtp if new_kv_included else -mtp
    if num_seq_kvcache.device.type == "cuda":
        with torch.cuda.device(words.device):
            _build_decode_task_map_kernel[(1,)](
                num_seq_kvcache,
                words,
                batch,
                num_seq_kvcache.stride(0),
                num_head_kv,
                signed_mtp,
                added_tokens,
                chunk,
                _HEADER,
                _next_power_of_two(batch),
            )
        return task_map

    # Match signed int32 arithmetic for both the rounded lengths and the prefix sum.
    def wrap_int32(value: int) -> int:
        return (value + (1 << 31)) % (1 << 32) - (1 << 31)

    split_offsets = [0]
    max_splits = 1
    for length in num_seq_kvcache.tolist():
        numerator = wrap_int32(length + added_tokens + chunk - 1)
        splits = max(1, numerator // chunk)
        max_splits = max(max_splits, splits)
        split_offsets.append(wrap_int32(split_offsets[-1] + splits))

    # Copy only the mutable fields. Words 6 and 7 hold the signature and capacity.
    metadata = torch.tensor(
        [max_splits, batch, num_head_kv, chunk, signed_mtp, *split_offsets],
        dtype=torch.int32,
        device="cpu",
    )
    words[5].copy_(metadata[0])
    words[8 : _HEADER + batch + 1].copy_(metadata[1:])
    return task_map


def _validate_decode_task_map(task_map, lengths, heads, mtp, included):
    """Check external metadata once before graph capture, then retain a device view."""
    words = _view_task_map_as_int32(task_map)
    batch = len(lengths)
    # Validate the header and prefix together in a single device-to-host copy.
    metadata = words[: _HEADER + batch + 1].tolist()
    header = metadata[:_HEADER]
    chunk = header[10]
    if (
        header[6] != _MAGIC
        or header[2] != heads
        or header[3] < batch
        or header[7] < max(lengths)
        or header[8:] != [batch, heads, chunk, mtp if included else -mtp]
        or chunk <= 0
        or chunk % 64
    ):
        raise ValueError("task_map does not match this PPU decode configuration")
    offsets = words[_HEADER : _HEADER + batch + 1]
    expected = [0]
    for length in lengths:
        expected.append(expected[-1] + max(1, (length + chunk - 1) // chunk))
    if metadata[_HEADER:] != expected:
        raise ValueError("stale task_map: assign tasks again after changing KV lengths")
    return chunk, offsets


@triton.jit
def _pack_split_accumulator(numerator, denominator, dims):
    # One FP32 maximum fits in the existing scalar slot. Store the FP32
    # denominator across the low two mantissa bits of each 16-channel tile.
    # Round each numerator to nearest-even with 21 fraction bits (max 2 FP32 ULPs).
    shifts = (dims.to(tl.int32) % 16) * 2
    bits = denominator.to(tl.int32, bitcast=True)
    payload = (bits[None, :] >> shifts[:, None]) & 3
    raw = numerator.to(tl.int32, bitcast=True)
    rounded = raw + (1 + ((raw >> 2) & 1))
    packed = (rounded & -4) | payload
    return packed.to(tl.float32, bitcast=True)


@triton.jit
def _unpack_split_accumulator(packed, WIDTH: tl.constexpr):
    tl.static_assert(WIDTH % 16 == 0)
    raw = packed.to(tl.int32, bitcast=True)
    lanes = tl.arange(0, WIDTH)
    # Only the first copy of the denominator is needed in wider tiles.
    bits = tl.sum(tl.where(lanes[None, :] < 16, (raw & 3) << ((lanes[None, :] % 16) * 2), 0), axis=1)
    return (raw & -4).to(tl.float32, bitcast=True), bits.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["batch_size", "chunk_pages", "max_splits"])
def _paged_decode_split_kv_kernel(
    Q,
    K,
    V,
    PAGES,
    LENGTHS,
    OFFSETS,
    CHUNK_TOKENS,
    PARTIAL,
    SPLIT_MAX,
    OUT,
    batch_size,
    chunk_pages,
    max_splits,
    Q_ST: tl.constexpr,
    Q_SH: tl.constexpr,
    Q_SD: tl.constexpr,
    K_SP: tl.constexpr,
    K_ST: tl.constexpr,
    K_SH: tl.constexpr,
    K_SD: tl.constexpr,
    V_SP: tl.constexpr,
    V_ST: tl.constexpr,
    V_SH: tl.constexpr,
    V_SD: tl.constexpr,
    PAGE_SB: tl.constexpr,
    PAGE_SN: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    MTP: tl.constexpr,
    ROWS: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    DIRECT: tl.constexpr,
    ROW_SCRATCH: tl.constexpr,
    GRID_SPLITS: tl.constexpr,
    TILE: tl.constexpr,
    PAGE_STAGES: tl.constexpr,
    PAGE: tl.constexpr,
    ADD: tl.constexpr,
    INDEX_TYPE: tl.constexpr,
):
    if CHUNK_TOKENS is not None:
        chunk_pages = tl.load(CHUNK_TOKENS) // PAGE
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    head_group = tl.program_id(1)
    row = tl.arange(0, ROWS)
    dims = tl.arange(0, 128).to(INDEX_TYPE)
    tokens = tl.arange(0, TILE)
    row_token = row // HEAD_TILE
    group_head = head_group * HEAD_TILE + row % HEAD_TILE
    row_ok = (row_token < MTP) & (group_head < HEADS_PER_GROUP)
    if GRID_SPLITS > 0:
        seq = worker // KV_HEADS // GRID_SPLITS
        part = worker // KV_HEADS % GRID_SPLITS
        active_length = tl.load(LENGTHS + seq) + ADD
        if part * chunk_pages * PAGE >= active_length:
            return
    elif DIRECT:
        total = batch_size
    else:
        batch_ids = tl.arange(0, BATCH_PAD)
        if OFFSETS is None:
            lengths = tl.load(LENGTHS + batch_ids, batch_ids < batch_size, 0) + ADD
            counts = tl.where(batch_ids < batch_size, tl.maximum(1, tl.cdiv(lengths, chunk_pages * PAGE)), 0)
            starts = tl.cumsum(counts, axis=0) - counts
            total = tl.sum(counts, axis=0)
        else:
            starts = tl.load(OFFSETS + batch_ids, batch_ids < batch_size, 0)
            ends = tl.load(OFFSETS + batch_ids + 1, batch_ids < batch_size, 0)
            counts = ends - starts
            total = tl.load(OFFSETS + batch_size)

    if GRID_SPLITS > 0:
        first, stop, step = 0, 1, 1
    else:
        first, stop, step = worker, total * KV_HEADS, workers
    for it in range(first, stop, step):
        task = worker if GRID_SPLITS > 0 else it
        hkv = (task % KV_HEADS).to(INDEX_TYPE)
        slot = task // KV_HEADS
        if GRID_SPLITS > 0:
            # The grid can hold every possible split. Decode the task index
            # directly and skip unused splits as lengths change on replay.
            batch = seq
            chunk = part
            count = tl.cdiv(active_length, chunk_pages * PAGE)
        elif DIRECT:
            batch = slot
            chunk = 0
            count = 1
        else:
            owner = (slot >= starts) & (slot < starts + counts)
            batch = tl.sum(tl.where(owner, batch_ids, 0), axis=0)
            chunk = slot - tl.sum(tl.where(owner, starts, 0), axis=0)
            count = tl.sum(tl.where(owner, counts, 0), axis=0)
        length = active_length if GRID_SPLITS > 0 else tl.load(LENGTHS + batch) + ADD
        first_page = chunk * chunk_pages
        last_page = tl.minimum(first_page + chunk_pages, tl.cdiv(length, PAGE))
        hq = hkv * HEADS_PER_GROUP + group_head
        batch_index = batch.to(INDEX_TYPE)
        query_token = batch_index * MTP + row_token
        q_ptrs = Q + query_token[:, None] * Q_ST + hq[:, None] * Q_SH + dims[None, :] * Q_SD
        q = tl.load(q_ptrs, row_ok[:, None], 0)

        maximum = tl.full((ROWS,), -float("inf"), tl.float32)
        total_weight = tl.zeros((ROWS,), tl.float32)
        output = tl.zeros((128, ROWS), tl.float32)
        first_tile = first_page * (PAGE // TILE)
        last_tile = last_page * (PAGE // TILE)
        if TILE < PAGE:
            last_tile = tl.minimum(last_tile, tl.cdiv(length, TILE))
        for tile in tl.range(first_tile, last_tile, num_stages=PAGE_STAGES):
            page = tile // (PAGE // TILE)
            token_ids = tile % (PAGE // TILE) * TILE + tokens
            # The physical page index fits int32, but its element offset may not.
            page_offset = batch_index * PAGE_SB + page.to(INDEX_TYPE) * PAGE_SN
            page_id = tl.load(PAGES + page_offset).to(INDEX_TYPE)
            position = page * PAGE + token_ids
            valid_kv = position < length
            token_offsets = token_ids.to(INDEX_TYPE)
            k_ptrs = K + page_id * K_SP + token_offsets[:, None] * K_ST + hkv * K_SH + dims[None, :] * K_SD
            v_ptrs_t = V + page_id * V_SP + hkv * V_SH + dims[:, None] * V_SD + token_offsets[None, :] * V_ST
            k = tl.load(k_ptrs, valid_kv[:, None], 0)
            v = tl.load(v_ptrs_t, valid_kv[None, :], 0)
            # Put queries on the MMA row axis to reduce register pressure on ZW810E.
            # Keep the token-major softmax and PV accumulator layout.
            score = tl.trans(tl.dot(q, tl.trans(k), out_dtype=tl.float32)) * 0.12751743082459868
            causal = position[:, None] <= length - MTP + row_token[None, :]
            score = tl.where(row_ok[None, :] & valid_kv[:, None] & causal, score, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(score, axis=0))
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            retain = tl.exp2(maximum - safe_max)
            p = tl.exp2(score - safe_max[None, :])
            total_weight = total_weight * retain + tl.sum(p, axis=0)
            operand = p.to(tl.bfloat16)
            output = tl.dot(v, operand, output * retain[None, :], out_dtype=tl.float32)
            maximum = next_max

        flat_row = row_token * Q_HEADS + hq
        if DIRECT or count == 1:
            output *= (1.0 / tl.where(total_weight > 0, total_weight, 1.0))[None, :]
            offsets = (batch_index * MTP * Q_HEADS + flat_row[None, :]) * 128 + dims[:, None]
            tl.store(OUT + offsets, output, row_ok[None, :])
        else:
            # Combining the absolute maximum with log2(sum) here can erase
            # the relative weight of a split when the scores have a large bias.
            offset = (batch_index * max_splits + chunk) * MTP * Q_HEADS + flat_row
            tl.store(SPLIT_MAX + offset, maximum, row_ok)
            if ROW_SCRATCH:
                # The final row is unused until its single merge program runs.
                # Each split owns a disjoint FP32 word in that BF16 row.
                scratch = OUT.to(tl.pointer_type(tl.float32))
                tl.store(scratch + (batch_index * MTP * Q_HEADS + flat_row) * 64 + chunk, total_weight, row_ok)
                packed = output
            else:
                packed = _pack_split_accumulator(output, total_weight, dims)
            tl.store(PARTIAL + offset[None, :] * 128 + dims[:, None], packed, row_ok[None, :])


@triton.jit(do_not_specialize=["chunk_pages", "max_splits"])
def _merge_decode_partials_kernel(
    PARTIAL,
    SPLIT_MAX,
    LENGTHS,
    CHUNK_TOKENS,
    OUT,
    chunk_pages,
    max_splits,
    Q_ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    WIDTH: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    ROW_SCRATCH: tl.constexpr,
    PAGE: tl.constexpr,
    ADD: tl.constexpr,
    INDEX_TYPE: tl.constexpr,
):
    if CHUNK_TOKENS is not None:
        chunk_pages = tl.load(CHUNK_TOKENS) // PAGE
    batch = tl.program_id(0).to(INDEX_TYPE)
    row = tl.program_id(1)
    length = tl.load(LENGTHS + batch) + ADD
    count = tl.cdiv(length, chunk_pages * PAGE)
    if count > 1:
        dims = tl.program_id(2) * WIDTH + tl.arange(0, WIDTH)
        offsets = tl.arange(0, SPLITS)
        maximum = tl.full((), -float("inf"), tl.float32)
        total_weight = tl.full((), 0.0, tl.float32)
        output = tl.zeros((WIDTH,), tl.float32)
        # A single reduction tile needs no loop-carried rescaling.
        stop = SPLITS if SINGLE_TILE else count
        for start in range(0, stop, SPLITS):
            split = start + offsets
            index = (batch * max_splits + split) * Q_ROWS + row
            peaks = tl.load(SPLIT_MAX + index, split < count, -float("inf"))
            # The first split always contains at least one visible key.
            next_max = tl.max(peaks, axis=0)
            if not SINGLE_TILE:
                next_max = tl.maximum(maximum, next_max)
                retain = tl.exp2(maximum - next_max)
                output *= retain
                total_weight *= retain
            weights = tl.exp2(peaks - next_max)
            values = tl.load(PARTIAL + index[:, None] * 128 + dims[None, :], split[:, None] < count, 0)
            if ROW_SCRATCH:
                tl.static_assert(WIDTH == 128 and SPLITS <= 64)
                scratch = OUT.to(tl.pointer_type(tl.float32))
                denominators = tl.load(scratch + (batch * Q_ROWS + row) * 64 + split, split < count, 0.0)
                numerators = values
            else:
                numerators, denominators = _unpack_split_accumulator(values, WIDTH)
            output += tl.sum(weights[:, None] * numerators, axis=0)
            total_weight += tl.sum(weights * denominators, axis=0)
            maximum = next_max
        output /= total_weight
        tl.store(OUT + (batch * Q_ROWS + row) * 128 + dims, output)


@dataclass
class PPUDynamicBF16Inputs:
    """Extended input for FlagAttention's prepare/run API on PPU.

    Use total KV lengths by default. When passing history lengths, the caller
    must still store the new K/V rows in the cache before launching decode.
    Refresh an external task map before replay when split counts change.
    """

    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    block_ids: torch.Tensor
    kv_lens: torch.Tensor
    new_kv_included: bool = True
    task_map: torch.Tensor | None = None
    output: torch.Tensor | None = None

    @property
    def batch(self):
        return self.kv_lens.numel()

    @property
    def mtp(self):
        if not self.batch or self.q.shape[0] % self.batch:
            raise ValueError("Q must have the same number of rows per sequence")
        return self.q.shape[0] // self.batch


@dataclass
class PPUDecodeWorkspace:
    mtp: int
    chunk_pages: int
    max_splits: int
    workers: int
    partial: torch.Tensor
    lse: torch.Tensor  # Existing scalar buffer now holds the per-split maxima.
    out: torch.Tensor
    page_size: int
    kv_heads: int
    added_tokens: int
    offsets: torch.Tensor | None
    route: str = "thead_bf16_dynamic"
    grid_splits: int = 0
    half_page: bool = False
    chunk_tokens: torch.Tensor | None = None

    def is_reset(self) -> bool:
        # Every active split is overwritten on each launch. No persistent task counter.
        return True


def _validate_decode_output(out, q):
    if out.shape != q.shape or out.dtype != torch.bfloat16 or out.device != q.device or not out.is_contiguous():
        raise ValueError("output must be contiguous BF16 with Q shape and device")
    return out


def _validate_decode_inputs(inputs):
    q, k, v = inputs.q, inputs.k_cache, inputs.v_cache
    batch = inputs.batch
    if q.device.type != "cuda":
        raise ValueError("expected PPU tensors on the CUDA-compatible device")
    if k.device != q.device or v.device != q.device:
        raise ValueError("Q/K/V must be on the same device")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q/K/V must have matching dtypes")
    if q.dtype != torch.bfloat16:
        raise NotImplementedError("PPU dynamic decode supports BF16 Q/K/V only")
    if inputs.block_ids.ndim != 2 or inputs.block_ids.shape[0] != batch or inputs.block_ids.dtype != torch.int32:
        raise ValueError("block_ids must be a batch-major int32 page table")
    if inputs.kv_lens.shape != (batch,) or not inputs.kv_lens.is_contiguous() or inputs.kv_lens.dtype != torch.int32:
        raise ValueError("kv_lens must contain one contiguous int32 per sequence")
    if any(t.device != q.device for t in (inputs.block_ids, inputs.kv_lens)):
        raise ValueError("Decode metadata must be on the Q device")


def _plan_half_page_splits(lengths, page_size, kv_heads, units):
    """Choose the split size and grid capacity for single-warp paged reads."""
    # Aim for 16 pages (512 KiB of BF16 K/V) per program. Keep enough
    # independent reads in flight, without growing the partial reduction
    # past four programs per CU on large batches.
    # Work with host integers here. The launch grid and workspace size are
    # needed before graph capture, and each request needs at least one split.
    pages = [(n + page_size - 1) // page_size for n in lengths]
    total_pages = sum(pages)
    target = _ceil_div(total_pages * kv_heads, 16)
    budget = min(4 * units, max(5 * units // 2, target)) // kv_heads
    batch = len(lengths)
    if batch > budget:
        return None
    # Keep at least eight pages per split to amortize the partial stores.
    # Round each sequence separately so short sequences also consume a slot.
    longest = max(pages)
    lower = max(8, _ceil_div(total_pages, budget))
    # sum(ceil(p / size)) < total_pages / size + batch, so this
    # upper bound fits the budget even after per-request rounding.
    upper = min(longest, _ceil_div(total_pages, budget - batch + 1))
    while lower < upper:
        split_pages = (lower + upper) // 2
        splits = batch + sum((p - 1) // split_pages for p in pages)
        if splits > budget:
            lower = split_pages + 1
        else:
            upper = split_pages
    # With too little parallel work, prefer the full-page kernel.
    if lower >= longest:
        return None
    tasks = (batch + sum((p - 1) // lower for p in pages)) * kv_heads
    if tasks <= 2 * units:
        return None
    return lower, _ceil_div(tasks, units) * units


def prepare_decode(inputs, *, new_kv_included=None, task_map=None, output=None, splitk=True) -> PPUDecodeWorkspace:
    """Size the workspace and choose the launch grid for BF16 decode.

    Lengths include the current query by default. For implicit scheduling
    the decode kernel derives the active splits from live lengths on replay.
    During capture the caller must supply valid lengths and refresh any
    external task map in place whenever the split counts change.
    """
    if new_kv_included is None:
        new_kv_included = getattr(inputs, "new_kv_included", True)
    if task_map is None:
        task_map = getattr(inputs, "task_map", None)
    if output is None:
        output = getattr(inputs, "output", None)
    q, k, v = inputs.q, inputs.k_cache, inputs.v_cache
    mtp = inputs.mtp
    batch = inputs.batch
    if q.ndim != 3 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("expected rank-3 Q and matching rank-4 paged K/V")
    if q.shape[-1] != k.shape[-1] or not k.shape[2] or not q.shape[1] or q.shape[1] % k.shape[2]:
        raise ValueError("Q/K head dimensions or grouped-query head counts are incompatible")
    if q.shape[-1] != 128 or k.shape[1] not in (16, 32, 64):
        raise NotImplementedError("PPU decode supports head dimension 128 and page sizes 16, 32 or 64")
    if q.shape[1] // k.shape[2] not in (4, 8):
        raise NotImplementedError("PPU decode supports four or eight query heads per KV head")
    if batch < 1 or mtp < 1 or q.shape[0] != batch * mtp:
        raise ValueError("Q requires a nonempty batch with equally many rows per sequence")
    if batch > 2048 or mtp > 5:
        raise NotImplementedError("PPU decode supports at most 2048 requests and 5 query rows per request")
    _validate_decode_inputs(inputs)
    page_size = k.shape[1]
    added = 0 if new_kv_included else mtp
    capacity = inputs.block_ids.shape[1] * page_size
    with torch.cuda.device(q.device):
        capturing = torch.cuda.is_current_stream_capturing()
    # Graph capture cannot synchronize device metadata. Only size the launch
    # here. The kernels read the live lengths and split offsets on every replay.
    lengths = [capacity] * batch if capturing else [n + added for n in inputs.kv_lens.tolist()]
    if min(lengths) < mtp or max(lengths) > capacity:
        raise ValueError("KV lengths must fit in the page table")
    units = torch.cuda.get_device_properties(q.device).multi_processor_count
    tokens = sum(lengths)
    uneven = batch * max(lengths) > 2 * tokens
    offsets = None
    chunk_tokens = None
    half_page = False
    worker_limit = 2 * units
    if task_map is not None:
        if not splitk or task_map.device != q.device:
            raise ValueError("task_map requires splitk=True and must be on the Q device")
        if capturing:
            words = _view_task_map_as_int32(task_map)
            if words.numel() < _HEADER + batch + 1:
                raise ValueError("task_map cannot hold the requested batch")
            offsets = words[_HEADER : _HEADER + batch + 1]
            chunk_tokens = words[10:11]
            # 64 tokens is the smallest valid external split. The actual
            # chunk size stays in the device descriptor during capture.
            chunk_pages = 64 // page_size
        else:
            chunk, offsets = _validate_decode_task_map(task_map, lengths, k.shape[2], mtp, new_kv_included)
            chunk_pages = chunk // page_size
    elif not splitk:
        chunk_pages = inputs.block_ids.shape[1]
    else:
        min_chunk_pages = (256 if uneven else 512) // page_size
        target_pages = max(1, _ceil_div(tokens * k.shape[2], 2 * units * page_size))
        chunk_pages = max(min_chunk_pages, _next_power_of_two(target_pages))
        if mtp == 1 and page_size == 64:
            candidate = _plan_half_page_splits(lengths, page_size, k.shape[2], units)
            if candidate is not None:
                chunk_pages, worker_limit = candidate
                half_page = True
    max_splits = max(1, _ceil_div(inputs.block_ids.shape[1], chunk_pages))
    workers = min(worker_limit, batch * max_splits * k.shape[2])
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device) if output is None else _validate_decode_output(output, q)
    # Direct-only launches never touch the partial buffers.
    rows = mtp * q.shape[1]
    lse = torch.empty((batch, max_splits, rows) if max_splits > 1 else (0,), dtype=torch.float32, device=q.device)
    partial = torch.empty((*lse.shape, 128) if max_splits > 1 else (0,), dtype=torch.float32, device=q.device)
    # A full rectangular grid needs no prefix scan. Use the compact scheduler
    # for uneven split counts, externally scheduled work or oversubscribed grids.
    grid_splits = 0
    if (
        max_splits > 1
        and offsets is None
        and workers == batch * max_splits * k.shape[2]
        and min(lengths) > (max_splits - 1) * chunk_pages * page_size
    ):
        grid_splits = max_splits
    return PPUDecodeWorkspace(
        mtp, chunk_pages, max_splits, workers, partial, lse, out, page_size, k.shape[2], added, offsets,
        grid_splits=grid_splits,
        half_page=half_page,
        chunk_tokens=chunk_tokens,
    )


def attention_decode(inputs, workspace: PPUDecodeWorkspace, *, output=None):
    """Run paged decode with the current lengths and a preallocated workspace."""
    q, k, v = inputs.q, inputs.k_cache, inputs.v_cache
    mtp = workspace.mtp
    if q.shape != workspace.out.shape or q.device != workspace.out.device or inputs.mtp != mtp:
        raise ValueError("Q no longer matches the prepared PPU decode workspace")
    _validate_decode_inputs(inputs)
    if not 0 < inputs.block_ids.shape[1] <= workspace.max_splits * workspace.chunk_pages:
        raise ValueError("Page table capacity exceeds the prepared PPU decode workspace")
    if k.shape[1:] != (workspace.page_size, workspace.kv_heads, 128) or k.shape != v.shape:
        raise ValueError("KV page geometry differs from the prepared workspace")
    out = workspace.out if output is None else _validate_decode_output(output, q)
    with torch.cuda.device(q.device):
        return _launch_decode_kernels(inputs, workspace, out)


def _decode_index_type(q, k, v, block_ids, partial):
    """Choose an element offset type that also covers non-contiguous views."""
    # Storage size bounds every valid strided offset. numel() alone can
    # underestimate the address range of a view into a large KV cache.
    for tensor in (q, k, v, block_ids):
        if tensor.untyped_storage().nbytes() > (1 << 31) * tensor.element_size():
            return tl.int64
    # The contiguous output has q.numel() elements even if Q is broadcast.
    # The backend owns the contiguous partial buffer. Its LSE buffer is smaller.
    return tl.int64 if max(q.numel(), partial.numel()) > (1 << 31) else tl.int32


def _launch_decode_kernels(inputs, workspace: PPUDecodeWorkspace, out):
    q, k, v = inputs.q, inputs.k_cache, inputs.v_cache
    mtp = workspace.mtp
    hq, hkv = q.shape[1], k.shape[2]
    head_group = hq // hkv
    head_tile = min(4 if mtp == 5 else 8, _next_power_of_two(head_group))
    direct = workspace.max_splits == 1
    rows = _next_power_of_two(mtp * head_tile)
    if workspace.half_page:
        # The PPU compiler pads the MMA internally. Keep the softmax and
        # accumulator at the actual group width for single-token decode.
        tile, page_stages, num_warps = 32, 3, 1
    else:
        rows = max(16, rows)
        tile, page_stages, num_warps = workspace.page_size, 2, 4
    index_type = _decode_index_type(q, k, v, inputs.block_ids, workspace.partial)
    width = 16 if workspace.max_splits > 8 else 128
    # Only one program may read and then overwrite a scratch row. Fall back
    # to the packed format for unaligned views or output sharing input storage.
    row_scratch = (
        not direct
        and width == 128
        and out.data_ptr() % 4 == 0
        and all(
            out.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
            for source in (q, k, v, inputs.block_ids, inputs.kv_lens)
        )
    )
    _paged_decode_split_kv_kernel[(workspace.workers, _ceil_div(head_group, head_tile))](
        q,
        k,
        v,
        inputs.block_ids,
        inputs.kv_lens,
        workspace.offsets,
        workspace.chunk_tokens,
        workspace.partial,
        workspace.lse,
        out,
        inputs.batch,
        workspace.chunk_pages,
        workspace.max_splits,
        *q.stride(),
        k.stride(0),
        k.stride(1),
        k.stride(2) if hkv > 1 else 0,
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2) if hkv > 1 else 0,
        v.stride(3),
        *inputs.block_ids.stride(),
        hq,
        hkv,
        head_group,
        head_tile,
        mtp,
        rows,
        _next_power_of_two(inputs.batch),
        direct,
        row_scratch,
        workspace.grid_splits,
        tile,
        page_stages,
        workspace.page_size,
        workspace.added_tokens,
        index_type,
        num_warps=num_warps,
    )
    if not direct:
        # Parallelize wide reductions across head dimensions. Each program
        # writes a disjoint slice and still normalizes over all valid splits.
        split_limit = 128 if workspace.half_page else 64
        split_tile = min(split_limit, _next_power_of_two(workspace.max_splits))
        merge_warps = 2 if split_tile * width >= 2048 else num_warps
        _merge_decode_partials_kernel[(inputs.batch, mtp * hq, 128 // width)](
            workspace.partial,
            workspace.lse,
            inputs.kv_lens,
            workspace.chunk_tokens,
            out,
            workspace.chunk_pages,
            workspace.max_splits,
            mtp * hq,
            split_tile,
            width,
            workspace.max_splits <= split_limit,
            row_scratch,
            workspace.page_size,
            workspace.added_tokens,
            index_type,
            num_warps=merge_warps,
        )
    return out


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
    """Tencent calling convention: mtp counts draft tokens, not total query rows.

    The dynamic reduction does not use a split_flag. The PPU descriptor returned
    by assign_attention_decode_task is local to this backend.
    """
    inputs = PPUDynamicBF16Inputs(q, kcache, vcache, block_ids, num_seq_kvcache, new_kv_included, task_map, output)
    if inputs.mtp != mtp + 1:
        raise ValueError("expected mtp + 1 query rows per sequence")
    workspace = prepare_decode(inputs, splitk=splitk)
    return attention_decode(inputs, workspace)
