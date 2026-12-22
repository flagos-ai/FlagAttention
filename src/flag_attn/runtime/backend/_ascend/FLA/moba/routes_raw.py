# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Triton route histograms and Ascend TLE-Raw routing operations."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

MAX_TOPK = 8
_MAX_TILE_TOKENS = 2048
# Larger tiles share the same row buffer and cursors across two calls.
_MAX_CALL_TOKENS = 1024
# Cap flattened (tile, head) launch slices at the complex-kernel limit.
_MAX_PROGRAMS = 32768

try:  # FlagTree builds expose the TLE-Raw channel; plain Triton does not.
    import triton.experimental.tle.language.raw as tle_raw
    from triton.experimental.tle.raw import dialect

    _HAS_TLE_RAW = True
except ImportError:
    tle_raw = None
    dialect = None
    _HAS_TLE_RAW = False

if _HAS_TLE_RAW:
    _RAW_CPP = os.path.join(os.path.dirname(__file__), "_moba_routes_raw.cpp")

    @dialect(
        name="cann",
        file=_RAW_CPP,
        extern_func_name="moba_sort_topk",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
    )
    def _sort_topk_op(*args, **kwargs):
        ...

    @dialect(
        name="cann",
        file=_RAW_CPP,
        extern_func_name="moba_routes_bucket",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
    )
    def _bucket_op(*args, **kwargs):
        ...

    @dialect(
        name="cann",
        file=_RAW_CPP,
        extern_func_name="moba_gather_rows",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def _gather_rows_op(*args, **kwargs):
        ...
else:
    _sort_topk_op = None
    _gather_rows_op = None


def _raw_available(selected_chunks) -> bool:
    if not _HAS_TLE_RAW:
        return False
    if selected_chunks.device.type != "npu":
        return False
    if not 1 <= selected_chunks.shape[0] <= MAX_TOPK:
        return False
    if selected_chunks.dtype != torch.int32:
        return False
    return True


if _HAS_TLE_RAW:

    @triton.jit(do_not_specialize=["program_offset"])
    def _route_hist_kernel(
        sel_ptr,
        counts_ptr,
        num_tokens,
        program_offset,
        BT: tl.constexpr,
        NC: tl.constexpr,
        H: tl.constexpr,
        TOPK: tl.constexpr,
    ):
        cell = program_offset + tl.program_id(0)
        head = cell % H
        tokens = (cell // H) * BT + tl.arange(0, BT)
        ranks = tl.arange(0, TOPK)
        offsets = (ranks[:, None] * H + head) * num_tokens + tokens[None, :]
        ids = tl.load(sel_ptr + offsets)
        # Histogram bins cover [0, NC), excluding the -1 padding.
        count = tl.histogram(tl.reshape(ids, (TOPK * BT,)), NC)
        tl.store(counts_ptr + cell * NC + tl.arange(0, NC), count)

    @triton.jit
    def _small_route_hist_kernel(
        sel_ptr,
        counts_ptr,
        chunk_ends_ptr,
        num_tokens,
        num_programs,
        H: tl.constexpr,
        NC: tl.constexpr,
        BT: tl.constexpr,
        TOPK: tl.constexpr,
        BC: tl.constexpr,
        STEP: tl.constexpr,
        SLOTS: tl.constexpr,
    ):
        """Count a small range of chunk ids together using vector reductions."""
        groups = tl.cdiv(NC, BC)
        for pid in range(tl.program_id(0), num_programs, tl.num_programs(0)):
            cell = pid // groups
            head = cell % H
            tile = cell // H
            first = (pid % groups) * BC
            cols = first + tl.arange(0, BC)
            active = True
            if SLOTS > 0:
                # Groups may straddle packed sequences. Use the last sequence's end.
                end_slot = tl.minimum(NC, ((first + BC - 1) // SLOTS + 1) * SLOTS)
                earliest = tl.load(chunk_ends_ptr + first)
                latest = tl.load(chunk_ends_ptr + end_slot - 1)
                active = (earliest < (tile + 1) * BT) & (latest > tile * BT)
            count = tl.zeros((BC,), tl.float32)
            if active:
                for part in range(0, BT // STEP):
                    tokens = tile * BT + part * STEP + tl.arange(0, STEP)
                    for rank in tl.static_range(TOPK):
                        ids = tl.load(sel_ptr + (rank * H + head) * num_tokens + tokens)
                        matches = ids[None, :] == cols[:, None]
                        count += tl.sum(matches.to(tl.float32), axis=1)
            tl.store(counts_ptr + cell * NC + cols, count.to(tl.int32), mask=cols < NC)

    @triton.jit(do_not_specialize=["program_offset"])
    def _route_bucket_kernel(
        sel_ptr,
        cursor_ptr,
        out_rows_ptr,
        pos_ptr,
        num_tokens,
        program_offset,
        BT: tl.constexpr,
        NC: tl.constexpr,
        H: tl.constexpr,
        TOPK: tl.constexpr,
        CALL: tl.constexpr,
        NCALL: tl.constexpr,
    ):
        """Bucket one (tile, head); a 2*CALL tile is streamed as two calls.

        Both calls share the packed cursors and row buffer. Each call writes
        its own rank-major positions.
        """
        cell = program_offset + tl.program_id(0)
        tile = cell // H
        head = cell % H
        cursors = tl.load(cursor_ptr + cell * NC + tl.arange(0, NC))
        out_t = tl.full([TOPK * BT], -1, dtype=tl.int32)
        ranks = tl.arange(0, TOPK)
        tokens = tl.arange(0, CALL)
        for part in tl.static_range(NCALL):
            first = tile * BT + part * CALL
            offsets = (ranks[:, None] * H + head) * num_tokens + first + tokens[None, :]
            ids = tl.load(sel_ptr + offsets)
            pos_t = tl.full([TOPK * CALL], -1, dtype=tl.int32)
            cursors, out_t, pos_t = tle_raw.call(
                _bucket_op,
                [ids, head, H, first * H, cursors, out_t, pos_t],
                output_indices=[4, 5, 6],
            )
            start = (cell * NCALL + part) * (TOPK * CALL)
            tl.store(pos_ptr + start + tl.arange(0, TOPK * CALL), pos_t)
        tl.store(
            out_rows_ptr + cell * (TOPK * BT) + tl.arange(0, TOPK * BT), out_t
        )


#: Use a single-call tile for short inputs and stream larger token tiles.
_SMALL_SEQLEN = 32768


def tile_tokens_for_raw(seqlen: int) -> int:
    """Choose a UB-safe power-of-two token tile."""
    limit = _MAX_TILE_TOKENS if seqlen >= _SMALL_SEQLEN else _MAX_CALL_TOKENS
    return min(limit, triton.next_power_of_2(max(seqlen, 1)))


def _pad_route_tokens(selected_chunks, tile: int):
    """Pad only route ids; -1 slots contribute neither counts nor query rows."""
    padding = (-selected_chunks.shape[-1]) % tile
    if padding == 0:
        return selected_chunks
    return torch.nn.functional.pad(selected_chunks, (0, padding), value=-1)


def route_cell_hist(selected_chunks, num_chunks: int, chunk_ends=None) -> torch.Tensor | None:
    """Count routes per tile, head and chunk. Dense ends are [batch, slots]."""
    topk, num_heads, num_tokens = selected_chunks.shape
    if num_tokens == 0 or not _raw_available(selected_chunks):
        return None
    tile = tile_tokens_for_raw(num_tokens)
    selected_chunks = _pad_route_tokens(selected_chunks, tile)
    num_tokens = selected_chunks.shape[-1]
    n_blocks = num_tokens // tile
    counts = torch.empty(
        (n_blocks * num_heads * num_chunks,),
        device=selected_chunks.device,
        dtype=torch.int32,
    )
    num_programs = n_blocks * num_heads
    # Limit repeated scans when many historical chunks can overlap a token tile.
    slots = chunk_ends.shape[1] if chunk_ends is not None and chunk_ends.ndim == 2 else 0
    bounded = 0 < slots <= 256 and num_chunks <= 512
    if bounded or (num_chunks <= 128 and tile <= _MAX_CALL_TOKENS):
        block_chunks = 8
        programs = num_programs * triton.cdiv(num_chunks, block_chunks)
        _small_route_hist_kernel[(min(_MAX_PROGRAMS, programs),)](
            selected_chunks,
            counts,
            chunk_ends if slots else selected_chunks,
            num_tokens,
            programs,
            H=num_heads,
            NC=num_chunks,
            BT=tile,
            TOPK=topk,
            BC=block_chunks,
            STEP=min(tile, _MAX_CALL_TOKENS),
            SLOTS=slots,
        )
        return counts.view(n_blocks, num_heads, num_chunks)

    for program_offset in range(0, num_programs, _MAX_PROGRAMS):
        _route_hist_kernel[(min(_MAX_PROGRAMS, num_programs - program_offset),)](
            selected_chunks,
            counts,
            num_tokens,
            program_offset,
            BT=tile,
            NC=num_chunks,
            H=num_heads,
            TOPK=topk,
            num_warps=1,
        )
    return counts.view(n_blocks, num_heads, num_chunks)


def route_cell_bucket(selected_chunks, start3, base3) -> tuple | None:
    """Per-cell runs (``out_rows``) and compact per-slot positions."""
    topk, num_heads, num_tokens = selected_chunks.shape
    n_blocks = start3.shape[0]
    if num_tokens == 0 or not _raw_available(selected_chunks):
        return None
    tile = tile_tokens_for_raw(num_tokens)
    selected_chunks = _pad_route_tokens(selected_chunks, tile)
    staged_tokens = selected_chunks.shape[-1]
    if n_blocks * tile != staged_tokens:
        raise ValueError("Raw histogram and bucket tile layouts must match")
    device = selected_chunks.device
    # Tail route ids are -1, so each Raw call receives a full power-of-two tile.
    call = min(tile, _MAX_CALL_TOKENS)
    n_calls = tile // call
    out_rows = torch.empty(
        (n_blocks * num_heads, topk * tile), device=device, dtype=torch.int32
    )
    pos_tile = torch.empty(
        (n_blocks * num_heads, n_calls, topk * call),
        device=device, dtype=torch.int32,
    )
    # One 64-bit cursor per chunk: local row offset below, compact position above.
    packed = torch.stack((start3, base3), dim=-1).view(torch.int64)
    num_programs = n_blocks * num_heads
    for program_offset in range(0, num_programs, _MAX_PROGRAMS):
        _route_bucket_kernel[(min(_MAX_PROGRAMS, num_programs - program_offset),)](
            selected_chunks,
            packed,
            out_rows,
            pos_tile,
            staged_tokens,
            program_offset,
            BT=tile,
            NC=start3.shape[2],
            H=num_heads,
            TOPK=topk,
            CALL=call,
            NCALL=n_calls,
            num_warps=1,
        )
    # [tile, head, call, rank, token] -> [rank, token * num_heads + head]
    positions = (
        pos_tile.view(n_blocks, num_heads, n_calls, topk, call)
        .permute(3, 0, 2, 4, 1)
        .contiguous()
        .view(topk, num_heads * staged_tokens)
    )
    positions = positions[:, :num_heads * num_tokens].contiguous()
    return out_rows, positions
