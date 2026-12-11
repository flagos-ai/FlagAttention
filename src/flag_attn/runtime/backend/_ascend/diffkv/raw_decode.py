# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from pathlib import Path
import os

import torch
import triton
import triton.language as tl

from triton.experimental.tle.language import raw
from triton.experimental.tle.raw import dialect
from triton.experimental.tle.raw.cann.runtime import _find_ccec, _find_llvm_link, _template_include_dirs
from triton.compiler.errors import CompilationError, MLIRCompilationError

from .diffkv_decode import _diffkv_reduce_kernel
from .launch import cached_launch


_PAGE_SIZE = 16
_TILE_TOKENS = 512
_LONG_SPLITS = 8
_LONG_MIN_TOKENS = 32768
_LOOP_UNROLL = 1
_KEY_DIM = 192
_VALUE_DIM = 128
_SOURCE = Path(__file__).with_name("raw_gather_pages.cpp")
_DIRECT_KERNELS = {}
if not _SOURCE.is_file():
    raise ImportError("DiffKV TLE Raw source is unavailable")


@dialect(
    name="cann",
    file=str(_SOURCE),
    extern_func_name="diffkv_gather_pages_bf16",
    pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
)
def _gather_pages(*args):
    ...


@triton.jit
def _load_pages(source, page_ids, zeros, first, end, WIDTH: tl.constexpr,
                TILE: tl.constexpr, STRIDES: tl.constexpr):
    return raw.call(
        _gather_pages,
        [
            source, page_ids, zeros, tl.full((), TILE, tl.int64),
            tl.full((), WIDTH, tl.int64), tl.full((), STRIDES[0], tl.int64),
            tl.full((), STRIDES[1], tl.int64), first.to(tl.int64), end.to(tl.int64),
            tl.full((TILE, WIDTH), 0, tl.bfloat16),
        ],
        output_indices=[9],
    )


@triton.jit
def _decode_raw(
    q, k, v, tables, lengths, zeros, out, o_part, m_part, l_part, scale,
    CACHE_ROWS: tl.constexpr, TABLE_WIDTH: tl.constexpr, KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr, TILE: tl.constexpr, K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr, WINDOW: tl.constexpr, SPLITS: tl.constexpr,
    UNROLL: tl.constexpr,
):
    kv_head = tl.program_id(0)
    batch = tl.program_id(1)
    length = tl.load(lengths + batch)
    if SPLITS > 1:
        segment = tl.program_id(2)
        chunk = tl.cdiv(length, SPLITS * TILE) * TILE
        start = segment * chunk
        end = tl.minimum(start + chunk, length)
    else:
        start = tl.maximum(0, length - WINDOW) if WINDOW > 0 else 0
        end = length
    first_page = start // 16
    first_token = first_page * 16

    k_source = tl.make_block_ptr(
        k + kv_head.to(tl.int64) * K_STRIDES[2], (CACHE_ROWS, 192),
        (K_STRIDES[1], 1), (0, 0), (TILE, 192), (1, 0),
    )
    v_source = tl.make_block_ptr(
        v + kv_head.to(tl.int64) * V_STRIDES[2], (CACHE_ROWS, 128),
        (V_STRIDES[1], 1), (0, 0), (TILE, 128), (1, 0),
    )
    zero_page = tl.make_block_ptr(zeros, (16, 192), (192, 1), (0, 0), (16, 192), (1, 0))
    row = (batch * KV_HEADS + kv_head) * GROUP
    q_source = tl.make_block_ptr(q + row * 192, (GROUP, 192), (192, 1), (0, 0), (GROUP, 192), (1, 0))
    query = tl.load(q_source)
    table = tables + batch.to(tl.int64) * TABLE_WIDTH

    row_max = tl.full((GROUP,), -1.0e30, tl.float32)
    denominator = tl.full((GROUP,), 0, tl.float32)
    accumulator = tl.full((GROUP, 128), 0, tl.float32)
    tokens = tl.arange(0, TILE)
    for tile in tl.range(tl.maximum(0, tl.cdiv(end - first_token, TILE)), loop_unroll_factor=UNROLL):
        tile_start = first_token + tile * TILE
        lo = tl.maximum(0, start - tile_start)
        hi = tl.minimum(TILE, end - tile_start)
        valid = (tokens >= lo) & (tokens < hi)
        page_ids = tl.make_block_ptr(
            table, (TABLE_WIDTH, 1), (1, 1), (first_page + tile * (TILE // 16), 0),
            (TILE // 16, 1), (1, 0),
        )
        key = _load_pages(k_source, page_ids, zero_page, lo, hi, 192, TILE, K_STRIDES)
        scores = tl.dot(query, tl.trans(key)) * scale
        scores = tl.where(valid[None, :], scores, -1.0e30)
        value = _load_pages(v_source, page_ids, zero_page, lo, hi, 128, TILE, V_STRIDES)

        next_max = tl.maximum(row_max, tl.max(scores, 1))
        rescale = tl.exp(row_max - next_max)
        prob = tl.exp(scores - next_max[:, None])
        prob = tl.where(valid[None, :], prob, 0.0)
        denominator = denominator * rescale + tl.sum(prob, 1)
        accumulator = tl.dot(prob.to(tl.bfloat16), value, accumulator * rescale[:, None])
        row_max = next_max

    rows = row + tl.arange(0, GROUP)
    features = tl.arange(0, 128)
    if SPLITS == 1:
        result = accumulator / tl.where(denominator > 0.0, denominator, 1.0)[:, None]
        tl.store(out + rows[:, None] * 128 + features[None, :], result)
    else:
        partial_row = rows * SPLITS + segment
        tl.store(o_part + partial_row[:, None] * 128 + features[None, :], accumulator)
        tl.store(m_part + partial_row, row_max)
        tl.store(l_part + partial_row, denominator)


def supports_raw_decode(query, key_cache, value_cache):
    if (
        query.dtype != torch.bfloat16
        or key_cache.shape[1] != _PAGE_SIZE
        or key_cache.shape[2] == 0
        or query.shape[1] // key_cache.shape[2] not in (8, 16)
        or key_cache.shape[-1] != _KEY_DIM
        or value_cache.shape[-1] != _VALUE_DIM
    ):
        return False

    for cache in (key_cache, value_cache):
        strides = cache.stride()
        # BF16 ND2NZ reads 32-byte blocks and takes a 16-bit source row stride.
        if (
            strides[-1] != 1
            or cache.data_ptr() % 32
            or not cache.shape[-1] <= strides[1] <= 65535
            or any(stride % 16 for stride in strides[:3])
        ):
            return False
    return True


@lru_cache(maxsize=1)
def _raw_toolchain_available():
    if not any((Path(directory) / "Utils.h").is_file() for directory in _template_include_dirs()):
        return False
    try:
        _find_llvm_link(_find_ccec())
    except RuntimeError:
        return False
    return True


def try_raw_decode(query, key_cache, value_cache, lengths, tables, out, scale, window_size):
    if not supports_raw_decode(query, key_cache, value_cache) or not _raw_toolchain_available():
        return False
    try:
        launch_raw_decode(query, key_cache, value_cache, lengths, tables, out, scale, window_size)
    except (CompilationError, MLIRCompilationError):
        return False
    return True


@lru_cache(maxsize=16)
def _zero_page(device, dtype):
    zeros = torch.zeros((_PAGE_SIZE, _KEY_DIM), dtype=dtype, device=device)
    # The page is shared across streams and is never written after initialization.
    torch.npu.synchronize(device)
    return zeros


def launch_raw_decode(query, key_cache, value_cache, lengths, tables, out, scale, window_size):
    batch, query_heads, _ = query.shape
    cache_pages, _, kv_heads, _ = key_cache.shape
    if cache_pages == 0:
        out.zero_()
        return
    # Both operands use this page for lanes outside the active sequence or window.
    zeros = _zero_page(query.device, query.dtype)
    splits = _LONG_SPLITS if window_size < 0 and tables.shape[1] * _PAGE_SIZE >= _LONG_MIN_TOKENS else 1
    if splits == 1:
        o_part = m_part = l_part = out
    else:
        o_part = torch.empty((batch, query_heads, splits, _VALUE_DIM), device=query.device, dtype=torch.float32)
        m_part = torch.empty((batch, query_heads, splits), device=query.device, dtype=torch.float32)
        l_part = torch.empty_like(m_part)
    grid = (kv_heads, batch, splits)
    tensors = (query, key_cache, value_cache, tables, lengths, zeros, out,
               o_part, m_part, l_part)
    key = (query.device.index, batch, query_heads, cache_pages, tables.shape[1],
           key_cache.stride(), value_cache.stride(), window_size, splits)
    direct = _DIRECT_KERNELS.get(key)
    if direct is not None and splits == 1 and os.environ.get("FLAGATTN_DIFFKV_RAW_DIRECT", "1") != "0":
        from .short_launch import _host_module
        host = _host_module()
        if host is not None:
            compiled, workspace, name = direct
            host.run_raw(*tensors, scale, *grid, compiled.function, workspace, name)
            return
    kernel = cached_launch(
        _decode_raw, grid,
        (query, key_cache, value_cache, tables, lengths, zeros, out,
         o_part, m_part, l_part, scale),
        (cache_pages * _PAGE_SIZE, tables.shape[1], kv_heads,
         query_heads // kv_heads, _TILE_TOKENS, key_cache.stride(),
         value_cache.stride(), window_size, splits, _LOOP_UNROLL),
        {"enable_legacy_insert_load_store_for_mix_cv": True},
    )
    if kernel is not None and splits == 1:
        if len(_DIRECT_KERNELS) >= 128:
            _DIRECT_KERNELS.clear()
        _DIRECT_KERNELS[key] = (kernel, kernel.metadata.workspace_size, kernel.name)
    if splits > 1:
        cached_launch(
            _diffkv_reduce_kernel, (batch * query_heads,),
            (o_part, m_part, l_part, out),
            (_VALUE_DIM, splits, splits),
        )
