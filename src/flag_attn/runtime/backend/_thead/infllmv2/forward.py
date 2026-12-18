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

"""Forward implementation for continuous-packed InfLLM-V2 attention."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from flag_attn import runtime

from .backward import sparse_backward


def compressed_lengths(
    cu_seqlens: torch.Tensor,
    kernel_size: int,
    stride: int,
) -> torch.Tensor:
    """Return packed cumulative lengths after sliding-window compression."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    counts = torch.where(lengths >= kernel_size, (lengths - kernel_size) // stride + 1, 0)
    out = torch.zeros_like(cu_seqlens)
    out[1:] = torch.cumsum(counts, dim=0)
    return out


def _check_device_contiguous(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        if tensor.device.type != runtime.device.name:
            raise ValueError("InfLLM-V2 Triton kernels require T-Head device tensors")
        if not tensor.is_contiguous():
            raise ValueError("InfLLM-V2 Triton kernels require contiguous tensors")


@triton.jit
def _compress_k_kernel(
    k_ptr,
    out_ptr,
    cu_in_ptr,
    cu_out_ptr,
    hkv: tl.constexpr,
    d: tl.constexpr,
    kernel_size: tl.constexpr,
    stride: tl.constexpr,
    block_window: tl.constexpr,
    block_d: tl.constexpr,
):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    in_start = tl.load(cu_in_ptr + batch)
    in_end = tl.load(cu_in_ptr + batch + 1)
    out_start = tl.load(cu_out_ptr + batch)
    out_end = tl.load(cu_out_ptr + batch + 1)
    if out_start + chunk >= out_end:
        return
    offs_w = tl.arange(0, block_window)
    offs_d = tl.arange(0, block_d)
    token = in_start + chunk * stride + offs_w
    ptrs = k_ptr + token[:, None] * hkv * d + head * d + offs_d[None, :]
    values = tl.load(
        ptrs,
        mask=(offs_w[:, None] < kernel_size) & (token[:, None] < in_end) & (offs_d[None, :] < d),
        other=0.0,
    ).to(tl.float32)
    mean = tl.sum(values, axis=0) / kernel_size
    out_ptrs = out_ptr + (out_start + chunk) * hkv * d + head * d + offs_d
    tl.store(out_ptrs, mean, mask=offs_d < d)


def compress_k(
    k: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    kernel_size: int,
    stride: int,
    max_seqlen_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton mean-pooling compression for packed ``[Tk, Hkv, D]`` keys."""
    _check_device_contiguous(k, cu_seqlens_k)
    if cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_k must be int32")
    batch = cu_seqlens_k.numel() - 1
    if max_seqlen_k is not None and k.shape[0] == batch * max_seqlen_k:
        # Every sequence reaches the declared maximum. No device scalar reads.
        max_chunks = max(0, (max_seqlen_k - kernel_size) // stride + 1)
        total_out = batch * max_chunks
        if max_chunks:
            cu_out = torch.arange(0, total_out + 1, max_chunks, device=k.device, dtype=torch.int32)
        else:
            cu_out = torch.zeros_like(cu_seqlens_k)
    else:
        cu_out = compressed_lengths(cu_seqlens_k, kernel_size, stride)
        total_out = int(cu_out[-1].item())
        max_chunks = int((cu_out[1:] - cu_out[:-1]).max().item()) if total_out else 0
    out = torch.empty((total_out, k.shape[1], k.shape[2]), device=k.device, dtype=k.dtype)
    if not total_out:
        return out, cu_out
    block_window = triton.next_power_of_2(kernel_size)
    block_d = triton.next_power_of_2(k.shape[2])
    _compress_k_kernel[(max_chunks, k.shape[1], cu_seqlens_k.numel() - 1)](
        k,
        out,
        cu_seqlens_k,
        cu_out,
        hkv=k.shape[1],
        d=k.shape[2],
        kernel_size=kernel_size,
        stride=stride,
        block_window=block_window,
        block_d=block_d,
        num_warps=4,
        num_stages=1,
    )
    return out, cu_out


@triton.autotune(
    configs=[
        triton.Config({"block_q": 1, "block_n": 128}, num_warps=4, num_stages=1),
        triton.Config({"block_q": 1, "block_n": 128}, num_warps=4, num_stages=2),
        triton.Config({"block_q": 4, "block_n": 64}, num_warps=4, num_stages=1),
        triton.Config({"block_q": 4, "block_n": 32}, num_warps=2, num_stages=1),
        triton.Config({"block_q": 4, "block_n": 32}, num_warps=2, num_stages=2),
    ],
    key=["d", "group", "causal", "tune_key"],
    cache_results=True,
)
@triton.jit
def _stage1_kernel(
    q_ptr,
    k1_ptr,
    k2_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k1_ptr,
    cu_k2_ptr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    max_k1,
    scale,
    k1_stride: tl.constexpr,
    k2_stride: tl.constexpr,
    causal: tl.constexpr,
    tune_key: tl.constexpr,
    block_q: tl.constexpr,
    block_g: tl.constexpr,
    block_d: tl.constexpr,
    block_n: tl.constexpr,
):
    q_local_start = tl.program_id(0) * block_q
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local_start >= q_end:
        return
    k1_start = tl.load(cu_k1_ptr + batch)
    k1_end = tl.load(cu_k1_ptr + batch + 1)
    k2_start = tl.load(cu_k2_ptr + batch)
    k2_end = tl.load(cu_k2_ptr + batch + 1)
    k1_len = k1_end - k1_start
    k2_len = k2_end - k2_start
    q_len = q_end - q_start
    offs_q = tl.arange(0, block_q)
    q_local = q_local_start + offs_q
    q_index = q_start + q_local
    q_mask = q_index < q_end

    offs_g = tl.arange(0, block_g)
    offs_d = tl.arange(0, block_d)
    q_ptrs = q_ptr + q_index[:, None, None] * hq * d + (hk * group + offs_g[None, :, None]) * d + offs_d[None, None, :]
    q = tl.load(
        q_ptrs,
        mask=q_mask[:, None, None] & (offs_g[None, :, None] < group) & (offs_d[None, None, :] < d),
        other=0.0,
    )
    q = tl.reshape(q, [block_q * block_g, block_d])

    m = tl.full((block_q, block_g), float("-inf"), tl.float32)
    l = tl.zeros((block_q, block_g), tl.float32)
    # Align in COMPRESSED coordinates. Integer divisions here match positive
    # sequence lengths with C++ truncation toward zero, including Lq < stride.
    coarse_stride = tl.where(k1_len == k2_len, k1_stride, k2_stride)
    coarse_q_len = tl.maximum(0, q_len - coarse_stride + 1) // coarse_stride
    coarse_right = tl.maximum(0, (q_local + 1) // coarse_stride - 1 + k2_len - coarse_q_len)
    # A single suffix query sees all compressed keys, even in mixed-length batches.
    coarse_right = tl.where(q_len == 1, k2_len, coarse_right)
    coarse_limit = k2_len
    if causal:
        coarse_limit = tl.minimum(k2_len, tl.max(tl.where(q_mask, coarse_right, 0), axis=0))
    offs_n = tl.arange(0, block_n)
    for start_n in tl.range(0, coarse_limit, block_n):
        pos = start_n + offs_n
        k_ptrs = k2_ptr + (k2_start + pos[None, :]) * hkv * d + hk * d + offs_d[:, None]
        kval = tl.load(k_ptrs, mask=(offs_d[:, None] < d) & (pos[None, :] < k2_len), other=0.0)
        logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
        valid = q_mask[:, None] & (pos[None, :] < k2_len)
        if causal:
            valid = valid & (pos[None, :] < coarse_right[:, None])
        logits = tl.where(
            valid[:, None, :] & (offs_g[None, :, None] < group),
            logits,
            float("-inf"),
        )
        tile_m = tl.max(logits, axis=2)
        new_m = tl.maximum(m, tile_m)
        alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
        p = tl.where(
            valid[:, None, :] & (offs_g[None, :, None] < group),
            tl.exp(logits - new_m[:, :, None]),
            0.0,
        )
        l = l * alpha + tl.sum(p, axis=2)
        m = new_m
    lse = m + tl.log(l)

    fine_q_len = tl.maximum(0, q_len - k1_stride + 1) // k1_stride
    fine_right = tl.maximum(0, (q_local + 1) // k1_stride - 1 + k1_len - fine_q_len)
    fine_right = tl.where(q_len == 1, k1_len, fine_right)
    fine_limit = k1_len
    if causal:
        fine_limit = tl.minimum(k1_len, tl.max(tl.where(q_mask, fine_right, 0), axis=0))
    # The launcher zero-initializes the output, including skipped causal tiles.
    for start_n in tl.range(0, fine_limit, block_n):
        pos = start_n + offs_n
        k_ptrs = k1_ptr + (k1_start + pos[None, :]) * hkv * d + hk * d + offs_d[:, None]
        kval = tl.load(k_ptrs, mask=(offs_d[:, None] < d) & (pos[None, :] < k1_len), other=0.0)
        logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
        valid_n = q_mask[:, None] & (pos[None, :] < k1_len)
        if causal:
            valid_n = valid_n & (pos[None, :] < fine_right[:, None])
        valid_g = offs_g < group
        probs = tl.where(
            valid_g[None, :, None] & valid_n[:, None, :] & (l[:, :, None] > 0.0),
            tl.exp(logits - lse[:, :, None]),
            0.0,
        )
        score = tl.sum(probs, axis=1)
        out_ptrs = out_ptr + hk * total_q * max_k1 + q_index[:, None] * max_k1 + pos[None, :]
        tl.store(out_ptrs, score, mask=q_mask[:, None] & (pos[None, :] < k1_len))


def stage1(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k1: torch.Tensor,
    cu_seqlens_k2: torch.Tensor,
    max_seqlen_q: int,
    k1_stride: int = 16,
    k2_stride: int = 64,
    softmax_scale: float | None = None,
    causal: bool = True,
    cu_seqlens_k: torch.Tensor | None = None,
    max_k1: int | None = None,
) -> torch.Tensor:
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    _check_device_contiguous(q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k)
    total_q, hq, d = q.shape
    hkv = k1.shape[1]
    if hq % hkv:
        raise ValueError("number of query heads must be divisible by KV heads")
    group = hq // hkv
    if max_k1 is None:
        max_k1 = int(torch.max(cu_seqlens_k1[1:] - cu_seqlens_k1[:-1]).item())
    # Accumulate in FP32 and round once when storing scores in the query dtype.
    out = torch.zeros((hkv, total_q, max_k1), dtype=q.dtype, device=q.device)
    if max_k1 == 0:
        return out
    scale = softmax_scale if softmax_scale is not None else d**-0.5
    tune_key = triton.next_power_of_2(max_seqlen_q)

    def grid(meta):
        return (
            triton.cdiv(max_seqlen_q, meta["block_q"]),
            hkv,
            cu_seqlens_q.numel() - 1,
        )

    _stage1_kernel[grid](
        q,
        k1,
        k2,
        out,
        cu_seqlens_q,
        cu_seqlens_k1,
        cu_seqlens_k2,
        hq=hq,
        hkv=hkv,
        group=group,
        d=d,
        total_q=total_q,
        max_k1=max_k1,
        scale=scale,
        k1_stride=k1_stride,
        k2_stride=k2_stride,
        causal=causal,
        tune_key=tune_key,
        block_g=max(16, triton.next_power_of_2(group)),
        block_d=triton.next_power_of_2(d),
    )
    return out


@triton.jit
def _pool_scores_kernel(
    score_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k1_ptr,
    cu_k_ptr,
    total_q,
    max_k1,
    max_blocks,
    block_size: tl.constexpr,
    block_stride: tl.constexpr,
    pool_window: tl.constexpr,
    pad: tl.constexpr,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    block_b: tl.constexpr,
    valid_only: tl.constexpr,
):
    q_local = tl.program_id(0)
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local >= q_end:
        return
    k1_len = tl.load(cu_k1_ptr + batch + 1) - tl.load(cu_k1_ptr + batch)
    q_len = q_end - q_start
    k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
    q_position = k_len - q_len + q_local
    offs_b = tl.arange(0, block_b)
    active = offs_b < max_blocks
    if valid_only:
        # TopK reads only the visible prefix of each row.
        valid_blocks = tl.minimum(
            max_blocks,
            tl.minimum(
                (k_len + block_size - 1) // block_size,
                (q_position + block_size) // block_size,
            ),
        )
        active = active & (offs_b < valid_blocks)
    q_block = q_position // block_size
    forced = (offs_b < init_blocks) | ((q_block >= offs_b) & (q_block <= offs_b + local_blocks))
    pooled = tl.full((block_b,), float("-inf"), tl.float32)
    for j in tl.static_range(0, pool_window):
        fine = offs_b * block_stride - pad + j
        ptrs = score_ptr + hk * total_q * max_k1 + (q_start + q_local) * max_k1 + fine
        value = tl.load(
            ptrs,
            mask=active & (~forced) & (fine >= 0) & (fine < k1_len),
            other=float("-inf"),
        )
        pooled = tl.maximum(pooled, value)
    pooled = tl.where(forced, float("inf"), pooled)
    out_ptrs = out_ptr + hk * total_q * max_blocks + (q_start + q_local) * max_blocks + offs_b
    tl.store(out_ptrs, pooled, mask=active)


def pool_scores(
    score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k1: torch.Tensor,
    max_seqlen_q: int,
    kernel_size: int = 32,
    kernel_stride: int = 16,
    block_size: int = 64,
    init_blocks: int = 1,
    local_blocks: int = 32,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_k: int | None = None,
    *,
    _valid_only: bool = False,
) -> torch.Tensor:
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    max_seqlen_k = max_seqlen_q if max_seqlen_k is None else max_seqlen_k
    _check_device_contiguous(score, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k)
    hkv, total_q, max_k1 = score.shape
    max_blocks = math.ceil(max_seqlen_k / block_size)
    out = torch.empty((hkv, total_q, max_blocks), dtype=score.dtype, device=score.device)
    if max_blocks == 0:
        return out
    pool_window = kernel_size // kernel_stride + block_size // kernel_stride - 1
    _pool_scores_kernel[(max_seqlen_q, hkv, cu_seqlens_q.numel() - 1)](
        score,
        out,
        cu_seqlens_q,
        cu_seqlens_k1,
        cu_seqlens_k,
        total_q,
        max_k1,
        max_blocks,
        block_size=block_size,
        block_stride=block_size // kernel_stride,
        pool_window=pool_window,
        pad=kernel_size // kernel_stride - 1,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        block_b=triton.next_power_of_2(max_blocks),
        valid_only=_valid_only,
        num_warps=4,
        num_stages=1,
    )
    return out


@triton.jit
def _topk_float_to_ordered_key(x_bits):
    sign_bit = tl.full(x_bits.shape, 0x80000000, dtype=tl.uint32)
    full_mask = tl.full(x_bits.shape, 0xFFFFFFFF, dtype=tl.uint32)
    return x_bits ^ tl.where((x_bits & sign_bit) != 0, full_mask, sign_bit)


@triton.jit
def _topk_index_to_key(index):
    max_u16 = tl.full(index.shape, 0xFFFF, dtype=tl.uint32)
    return max_u16 - index.to(tl.uint32)


@triton.jit
def _topk_key_to_index(index_key):
    max_u16 = tl.full(index_key.shape, 0xFFFF, dtype=tl.uint32)
    return (max_u16 - index_key.to(tl.uint32)).to(tl.int32)


@triton.jit
def _select_blocks_streaming_kernel(
    score_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k_ptr,
    total_q,
    max_blocks,
    block_size: tl.constexpr,
    topk: tl.constexpr,
    block_b: tl.constexpr,
):
    """Packed-key exact TopK with a streaming tile merge."""
    tl.static_assert(block_b >= topk)
    q_local = tl.program_id(0)
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local >= q_end:
        return

    q_len = q_end - q_start
    k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
    q_position = k_len - q_len + q_local
    valid_blocks = tl.minimum(
        max_blocks,
        tl.minimum(
            (k_len + block_size - 1) // block_size,
            (q_position + block_size) // block_size,
        ),
    )
    q_index = q_start + q_local
    offs_t = tl.arange(0, topk)
    out_ptrs = out_ptr + hk * total_q * topk + q_index * topk + offs_t

    # Causal rows with N <= K select every visible block.  Their canonical
    # output is already the ascending identity, so scores need not be loaded.
    if valid_blocks <= topk:
        selected = tl.where(offs_t < valid_blocks, offs_t, -1)
        tl.store(out_ptrs, selected)
        return

    offs_b = tl.arange(0, block_b)
    num_tiles = tl.cdiv(valid_blocks, block_b)
    tile_start = (num_tiles - 1) * block_b
    block_idx = tile_start + offs_b
    valid = block_idx < valid_blocks
    score_row = score_ptr + hk * total_q * max_blocks + q_index * max_blocks
    score = tl.load(score_row + block_idx, mask=valid, other=float("-inf")).to(tl.float32)
    score = tl.where(score == score, score, float("-inf"))
    score_key = _topk_float_to_ordered_key(score.to(tl.uint32, bitcast=True))
    index_key = _topk_index_to_key(block_idx)
    packed = (score_key.to(tl.uint64) << 16) | index_key.to(tl.uint64)
    packed = tl.where(valid, packed, tl.zeros_like(packed))
    selected_keys = tl.topk(packed, topk)

    # Merge one sorted TopK list per score tile.  Packing score in the high
    # bits and the reversed block id in the low bits gives deterministic,
    # stable ties: equal scores prefer the smaller logical block id.
    for _ in tl.range(0, num_tiles - 1):
        selected_keys = tl.bitonic_merge(selected_keys)
        tile_start -= block_b
        block_idx = tile_start + offs_b
        score = tl.load(score_row + block_idx).to(tl.float32)
        score = tl.where(score == score, score, float("-inf"))
        score_key = _topk_float_to_ordered_key(score.to(tl.uint32, bitcast=True))
        index_key = _topk_index_to_key(block_idx)
        packed = (score_key.to(tl.uint64) << 16) | index_key.to(tl.uint64)
        selected_keys = tl.maximum(selected_keys, tl.topk(packed, topk))

    # Rotate the 16-bit index key above the score key and sort once more so
    # Stage2 receives the same ascending block-id order as the baseline.
    selected_keys = (selected_keys << 48) | (selected_keys >> 16)
    selected_keys = tl.sort(selected_keys, descending=True)
    selected = _topk_key_to_index((selected_keys >> 48).to(tl.uint32))
    selected = tl.where(selected < valid_blocks, selected, -1)
    tl.store(out_ptrs, selected)


def select_blocks(
    block_score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    topk: int,
    block_size: int = 64,
    cu_seqlens_k: torch.Tensor | None = None,
    max_q: int | None = None,
) -> torch.Tensor:
    """Exact streaming TopK with stable block-id ties."""
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    _check_device_contiguous(block_score, cu_seqlens_q, cu_seqlens_k)
    hkv, total_q, max_blocks = block_score.shape
    if max_blocks > 4096:
        raise ValueError("TopK currently supports at most 4096 KV blocks")
    if topk <= 0 or topk > 2048 or (topk & (topk - 1)) != 0:
        raise ValueError("TopK must be a power of two no greater than 2048")
    out = torch.empty((hkv, total_q, topk), dtype=torch.int32, device=block_score.device)
    if max_blocks == 0:
        return out.fill_(-1)
    if max_q is None:
        max_q = int(torch.max(cu_seqlens_q[1:] - cu_seqlens_q[:-1]).item())
    grid = (max_q, hkv, cu_seqlens_q.numel() - 1)
    block_b = max(64, topk, triton.next_power_of_2(min(max_blocks, 1024)))
    num_warps = 2 if block_b <= 64 else (4 if block_b <= 128 else 8)
    _select_blocks_streaming_kernel[grid](
        block_score,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        total_q,
        max_blocks,
        block_size=block_size,
        topk=topk,
        block_b=block_b,
        num_warps=num_warps,
        num_stages=1,
    )
    return out


@triton.jit
def _shared_tail_kernel(
    q,
    k,
    v,
    selected,
    partial,
    stats,
    length,
    prefix,
    scale,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    d: tl.constexpr,
    topk: tl.constexpr,
    window: tl.constexpr,
    rows: tl.constexpr,
    tile: tl.constexpr,
):
    # Adjacent suffix queries see the same causal KV block. Their selected
    # indices are sorted and unique. Check both ends before sharing a range.
    first = tl.program_id(0) * rows
    hk = tl.program_id(1)
    last = (prefix + first) // 64
    count = tl.minimum(topk, last + 1)
    take = tl.minimum(count, window)
    qi = first + tl.arange(0, rows)
    ids = selected + (hk * length + qi) * topk
    left = tl.load(ids + count - take)
    right = tl.load(ids + count - 1)
    common = tl.min(((left == last - take + 1) & (right == last)).to(tl.int32), 0)
    m = tl.arange(0, rows * 16)
    tid = first + m // 16
    head = hk * 16 + m % 16
    col = tl.arange(0, d)
    offset = tid * hq + head
    if common == 0:
        tl.store(stats + offset, float("-inf"))
        return
    query = tl.load(q + offset[:, None] * d + col[None, :])
    maxval = tl.full((rows * 16,), float("-inf"), tl.float32)
    denom = tl.zeros((rows * 16,), tl.float32)
    acc = tl.zeros((rows * 16, d), tl.float32)
    for start in tl.range((last + 1 - take) * 64, (last + 1) * 64, tile):
        pos = start + tl.arange(0, tile)
        addr = (pos[:, None] * hkv + hk) * d + col[None, :]
        keys = tl.load(k + addr)
        values = tl.load(v + addr)
        scores = tl.dot(query, tl.trans(keys)) * (scale * 1.4426950408889634)
        scores = tl.where(pos[None, :] <= prefix + tid[:, None], scores, float("-inf"))
        new_max = tl.maximum(maxval, tl.max(scores, axis=1))
        alpha = tl.exp2(maxval - new_max)
        p = tl.exp2(scores - new_max[:, None])
        acc = tl.dot(p.to(values.dtype), values, acc * alpha[:, None])
        denom = denom * alpha + tl.sum(p, axis=1)
        maxval = new_max
    tl.store(partial + offset[:, None] * d + col[None, :], acc / denom[:, None])
    tl.store(stats + offset, maxval + tl.log2(denom))


@triton.jit
def _sparse_attention_gqa_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    selected_ptr,
    out_ptr,
    lse_ptr,
    tail_ptr,
    stats_ptr,
    window: tl.constexpr,
    cu_q_ptr,
    cu_k_ptr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    scale,
    topk: tl.constexpr,
    sparse_block: tl.constexpr,
    causal: tl.constexpr,
    dense: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
    store_lse: tl.constexpr,
    full_tiles: tl.constexpr = False,
    prefill_softmax: tl.constexpr = False,
    splits: tl.constexpr = 1,
):
    """Tensor-Core Stage-2: one query token and one complete GQA group."""
    q_local = tl.program_id(0) // splits
    part = tl.program_id(0) % splits
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local >= q_end:
        return
    k_start = tl.load(cu_k_ptr + batch)
    k_end = tl.load(cu_k_ptr + batch + 1)
    q_len = q_end - q_start
    k_len = k_end - k_start
    q_index = q_start + q_local

    offs_m = tl.arange(0, block_m)
    offs_n = tl.arange(0, block_n)
    offs_d = tl.arange(0, block_d)
    heads = hk * group + offs_m
    m_mask = offs_m < group
    d_mask = offs_d < d
    q_ptrs = q_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :]
    qv = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)

    m_i = tl.full((block_m,), float("-inf"), tl.float32)
    # Accumulate each probability column independently and reduce once.
    l_acc = tl.zeros((block_m, block_n), tl.float32)
    if prefill_softmax:
        scale = scale * 1.4426950408889634  # log2(e)
    acc = tl.zeros((block_m, block_d), tl.float32)
    causal_limit = k_len - q_len + q_local + 1
    rank_count = tl.cdiv(k_len, sparse_block) if dense else topk
    if causal:
        # The selector emits every visible block followed by -1 padding while
        # fewer than TopK blocks exist. Limit sparse and dense traversal to the
        # visible ranks.
        rank_count = tl.minimum(rank_count, tl.cdiv(causal_limit, sparse_block))

    if window > 0:
        row = q_index * hq + heads
        m_i = tl.load(stats_ptr + row)
        valid_tail = tl.load(stats_ptr + q_index * hq + hk * group) != float("-inf")
        rank_count = tl.where(valid_tail, tl.maximum(rank_count - window, 0), rank_count)
        acc = tl.load(tail_ptr + row[:, None] * d + offs_d[None, :], mask=valid_tail, other=0.0)
        l_acc = tl.where((offs_n[None, :] == 0) & valid_tail, 1.0, l_acc)

    tl.static_assert(sparse_block % block_n == 0)
    subtiles: tl.constexpr = sparse_block // block_n
    ranks_per_part = tl.cdiv(rank_count, splits)
    begin = tl.minimum(part * ranks_per_part, rank_count)
    end = tl.minimum(begin + ranks_per_part, rank_count)
    for tile in tl.range(begin * subtiles, end * subtiles):
        rank = tile // subtiles
        suboffset = (tile % subtiles) * block_n
        if dense:
            block = rank
        else:
            block = tl.load(selected_ptr + hk * total_q * topk + q_index * topk + rank)
        safe_block = tl.maximum(block, 0)
        pos = safe_block * sparse_block + suboffset + offs_n
        n_mask = (block >= 0) & (pos < k_len)
        if causal:
            n_mask = n_mask & (pos < causal_limit)

        # Full physical tiles can be fetched unmasked. The causal mask
        # still applies to the probabilities, including the final tile.
        kv_mask = None if full_tiles else n_mask[:, None] & d_mask[None, :]
        k_ptrs = k_ptr + (k_start + pos[:, None]) * hkv * d + hk * d + offs_d[None, :]
        kval = tl.load(k_ptrs) if full_tiles else tl.load(k_ptrs, mask=kv_mask, other=0.0)
        logits = tl.dot(qv, tl.trans(kval), out_dtype=tl.float32) * scale
        logits = tl.where(m_mask[:, None] & n_mask[None, :], logits, float("-inf"))

        tile_m = tl.max(logits, axis=1)
        new_m = tl.maximum(m_i, tile_m)
        if prefill_softmax:
            alpha = tl.where(new_m == float("-inf"), 0.0, tl.exp2(m_i - new_m))
            probs = tl.where(m_mask[:, None] & n_mask[None, :], tl.exp2(logits - new_m[:, None]), 0.0)
        else:
            alpha = tl.where(new_m == float("-inf"), 0.0, tl.exp(m_i - new_m))
            probs = tl.where(m_mask[:, None] & n_mask[None, :], tl.exp(logits - new_m[:, None]), 0.0)
        v_ptrs = v_ptr + (k_start + pos[:, None]) * hkv * d + hk * d + offs_d[None, :]
        vval = tl.load(v_ptrs) if full_tiles else tl.load(v_ptrs, mask=kv_mask, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(probs.to(vval.dtype), vval, out_dtype=tl.float32)
        l_acc = l_acc * alpha[:, None] + probs
        m_i = new_m

    l_i = tl.sum(l_acc, axis=1)
    if prefill_softmax:
        # Backward consumes the same natural-log LSE as the original kernel.
        m_i = m_i * 0.6931471805599453
    out_index = q_index * splits + part
    result = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    tl.store(
        out_ptr + out_index * hq * d + heads[:, None] * d + offs_d[None, :],
        result,
        mask=m_mask[:, None] & d_mask[None, :],
    )
    if store_lse:
        tl.store(lse_ptr + out_index * hq + heads, tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf")), mask=m_mask)


@triton.jit
def _merge_decode_kernel(partial, log_norm, output, heads: tl.constexpr, d: tl.constexpr, splits: tl.constexpr):
    # Merge independently normalized KV partitions using their log normalizers.
    row = tl.program_id(0)
    part = tl.arange(0, splits)
    col = tl.arange(0, d)
    idx = (row // heads * splits + part) * heads + row % heads
    lse = tl.load(log_norm + idx)
    peak = tl.max(lse, 0)
    w = tl.where(peak == float("-inf"), 0.0, tl.exp(lse - peak))
    denom = tl.sum(w, 0)
    values = tl.load(partial + idx[:, None] * d + col[None, :])
    result = tl.sum(w[:, None] * values, 0) / tl.where(denom > 0, denom, 1.0)
    tl.store(output + row * d + col, result)


@triton.jit
def _sparse_attention_gqa_backward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    selected_ptr,
    out_ptr,
    do_ptr,
    lse_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    cu_q_ptr,
    cu_k_ptr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    scale,
    topk: tl.constexpr,
    sparse_block: tl.constexpr,
    causal: tl.constexpr,
    dense: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
):
    """Tensor-Core backward, reducing a full GQA group before dK/dV atomics."""
    q_local = tl.program_id(0)
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local >= q_end:
        return
    k_start = tl.load(cu_k_ptr + batch)
    k_end = tl.load(cu_k_ptr + batch + 1)
    q_len = q_end - q_start
    k_len = k_end - k_start
    q_index = q_start + q_local

    offs_m = tl.arange(0, block_m)
    offs_n = tl.arange(0, block_n)
    offs_d = tl.arange(0, block_d)
    heads = hk * group + offs_m
    m_mask = offs_m < group
    d_mask = offs_d < d
    q_ptrs = q_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :]
    md_mask = m_mask[:, None] & d_mask[None, :]
    qv = tl.load(q_ptrs, mask=md_mask, other=0.0)
    outv = tl.load(out_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :], mask=md_mask, other=0.0)
    dov = tl.load(do_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :], mask=md_mask, other=0.0)
    lse = tl.load(lse_ptr + q_index * hq + heads, mask=m_mask, other=float("-inf"))
    delta = tl.sum(outv.to(tl.float32) * dov.to(tl.float32), axis=1)
    dq = tl.zeros((block_m, block_d), tl.float32)
    causal_limit = k_len - q_len + q_local + 1

    rank_count = tl.cdiv(k_len, sparse_block) if dense else topk
    if causal and dense:
        rank_count = tl.cdiv(causal_limit, sparse_block)
    for rank in tl.range(0, rank_count):
        if dense:
            block = rank
        else:
            block = tl.load(selected_ptr + hk * total_q * topk + q_index * topk + rank)
        safe_block = tl.maximum(block, 0)
        pos = safe_block * sparse_block + offs_n
        n_mask = (block >= 0) & (pos < k_len)
        if causal:
            n_mask = n_mask & (pos < causal_limit)
        nd_mask = n_mask[:, None] & d_mask[None, :]

        k_ptrs = k_ptr + (k_start + pos[:, None]) * hkv * d + hk * d + offs_d[None, :]
        v_ptrs = v_ptr + (k_start + pos[:, None]) * hkv * d + hk * d + offs_d[None, :]
        kval = tl.load(k_ptrs, mask=nd_mask, other=0.0)
        vval = tl.load(v_ptrs, mask=nd_mask, other=0.0)
        logits = tl.dot(qv, tl.trans(kval), out_dtype=tl.float32) * scale
        valid = m_mask[:, None] & n_mask[None, :] & (lse[:, None] != float("-inf"))
        probs = tl.where(valid, tl.exp(logits - lse[:, None]), 0.0)
        dp = tl.dot(dov, tl.trans(vval), out_dtype=tl.float32)
        ds = probs * (dp - delta[:, None]) * scale

        dq += tl.dot(ds.to(kval.dtype), kval, out_dtype=tl.float32)
        dk_tile = tl.dot(tl.trans(ds.to(qv.dtype)), qv, out_dtype=tl.float32)
        dv_tile = tl.dot(tl.trans(probs.to(dov.dtype)), dov, out_dtype=tl.float32)
        grad_ptrs = (k_start + pos[:, None]) * hkv * d + hk * d + offs_d[None, :]
        tl.atomic_add(dk_ptr + grad_ptrs, dk_tile, mask=nd_mask)
        tl.atomic_add(dv_ptr + grad_ptrs, dv_tile, mask=nd_mask)

    tl.store(dq_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :], dq, mask=md_mask)


@triton.jit
def _cast_fp32_kernel(src_ptr, dst_ptr, n_elements, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    values = tl.load(src_ptr + offsets, mask=offsets < n_elements, other=0.0)
    tl.store(dst_ptr + offsets, values, mask=offsets < n_elements)


def _sparse_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_blocks: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_size: int = 64,
    softmax_scale: float | None = None,
    causal: bool = True,
    store_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_device_contiguous(q, k, v, cu_seqlens_q, cu_seqlens_k)
    if selected_blocks is not None:
        _check_device_contiguous(selected_blocks)
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    if hq % hkv:
        raise ValueError("number of query heads must be divisible by KV heads")
    if selected_blocks is not None and (selected_blocks.ndim != 3 or selected_blocks.shape[:2] != (hkv, total_q)):
        raise ValueError(
            "selected_blocks must have [Hkv, total_q_tokens, topk] layout; "
            "all query heads in one GQA group share the per-token Hkv selection"
        )
    topk = 0 if selected_blocks is None else selected_blocks.shape[-1]
    out = torch.empty_like(q)
    # Inference does not consume LSE. Reuse the already allocated output as an
    # inert pointer for that constexpr-disabled store instead of allocating a
    # separate zero-sized device tensor.
    lse = torch.empty((total_q, hq), dtype=torch.float32, device=q.device) if store_lse else out
    scale = softmax_scale if softmax_scale is not None else d**-0.5
    block_m = max(16, triton.next_power_of_2(hq // hkv))
    # Wider transfers amortize the loop overhead for smaller head dimensions.
    num_warps, num_stages, block_n = 4, 1, block_size
    prefill_softmax = False
    if max_seqlen_q > 1 and q.dtype == torch.bfloat16 and d in (64, 128) and hq // hkv == 16 and block_size == 64:
        num_warps, num_stages, block_n = 1, 3, 32 if d == 64 and not store_lse else 16
        prefill_softmax = True
    # Decode has only one query per sequence. Parallelize over selected blocks
    # below 64 batch/head groups, targeting 128 partitions with at most 32 per group.
    splits = 1
    if max_seqlen_q == 1 and not store_lse and topk >= 16 and d in (64, 128):
        groups = (cu_seqlens_q.numel() - 1) * hkv
        if 0 < groups < 64:
            splits = min(topk, 32, triton.next_power_of_2(triton.cdiv(128, groups)))
    partial, log_norm = out, lse
    if splits > 1:
        partial = torch.empty((total_q, splits, hq, d), device=q.device, dtype=torch.float32)
        log_norm = torch.empty((total_q, splits, hq), device=q.device, dtype=torch.float32)
    # Only full, aligned GQA tiles can share a contiguous suffix. The selector
    # still determines the exact block list for every query.
    full_tiles = prefill_softmax and not store_lse and cu_seqlens_k.numel() == 2 and k.shape[0] % block_size == 0
    window = 0
    tail = stats = out
    if full_tiles and causal and topk >= 32 and total_q % block_size == 0 and 0 < total_q <= k.shape[0]:
        window = min(32, topk // 2)
        tile = 64 if d == 64 else 32
        tail = torch.empty_like(q, dtype=torch.float32)
        stats = torch.empty((total_q, hq), device=q.device, dtype=torch.float32)
        _shared_tail_kernel[(total_q // 4, hkv)](
            q,
            k,
            v,
            selected_blocks,
            tail,
            stats,
            total_q,
            k.shape[0] - total_q,
            scale,
            hq,
            hkv,
            d,
            topk,
            window,
            4,
            tile,
            num_warps=4,
            num_stages=2,
        )
    _sparse_attention_gqa_kernel[(max_seqlen_q * splits, hkv, cu_seqlens_q.numel() - 1)](
        q,
        k,
        v,
        selected_blocks,
        partial,
        log_norm,
        tail,
        stats,
        window,
        cu_seqlens_q,
        cu_seqlens_k,
        hq=hq,
        hkv=hkv,
        group=hq // hkv,
        d=d,
        total_q=total_q,
        scale=scale,
        topk=topk,
        sparse_block=block_size,
        causal=causal,
        dense=selected_blocks is None,
        block_m=block_m,
        block_n=block_n,
        block_d=triton.next_power_of_2(d),
        store_lse=store_lse or splits > 1,
        splits=splits,
        prefill_softmax=prefill_softmax,
        full_tiles=full_tiles,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if splits > 1:
        _merge_decode_kernel[(total_q * hq,)](partial, log_norm, out, hq, d, splits, num_warps=1)
    return out, lse


class _SparseAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        selected_blocks: torch.Tensor | None,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        block_size: int,
        softmax_scale: float | None,
        causal: bool,
    ) -> torch.Tensor:
        out, lse = _sparse_attention_forward(
            q,
            k,
            v,
            selected_blocks,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            block_size,
            softmax_scale,
            causal,
        )
        ctx.save_for_backward(q, k, v, selected_blocks, out, lse, cu_seqlens_q, cu_seqlens_k)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.block_size = block_size
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, selected, out, lse, cu_q, cu_k = ctx.saved_tensors
        dout = dout.contiguous()
        if selected is not None and ctx.max_seqlen_q >= 64:
            # Keep short decode/chunks on the lower-overhead fused path below.
            # Long queries amortize reverse-index construction and benefit from
            # grouping dK/dV contributions before updating shared KV gradients.
            dq, dk, dv = sparse_backward(
                q,
                k,
                v,
                out,
                dout,
                lse,
                selected,
                cu_q,
                cu_k,
                ctx.max_seqlen_q,
                ctx.block_size,
                ctx.softmax_scale,
                ctx.causal,
            )
            return dq, dk, dv, None, None, None, None, None, None, None
        total_q, hq, d = q.shape
        hkv = k.shape[1]
        scale = ctx.softmax_scale if ctx.softmax_scale is not None else d**-0.5
        dq = torch.empty_like(q)
        dk_acc = torch.zeros_like(k, dtype=torch.float32)
        dv_acc = torch.zeros_like(v, dtype=torch.float32)
        topk = 0 if selected is None else selected.shape[-1]
        block_m = max(16, triton.next_power_of_2(hq // hkv))
        _sparse_attention_gqa_backward_kernel[(ctx.max_seqlen_q, hkv, cu_q.numel() - 1)](
            q,
            k,
            v,
            selected,
            out,
            dout,
            lse,
            dq,
            dk_acc,
            dv_acc,
            cu_q,
            cu_k,
            hq=hq,
            hkv=hkv,
            group=hq // hkv,
            d=d,
            total_q=total_q,
            scale=scale,
            topk=topk,
            sparse_block=ctx.block_size,
            causal=ctx.causal,
            dense=selected is None,
            block_m=block_m,
            block_n=ctx.block_size,
            block_d=triton.next_power_of_2(d),
            num_warps=4,
            num_stages=1,
        )
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        for source, target in ((dk_acc, dk), (dv_acc, dv)):
            n_elements = source.numel()
            _cast_fp32_kernel[(triton.cdiv(n_elements, 256),)](
                source, target, n_elements, block=256, num_warps=4, num_stages=1
            )
        return dq, dk, dv, None, None, None, None, None, None, None


def sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_blocks: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_size: int = 64,
    softmax_scale: float | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """Differentiable sparse attention over selected blocks of continuous packed K/V.

    ``selected_blocks=None`` selects every KV block for dense attention.
    """
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in (q, k, v)):
        return _sparse_attention_forward(
            q,
            k,
            v,
            selected_blocks,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            block_size,
            softmax_scale,
            causal,
            store_lse=False,
        )[0]
    return _SparseAttentionFunction.apply(
        q,
        k,
        v,
        selected_blocks,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        block_size,
        softmax_scale,
        causal,
    )
