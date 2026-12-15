# Copyright 2023 BAAI
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None

from flag_attn.forgetting.launch import record_launch
from flag_attn.forgetting.naive import get_fwd_config
from flag_attn.forgetting.parallel import _generic_parallel_forgetting_attn, _validate
from flag_attn.runtime import torch_device_fn


@lru_cache(maxsize=16)
def _supports_tme(device: torch.device) -> bool:
    props = torch.musa.get_device_properties(device)
    return (props.major, props.minor) == (3, 1)


def _make_tme_descriptors(
    k: torch.Tensor,
    v: torch.Tensor,
    query_length: int,
    block_n: int,
    block_d: int,
):
    batch_size, kv_heads, kv_length, head_dim = k.shape
    if query_length == 1 or head_dim < 32:
        return None
    if head_dim != block_d or kv_length % block_n:
        return None

    rows = batch_size * kv_length
    cols = kv_heads * head_dim
    if max(rows, cols) >= 2**31:
        return None
    if TensorDescriptor is None or not _supports_tme(k.device):
        return None

    packed_k = k.transpose(1, 2)
    packed_v = v.transpose(1, 2)
    if not (packed_k.is_contiguous() and packed_v.is_contiguous()):
        return None
    if k.data_ptr() % 16 or v.data_ptr() % 16:
        return None

    # In packed BTHD storage each KV head occupies contiguous columns of the 2D tile.
    tile_shape = [block_n, block_d]
    return (
        TensorDescriptor.from_tensor(packed_k.view(rows, cols), tile_shape),
        TensorDescriptor.from_tensor(packed_v.view(rows, cols), tile_shape),
    )


@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    PREFIX,
    OUT,
    scale,
    threshold,
    stride_q_b,
    stride_q_h,
    stride_q_m,
    stride_q_d,
    stride_k_b,
    stride_k_h,
    stride_k_n,
    stride_k_d,
    stride_v_b,
    stride_v_h,
    stride_v_n,
    stride_v_d,
    stride_prefix_b,
    stride_prefix_h,
    stride_prefix_n,
    stride_o_b,
    stride_o_h,
    stride_o_m,
    stride_o_d,
    QUERY_LEN: tl.constexpr,
    KV_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS_PER_KV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    USE_TME: tl.constexpr,
):
    tile = tl.program_id(0)
    head_id = tl.program_id(1).to(tl.int64)
    batch_id = tl.program_id(2).to(tl.int64)
    rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    prefix = PREFIX + batch_id * stride_prefix_b + head_id * stride_prefix_h
    q_base = Q + batch_id * stride_q_b + head_id * stride_q_h
    q = tl.load(
        q_base + rows[:, None] * stride_q_m + dims[None, :] * stride_q_d,
        (rows[:, None] < QUERY_LEN) & (dims[None, :] < HEAD_DIM),
        other=0,
    )
    gate = tl.load(prefix + (KV_LEN - QUERY_LEN + rows) * stride_prefix_n, rows < QUERY_LEN, 0)
    anchor = KV_LEN - QUERY_LEN + tile * BLOCK_M
    first_block = 0
    if SEARCH_STEPS > 0:
        # Nonpositive log forget gates make the discarded key blocks a prefix.
        anchor_gate = tl.load(prefix + anchor * stride_prefix_n)
        last_block = anchor // BLOCK_N
        for _ in tl.static_range(SEARCH_STEPS):
            mid_block = (first_block + last_block) // 2
            block_end = tl.minimum((mid_block + 1) * BLOCK_N, KV_LEN) - 1
            discard = anchor_gate - tl.load(prefix + block_end * stride_prefix_n) < threshold
            first_block = tl.where((first_block < last_block) & discard, mid_block + 1, first_block)
            last_block = tl.where(discard, last_block, mid_block)
    if not USE_TME:
        k = K + batch_id * stride_k_b + (head_id // HEADS_PER_KV) * stride_k_h
        v = V + batch_id * stride_v_b + (head_id // HEADS_PER_KV) * stride_v_h
    log2e: tl.constexpr = 1.4426950408889634
    row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    row_sum = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    for start in range(first_block * BLOCK_N, tl.minimum(KV_LEN, anchor + BLOCK_M), BLOCK_N):
        keys = start + cols
        if USE_TME:
            offsets = [(batch_id * KV_LEN + start).to(tl.int32), ((head_id // HEADS_PER_KV) * HEAD_DIM).to(tl.int32)]
            key = tl.trans(K.load(offsets))
            value = V.load(offsets)
        else:
            key = tl.load(k + dims[:, None] * stride_k_d + keys[None, :] * stride_k_n,
                          (dims[:, None] < HEAD_DIM) & (keys[None, :] < KV_LEN), 0)
            value = tl.load(v + keys[:, None] * stride_v_n + dims[None, :] * stride_v_d,
                            (keys[:, None] < KV_LEN) & (dims[None, :] < HEAD_DIM), 0)
        key_gate = tl.load(prefix + keys * stride_prefix_n, keys < KV_LEN, 0)
        if BLOCK_M == 1:
            scores = tl.sum((q.T * key).to(tl.float32), 0, keep_dims=True)
        else:
            scores = tl.dot(q, key, input_precision="ieee")
        scores = scores * (scale * log2e) + (gate[:, None] - key_gate[None, :]) * log2e
        scores = tl.where((keys[None, :] < KV_LEN) & (KV_LEN - QUERY_LEN + rows[:, None] >= keys[None, :]),
                          scores, -float("inf"))
        new_max = tl.maximum(row_max, tl.max(scores, 1))
        alpha = tl.math.exp2(row_max - new_max)
        prob = tl.math.exp2(scores - new_max[:, None])
        acc *= alpha[:, None]
        if BLOCK_M == 1:
            acc += tl.sum(prob.T * value, 0, keep_dims=True)
        else:
            acc += tl.dot(prob.to(q.dtype), value, input_precision="ieee")
        row_sum = row_sum * alpha + tl.sum(prob, 1)
        row_max = new_max
    out = OUT + batch_id * stride_o_b + head_id * stride_o_h + rows[:, None] * stride_o_m + dims[None, :] * stride_o_d
    tl.store(out, acc * (1.0 / row_sum[:, None]), (rows[:, None] < QUERY_LEN) & (dims[None, :] < HEAD_DIM))


def parallel_forgetting_attn(
    q,
    k,
    v,
    log_fgate,
    *,
    head_first=False,
    seq_start=None,
    sm_scale=None,
    adaptive_threshold=None,
):
    if seq_start is not None or not isinstance(adaptive_threshold, (int, float)) or (
        torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, log_fgate))
    ):
        return _generic_parallel_forgetting_attn(
            q,
            k,
            v,
            log_fgate,
            head_first=head_first,
            seq_start=seq_start,
            sm_scale=sm_scale,
            adaptive_threshold=adaptive_threshold,
        )
    _validate(q, k, v, log_fgate, head_first, sm_scale, adaptive_threshold)
    if not head_first:
        q, k, v, log_fgate = (t.transpose(1, 2) for t in (q, k, v, log_fgate))
    batch_size, query_heads, query_length, head_dim = q.shape
    kv_length = k.shape[2]
    block_d = triton.next_power_of_2(head_dim)
    if query_length == 1:
        block_m = 1
        block_n = min(128, max(16, triton.next_power_of_2(kv_length)))
        num_stages, num_warps = 1, 4
    else:
        block_m, block_n, num_stages, num_warps = get_fwd_config(
            batch_size, query_heads, query_length, kv_length, block_d, True
        )
    grid = (triton.cdiv(query_length, block_m), query_heads, batch_size)
    with torch_device_fn.device(q.device):
        prefix = log_fgate if kv_length == 1 else torch.cumsum(log_fgate, -1, dtype=torch.float32)
        out = torch.empty_like(q)
        descriptors = _make_tme_descriptors(k, v, query_length, block_n, block_d)
        use_tme = descriptors is not None
        key, value = descriptors if use_tme else (k, v)
        launch_options = dict(
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            SEARCH_STEPS=(triton.cdiv(kv_length, block_n) - 1).bit_length(),
            USE_TME=use_tme,
            num_warps=num_warps,
            num_stages=1 if use_tme else num_stages,
        )
        compiled = _fwd_kernel[grid](
            q,
            key,
            value,
            prefix,
            out,
            1 / math.sqrt(head_dim) if sm_scale is None else sm_scale,
            float(adaptive_threshold),
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *prefix.stride(),
            *out.stride(),
            query_length,
            kv_length,
            head_dim,
            query_heads // k.shape[1],
            **launch_options,
        )
        record_launch(_fwd_kernel, compiled, grid, launch_options)
    return out if head_first else out.transpose(1, 2)
