# Copyright 2026 FlagOS Contributors
# Copyright 2024 SageAttention Team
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

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_block(x):
    scale = tl.max(tl.abs(x)) / 127.0
    x_int8 = x / scale
    x_int8 += 0.5 * tl.where(x_int8 >= 0, 1, -1)
    x_int8 = x_int8.to(tl.int8)
    return x_int8, scale


@triton.jit
def _quant_full(Input, Output, Scale, block, sm_scale, SIZE: tl.constexpr):
    offs = block.to(tl.int64) * SIZE + tl.arange(0, SIZE)
    x = tl.load(Input + offs).to(tl.float32)
    x *= sm_scale
    x_int8, scale = _quantize_block(x)
    tl.store(Output + offs, x_int8)
    tl.store(Scale + block, scale)


@triton.jit
def _quant_pair(
    Q, K, QOut, KOut, QS, KS,
    sm_scale, total_q_blocks,
    Q_SIZE: tl.constexpr, K_SIZE: tl.constexpr,
):
    # Q and K use disjoint program ranges so each scale has a single writer.
    block = tl.program_id(0)
    if block < total_q_blocks:
        _quant_full(Q, QOut, QS, block, sm_scale, Q_SIZE)
    else:
        _quant_full(K, KOut, KS, block - total_q_blocks, 1.0, K_SIZE)


@triton.jit
def quant_per_block_int8_kernel(
    Input, Output, Scale, L,
    stride_iz, stride_ih, stride_in, stride_id,
    stride_oz, stride_oh, stride_on,
    stride_sz, stride_sh,
    sm_scale, C: tl.constexpr, BLK: tl.constexpr,
):
    off_blk = tl.program_id(0)
    off_h = tl.program_id(1)
    off_b = tl.program_id(2).to(tl.int64)

    offs_n = off_blk * BLK + tl.arange(0, BLK)
    offs_k = tl.arange(0, C)

    src = Input + off_b * stride_iz + off_h * stride_ih
    dst = Output + off_b * stride_oz + off_h * stride_oh
    input_ptrs = src + offs_n[:, None] * stride_in + offs_k[None, :] * stride_id
    output_ptrs = dst + offs_n[:, None] * stride_on + offs_k[None, :]
    scale_ptrs = Scale + off_b * stride_sz + off_h * stride_sh + off_blk

    x = tl.load(input_ptrs, mask=offs_n[:, None] < L, other=0.0)
    x = x.to(tl.float32)
    x *= sm_scale
    x_int8, scale = _quantize_block(x)
    tl.store(output_ptrs, x_int8, mask=offs_n[:, None] < L)
    tl.store(scale_ptrs, scale)


def per_block_int8(q, k, km=None, BLKQ=128, BLKK=64, sm_scale=None, tensor_layout="HND"):
    if tensor_layout not in ("HND", "NHD"):
        raise ValueError(f"Unknown tensor layout: {tensor_layout}")
    if km is not None:
        k = k - km

    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)
    if tensor_layout == "NHD":
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        q_out, k_out = q_int8.transpose(1, 2), k_int8.transpose(1, 2)
    else:
        q_out, k_out = q_int8, k_int8

    b, h_qo, qo_len, head_dim = q.shape
    kb, h_kv, kv_len, kv_dim = k.shape
    if b != kb or head_dim != kv_dim or q.device != k.device:
        raise ValueError("Q and K must agree on batch, head dimension and device")

    q_blocks = (qo_len + BLKQ - 1) // BLKQ
    k_blocks = (kv_len + BLKK - 1) // BLKK
    q_scale = torch.empty((b, h_qo, q_blocks), device=q.device, dtype=torch.float32)
    k_scale = torch.empty((b, h_kv, k_blocks), device=k.device, dtype=torch.float32)

    if sm_scale is None:
        sm_scale = head_dim**-0.5

    # Fold log2(e) into the query scale for the base-2 softmax.
    q_multiplier = sm_scale * 1.44269504

    if (
        tensor_layout == "HND"
        and km is None
        and head_dim == 128
        and BLKQ == 128
        and BLKK == 64
        and qo_len > 0
        and kv_len > 0
        and qo_len % BLKQ == 0
        and kv_len % BLKK == 0
        and q.dtype == k.dtype == torch.float16
        and q.is_contiguous()
        and k.is_contiguous()
    ):
        _quant_pair[(q_scale.numel() + k_scale.numel(),)](
            q, k, q_out, k_out, q_scale, k_scale,
            q_multiplier, q_scale.numel(),
            BLKQ * head_dim, BLKK * head_dim,
            num_warps=4,
        )
    else:
        quant_per_block_int8_kernel[(q_blocks, h_qo, b)](
            q, q_out, q_scale, qo_len,
            *q.stride(), *q_out.stride()[:3], *q_scale.stride()[:2],
            sm_scale=q_multiplier, C=head_dim, BLK=BLKQ,
        )
        quant_per_block_int8_kernel[(k_blocks, h_kv, b)](
            k, k_out, k_scale, kv_len,
            *k.stride(), *k_out.stride()[:3], *k_scale.stride()[:2],
            sm_scale=1.0, C=head_dim, BLK=BLKK,
        )

    return q_int8, q_scale, k_int8, k_scale
