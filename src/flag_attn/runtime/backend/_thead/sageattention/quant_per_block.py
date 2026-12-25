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

# Copyright (c) 2024 by SageAttention team.
# Modified by FlagOS Contributors for the T-Head PPU backend.

import torch
import triton
import triton.language as tl


@triton.jit
def _round_int8(x, step):
    z = x / step
    return (z + tl.where(z >= 0.0, 0.5, -0.5)).to(tl.int8)


@triton.jit
def _quantize_contiguous_block(X, Y, S, block, factor, SIZE: tl.constexpr):
    idx = block * SIZE + tl.arange(0, SIZE)
    x = tl.load(X + idx).to(tl.float32) * factor
    amax = tl.max(tl.abs(x), 0)
    step = tl.where(amax > 0.0, amax / 127.0, 1.0)
    tl.store(Y + idx, _round_int8(x, step))
    tl.store(S + block, step)


@triton.jit
def _quantize_qk_kernel(Q, K, QI, KI, QS, KS, nq, scale, D: tl.constexpr):
    # Contiguous full blocks can share a launch without sharing their scales.
    block = tl.program_id(0).to(tl.int64)
    if block < nq:
        _quantize_contiguous_block(Q, QI, QS, block, scale, 128 * D)
    else:
        _quantize_contiguous_block(K, KI, KS, block - nq, 1.0, 64 * D)


@triton.jit
def _quantize_block_kernel(
    X,
    Y,
    S,
    Mean,
    n,
    sx_b,
    sx_h,
    sx_n,
    sx_d,
    sy_b,
    sy_h,
    sy_n,
    sm_b,
    sm_h,
    sm_n,
    sm_d,
    scale,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    rows = block * BLOCK + tl.arange(0, BLOCK)
    cols = tl.arange(0, D)
    valid = rows[:, None] < n
    x = tl.load(X + b * sx_b + h * sx_h + rows[:, None] * sx_n + cols[None, :] * sx_d, valid, 0.0).to(tl.float32)
    if Mean is not None:
        x -= tl.load(Mean + b * sm_b + h * sm_h + rows[:, None] * sm_n + cols[None, :] * sm_d, valid, 0.0).to(
            tl.float32
        )
    x *= scale
    amax = tl.max(tl.abs(x))
    step = tl.where(amax > 0.0, amax / 127.0, 1.0)
    z = _round_int8(x, step)
    tl.store(Y + b * sy_b + h * sy_h + rows[:, None] * sy_n + cols[None, :], z, valid)
    tl.store(S + (b * tl.num_programs(1) + h) * tl.cdiv(n, BLOCK) + block, step)


def _to_hnd(x, layout):
    if layout == "NHD":
        return x.transpose(1, 2)
    if layout != "HND":
        raise ValueError("Expected HND or NHD")
    return x


def _quantize_per_block(x, mean, block, scale, layout):
    out = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    src = _to_hnd(x, layout)
    dst = _to_hnd(out, layout)
    b, h, n, d = src.shape
    count = triton.cdiv(n, block)
    steps = torch.empty((b, h, count), device=x.device, dtype=torch.float32)
    strides = (0, 0, 0, 0) if mean is None else _to_hnd(mean.expand_as(x), layout).stride()
    with torch.cuda.device(x.device):
        _quantize_block_kernel[(count, h, b)](
            src, dst, steps, mean, n, *src.stride(), *dst.stride()[:3], *strides, scale, d, block
        )
    return out, steps


def per_block_int8(q, k, km=None, BLKQ=128, BLKK=64, sm_scale=None, tensor_layout="HND"):
    """Quantize Q and K for the fixed scale layout consumed by forward."""
    if (BLKQ, BLKK) != (128, 64):
        raise ValueError("Expected BLKQ=128 and BLKK=64 for attention")
    if (
        q.ndim != 4
        or k.ndim != 4
        or q.shape[-1] != k.shape[-1]
        or q.shape[-1] not in (64, 128)
        or min(*q.shape, *k.shape) < 1
    ):
        raise ValueError("Expected nonempty 4D Q/K with equal head dimension 64 or 128")
    if q.device.type != "cuda" or q.device != k.device or (km is not None and km.device != k.device):
        raise ValueError("Q, K and km must be on one device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or k.dtype != q.dtype:
        raise ValueError("Expected matching floating-point Q and K")
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    if (
        tensor_layout == "HND"
        and km is None
        and q.is_contiguous()
        and k.is_contiguous()
        and q.size(2) % 128 == 0
        and k.size(2) % 64 == 0
    ):
        qi = torch.empty_like(q, dtype=torch.int8)
        ki = torch.empty_like(k, dtype=torch.int8)
        qs = torch.empty((*q.shape[:2], q.size(2) // 128), device=q.device, dtype=torch.float32)
        ks = torch.empty((*k.shape[:2], k.size(2) // 64), device=k.device, dtype=torch.float32)
        with torch.cuda.device(q.device):
            _quantize_qk_kernel[(qs.numel() + ks.numel(),)](
                q, k, qi, ki, qs, ks, qs.numel(), sm_scale * 1.44269504, q.shape[-1], num_warps=8
            )
        return qi, qs, ki, ks
    qi, qs = _quantize_per_block(q, None, BLKQ, sm_scale * 1.44269504, tensor_layout)
    ki, ks = _quantize_per_block(k, km, BLKK, 1.0, tensor_layout)
    return qi, qs, ki, ks
