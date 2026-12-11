# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Triton layout normalization for MetaX gated delta rule."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(x, y, N: tl.constexpr, SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    remaining = index
    source = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        source += (remaining % SHAPE[axis]) * STRIDES[axis]
        remaining //= SHAPE[axis]
    value = tl.load(x + source, index < N, other=0)
    tl.store(y + index, value, index < N)


def contiguous(x):
    if x.is_contiguous():
        return x
    result = torch.empty(tuple(x.shape), device=x.device, dtype=x.dtype)
    if x.numel():
        _copy_kernel[(triton.cdiv(x.numel(), 256),)](
            x, result, x.numel(), tuple(x.shape), tuple(x.stride()), 256
        )
    return result
