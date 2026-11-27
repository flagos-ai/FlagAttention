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

"""Per-token int8 quantisation and dequantisation for sage attention.

Q and K are stored as int8 with one fp32 scale per (batch, head, token). The
dequantisation pass is memory bound and is fused into the attention entry point,
so the quantised tensors never need an fp16 copy in device memory.
"""

import torch
import triton
import triton.language as tl

_MAX_PROGS = 32768


@triton.jit
def _quant_rows_kernel(x_ptr, q_ptr, s_ptr, num_blocks,
                       num_row_blocks: tl.constexpr, rows: tl.constexpr,
                       dim: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_r = tl.arange(0, rows)
    offs_c = tl.arange(0, dim)
    for blk in range(pid, num_blocks, num_progs):
        base = blk * (rows * dim)
        x = tl.load(x_ptr + base + offs_r[:, None] * dim + offs_c[None, :]).to(tl.float32)
        amax = tl.maximum(tl.max(x, 1), -tl.min(x, 1))
        scale = tl.maximum(amax / 127.0, 1e-8)
        scaled = x / scale[:, None]
        rounded = tl.where(scaled >= 0, scaled + 0.5, scaled - 0.5)
        q = tl.maximum(tl.minimum(rounded, 127.0), -127.0).to(tl.int8)
        head = blk // num_row_blocks
        tl.store(s_ptr + head * (num_row_blocks * rows) + (blk % num_row_blocks) * rows + offs_r, scale)
        tl.store(q_ptr + base + offs_r[:, None] * dim + offs_c[None, :], q)


@triton.jit
def _dequant_rows_kernel(x_ptr, s_ptr, o_ptr, num_blocks,
                         num_row_blocks: tl.constexpr, rows: tl.constexpr,
                         dim: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_r = tl.arange(0, rows)
    offs_c = tl.arange(0, dim)
    for blk in range(pid, num_blocks, num_progs):
        base = blk * (rows * dim)
        head = blk // num_row_blocks
        scale = tl.load(s_ptr + head * (num_row_blocks * rows) + (blk % num_row_blocks) * rows + offs_r)
        x = tl.load(x_ptr + base + offs_r[:, None] * dim + offs_c[None, :]).to(tl.float32)
        tl.store(o_ptr + base + offs_r[:, None] * dim + offs_c[None, :], (x * scale[:, None]).to(tl.float16))


def _row_block(dim, budget=4096):
    """Pick a tile height so that one tile stays within the unified buffer budget."""
    return max(8, budget // dim)


def _check(x, rows, dim):
    assert x.dim() == 4, "expected a 4D (batch, head, seq, dim) tensor"
    assert x.shape[-1] == dim, f"the last dimension must be {dim}"
    assert x.shape[2] % rows == 0, f"the sequence length must be a multiple of {rows}"


def quant_per_token(x, dim=None, rows=None):
    """Quantise x to int8 with one scale per token. Returns (int8 tensor, fp32 scales)."""
    batch, head, seq, width = x.shape
    dim = width if dim is None else dim
    rows = _row_block(dim) if rows is None else rows
    _check(x, rows, dim)
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty((batch, head, seq), dtype=torch.float32, device=x.device)
    num_blocks = batch * head * (seq // rows)
    grid = (min(num_blocks, _MAX_PROGS),)
    _quant_rows_kernel[grid](x, q, s, num_blocks, seq // rows, rows, dim)
    return q, s


def dequant_per_token_i8(x, scale, dim=None, rows=None):
    """Dequantise an int8 tensor with per-token scales back to fp16."""
    batch, head, seq, width = x.shape
    dim = width if dim is None else dim
    rows = _row_block(dim) if rows is None else rows
    _check(x, rows, dim)
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    num_blocks = batch * head * (seq // rows)
    grid = (min(num_blocks, _MAX_PROGS),)
    _dequant_rows_kernel[grid](x, scale, out, num_blocks, seq // rows, rows, dim)
    return out
