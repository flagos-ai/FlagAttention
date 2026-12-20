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

"""Dense, forward-only Log-Linear Attention on the T-Head PPU."""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=None)
def _level_lut(device, chunk_size):
    # bit_length(i ^ j) selects the dyadic level, including zero on the diagonal.
    indices = torch.arange(chunk_size, dtype=torch.int32, device="cpu")
    xor = indices[:, None] ^ indices[None, :]
    levels = torch.zeros_like(xor)
    for bit in range(chunk_size.bit_length() - 1):
        levels += xor >= (1 << bit)
    return levels.to(device)


@triton.jit
def _qk_kernel(q, k, scores, K: tl.constexpr, C: tl.constexpr):
    tile = tl.program_id(0)
    chunk = tl.program_id(1).to(tl.int64)
    row_tile = tile // (C // 64)
    col_tile = tile % (C // 64)
    if col_tile <= row_tile // 2:
        rows = row_tile * 32 + tl.arange(0, 32)
        cols = col_tile * 64 + tl.arange(0, 64)
        keys = tl.arange(0, K)
        t = chunk * C
        q_tile = tl.load(q + (t + rows[:, None]) * K + keys[None, :])
        k_tile = tl.load(k + (t + cols[:, None]) * K + keys[None, :])
        tl.store(scores + (t + rows[:, None]) * C + cols[None, :],
                 tl.dot(q_tile, tl.trans(k_tile)))


@triton.jit
def _gate_values_kernel(v, g, scaled_v, local_g, H: tl.constexpr, V: tl.constexpr,
                        C: tl.constexpr, BV: tl.constexpr):
    chunk = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    tile = tl.program_id(2)
    rows = chunk * C + tl.arange(0, C)
    cols = tile * BV + tl.arange(0, BV)
    gates = tl.load(g + rows * H + head)
    scan = tl.cumsum(gates, 0)
    if tile == 0:
        tl.store(local_g + rows * H + head, scan)
    address = (rows[:, None] * H + head) * V + cols[None, :]
    values = tl.load(v + address)
    tl.store(scaled_v + address, values * tl.exp(tl.sum(gates, 0) - scan)[:, None])


@triton.jit
def _chunk_prefix_kernel(local_g, prefix, N: tl.constexpr, H: tl.constexpr, C: tl.constexpr):
    bh = tl.program_id(0)
    chunks = tl.arange(0, N)
    t = ((bh // H).to(tl.int64) * N + chunks + 1) * C - 1
    tail = tl.load(local_g + t * H + bh % H)
    # Global prefixes are subtracted only after accumulation in FP64.
    out = prefix + bh.to(tl.int64) * (N + 1)
    tl.store(out + chunks + 1, tl.cumsum(tail.to(tl.float64), 0))
    tl.store(out, 0.)


@triton.jit
def _fold_four_kernel(raw, history, prefix, roots,
                      N: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
                      V: tl.constexpr, GROUPS: tl.constexpr, STEP: tl.constexpr,
                      X: tl.constexpr):
    group = tl.program_id(1).to(tl.int64)
    batch = group // GROUPS
    node = group % GROUPS
    x = tl.program_id(0) * X + tl.arange(0, X)
    size: tl.constexpr = K * H * V
    valid = x < size
    head = x % (H * V) // V
    src = raw + group * 4 * size + x
    start = node * 4 * STEP
    pref = prefix + (batch * H + head) * (N + 1) + start
    # GEMM writes [K,H,V]. History is consumed one [K,V] matrix per head.
    off = (head * K + x // (H * V)) * V + x % V
    dst = history + (batch * N + start) * size + off
    a = tl.load(src, valid, 0.).to(tl.float32)
    b = tl.load(src + size, valid, 0.).to(tl.float32)
    c = tl.load(src + 2 * size, valid, 0.).to(tl.float32)
    p2 = tl.load(pref + 2 * STEP, valid, 0.)
    decay_b = (p2 - tl.load(pref + STEP, valid, 0.)).to(tl.float32)
    ab = a * tl.exp(decay_b) + b
    tl.store(dst + (STEP - 1) * size, a, valid)
    tl.store(dst + (2 * STEP - 1) * size, ab, valid)
    tl.store(dst + (3 * STEP - 1) * size, c, valid)
    # Only subtrees with a following query interval need a parent.
    if GROUPS > 1 and node < GROUPS - 1:
        d = tl.load(src + 3 * size, valid, 0.).to(tl.float32)
        p4 = tl.load(pref + 4 * STEP, valid, 0.)
        decay_d = (p4 - tl.load(pref + 3 * STEP, valid, 0.)).to(tl.float32)
        cd = c * tl.exp(decay_d) + d
        tl.store(roots + group * size + x, ab * tl.exp((p4 - p2).to(tl.float32)) + cd, valid)


@triton.jit
def _publish_left_kernel(raw, history, N: tl.constexpr, H: tl.constexpr,
                         K: tl.constexpr, V: tl.constexpr, X: tl.constexpr):
    # A final two-child root only needs its left child for forward attention.
    batch = tl.program_id(1).to(tl.int64)
    x = tl.program_id(0) * X + tl.arange(0, X)
    size: tl.constexpr = K * H * V
    head = x % (H * V) // V
    dst = ((batch * N + N // 2 - 1) * H + head) * K * V + x // (H * V) * V + x % V
    tl.store(history + dst, tl.load(raw + batch * 2 * size + x, x < size, 0.), x < size)


@triton.jit
def _weight_kernel(scores, local_g, scales, lut, weights, prefix, inter_weights,
                   T: tl.constexpr, H: tl.constexpr, L: tl.constexpr, C: tl.constexpr,
                   N: tl.constexpr, LEVELS: tl.constexpr):
    tile = tl.program_id(0)
    row_tile = tile // (C // 64)
    col_tile = tile % (C // 64)
    bh = tl.program_id(1)
    head = bh % H
    chunk = tl.program_id(2)
    first = (bh // H).to(tl.int64) * T + chunk * C
    rows = row_tile * 32 + tl.arange(0, 32)
    if col_tile <= row_tile // 2:
        cols = col_tile * 64 + tl.arange(0, 64)
        score = tl.load(scores + (first + rows[:, None]) * C + cols[None, :])
        gm = tl.load(local_g + (first + rows) * H + head)
        gn = tl.load(local_g + (first + cols) * H + head)
        decay = tl.exp(gm[:, None] - gn[None, :])
        if col_tile < row_tile // 2:
            # Two distinct 64-token blocks share one level across this whole tile.
            level_id = 7 + tl.log2((col_tile ^ (row_tile // 2)).to(tl.float32)).to(tl.int32)
            gain = tl.load(scales + ((first + rows) * H + head) * L + level_id)
            weighted = score * (decay * gain[:, None].to(tl.float32))
        else:
            levels = tl.load(lut + rows[:, None] * C + cols[None, :])
            gain_matrix = tl.load(scales + ((first + rows[:, None]) * H + head) * L + levels)
            weighted = score * (decay * gain_matrix.to(tl.float32))
        base = (bh.to(tl.int64) * T + chunk * C) * C
        tl.store(weights + base + rows[:, None] * C + cols[None, :],
                 tl.where(rows[:, None] >= cols[None, :], weighted, 0.))
    if LEVELS > 0 and col_tile == 0:
        pos = first + rows
        gate = tl.load(local_g + pos * H + head)
        pref = prefix + bh.to(tl.int64) * (N + 1)
        current = tl.load(pref + chunk)
        for level in tl.static_range(LEVELS):
            size = 1 << level
            if (chunk & size) != 0:
                mid = chunk // (2 * size) * (2 * size) + size
                elapsed = (current - tl.load(pref + mid)).to(tl.float32)
                scale = tl.load(scales + (pos * H + head) * L + L - LEVELS + level)
                tl.store(inter_weights + (pos * H + head) * LEVELS + level,
                         tl.exp(gate + elapsed) * scale)


@triton.jit
def _output_kernel(q, v, weights, history, inter_weights, out,
                   T: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                   C: tl.constexpr, N: tl.constexpr, LEVELS: tl.constexpr,
                   M: tl.constexpr, BV: tl.constexpr):
    column_tile = tl.program_id(0)
    head = column_tile // (V // BV)
    batch = tl.program_id(2).to(tl.int64)
    bh = batch * H + head
    row_tile = tl.program_id(1)
    chunk = row_tile // (C // M)
    rows = row_tile % (C // M) * M + tl.arange(0, M)
    cols_v = (column_tile % (V // BV)) * BV + tl.arange(0, BV)
    first = batch * T + chunk * C
    pos = first + rows
    acc = tl.full((M, BV), 0, tl.float32)
    wbase = weights + (bh.to(tl.int64) * T + chunk * C) * C
    for sub in range(row_tile % (C // M) * M // 64 + tl.cdiv(M, 64)):
        cols = sub * 64 + tl.arange(0, 64)
        w = tl.load(wbase + rows[:, None] * C + cols[None, :],
                    mask=sub <= rows[:, None] // 64, other=0.)
        values = tl.load(v + ((first + cols[:, None]) * H + head) * V + cols_v[None, :])
        acc += tl.dot(w, values)
    if LEVELS > 0:
        keys = tl.arange(0, K)
        query = tl.load(q + pos[:, None] * K + keys[None, :])
        for level in tl.static_range(LEVELS):
            size = 1 << level
            if (chunk & size) != 0:
                end = chunk // (2 * size) * (2 * size) + size - 1
                base = ((batch * N + end) * H + head) * K * V
                state = tl.load(history + base + keys[:, None] * V + cols_v[None, :])
                scale = tl.load(inter_weights + (pos * H + head) * LEVELS + level)
                if K == 128:
                    scaled_query = (query.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
                    acc += tl.dot(scaled_query, state)
                else:
                    acc += tl.dot(query, state) * scale[:, None]
    tl.store(out + (pos[:, None] * H + head) * V + cols_v[None, :], acc)


@triton.jit
def _short_local_kernel(q, k, v, g, scales, lut, out, workspace,
                        T: tl.constexpr, H: tl.constexpr, L: tl.constexpr):
    chunk = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh % H
    d = tl.arange(0, 64)
    count: tl.constexpr = (T + 63) // 64
    valid = chunk * 64 + d < T if T % 64 else tl.full((64,), True, tl.int1)
    t = (bh // H).to(tl.int64) * T + chunk * 64 + d
    q_block = tl.load(q + t[:, None] * 64 + d[None, :], valid[:, None], 0.)
    k_block = tl.load(k + t[:, None] * 64 + d[None, :], valid[:, None], 0.)
    v_block = tl.load(v + (t[:, None] * H + head) * 64 + d[None, :], valid[:, None], 0.)
    gates = tl.load(g + t * H + head, valid, 0.)
    scan = tl.cumsum(gates, 0)
    level = tl.load(lut + d[:, None] * 64 + d[None, :])
    scale_mask = valid[:, None] & valid[None, :] if T < 64 else valid[:, None]
    gain = tl.load(scales + (t[:, None] * H + head) * L + level, scale_mask, 0.)
    score = tl.dot(q_block, tl.trans(k_block)) * (tl.exp(scan[:, None] - scan[None, :]) * gain)
    score = tl.where(d[:, None] >= d[None, :], score, 0.)
    index = (bh.to(tl.int64) * count + chunk) * 4096 + d[:, None] * 64 + d[None, :]
    # Recover the low bits discarded by the BF16 matrix operand.
    score_hi = score.to(tl.bfloat16)
    score_lo = (score - score_hi.to(tl.float32)).to(tl.bfloat16)
    local = tl.dot(score_hi, v_block) + tl.dot(score_lo, v_block)
    value_idx = (t[:, None] * H + head) * 64 + d[None, :]
    if T <= 64:
        tl.store(out + value_idx, local, valid[:, None])
        return
    tail = tl.sum(gates, 0)
    # The FP32 workspace holds leaves, token gate sums, then chunk gate sums.
    bh_count = tl.num_programs(1).to(tl.int64)
    local_g = workspace + bh_count * count * 4096
    tails = local_g + bh_count * T
    tl.store(local_g + t * H + head, scan, valid)
    tl.store(tails + bh * count + chunk, tail)
    # Keep local and history contributions in FP32 until the final BF16 store.
    tl.store(tails + bh_count * count + value_idx, local, valid[:, None])
    if chunk < count - 1:
        weighted_v = (v_block * tl.exp(tail - scan)[:, None]).to(tl.bfloat16)
        tl.store(workspace + index, tl.dot(tl.trans(k_block), weighted_v))


@triton.jit
def _short_tree_kernel(workspace, history, N: tl.constexpr, T: tl.constexpr, LANES: tl.constexpr, LEVELS: tl.constexpr):
    # Round the gather axis up to a power of two; only the first N chunks exist.
    bh = tl.program_id(1)
    chunk = tl.arange(0, LANES)
    x = tl.program_id(0) * 64 + tl.arange(0, 64)
    index = (bh.to(tl.int64) * N + chunk[:, None]) * 4096 + x[None, :]
    tails = workspace + tl.num_programs(1).to(tl.int64) * (N * 4096 + T)
    states = tl.load(workspace + index, chunk[:, None] < N - 1, 0.)
    gates = tl.load(tails + bh * N + chunk, chunk < N, 0.)
    for level in tl.static_range(1, LEVELS):
        half = 1 << (level - 1)
        active = (chunk + 1) % (2 * half) == 0
        sibling = chunk ^ half
        left = tl.gather(states, sibling[:, None] + tl.full((LANES, 64), 0, tl.int32), 0)
        states = tl.where(active[:, None], left * tl.exp(gates)[:, None] + states, states)
        gates = tl.where(active, tl.gather(gates, sibling, 0) + gates, gates)
    tl.store(history + index, states, chunk[:, None] < N - 1)


@triton.jit
def _short_output_kernel(q, scales, workspace, history, out,
                         T: tl.constexpr, H: tl.constexpr, L: tl.constexpr):
    bh = tl.program_id(1)
    head = bh % H
    chunk = tl.program_id(0)
    d = tl.arange(0, 64)
    count: tl.constexpr = (T + 63) // 64
    valid = chunk * 64 + d < T if T % 64 else tl.full((64,), True, tl.int1)
    t = (bh // H).to(tl.int64) * T + chunk * 64 + d
    query = tl.load(q + t[:, None] * 64 + d[None, :], valid[:, None], 0.)
    bh_count = tl.num_programs(1).to(tl.int64)
    local_g = workspace + bh_count * count * 4096
    tails = local_g + bh_count * T
    gates = tl.load(local_g + t * H + head, valid, 0.)
    value_idx = (t[:, None] * H + head) * 64 + d[None, :]
    acc = tl.load(tails + bh_count * count + value_idx, valid[:, None], 0.)
    later = tl.full((), 0, tl.float32)
    for level in tl.static_range(L - 7):
        size = 1 << level
        if (chunk & size) != 0:
            end = chunk // (2 * size) * (2 * size) + size - 1
            base = (bh.to(tl.int64) * count + end) * 4096
            state = tl.load(history + base + d[:, None] * 64 + d[None, :])
            gain = tl.load(scales + (t * H + head) * L + level + 7, valid, 0.)
            acc += tl.dot(query, state) * (gain * tl.exp(gates + later))[:, None]
            previous = end - size + 1 + tl.arange(0, 1 << level)
            later += tl.sum(tl.load(tails + bh * count + previous), 0)
    tl.store(out + (t[:, None] * H + head) * 64 + d[None, :], acc, valid[:, None])


def _short_forward(q, k, v, g, scales, out):
    batch, sequence, heads, _ = v.shape
    count = (sequence + 63) // 64
    depth = (count - 1).bit_length()
    levels = scales.shape[-1]
    if count == 1:
        _short_local_kernel[(1, batch * heads)](
            q, k, v, g, scales, _level_lut(q.device, 64), out, out, sequence, heads, levels
        )
        return out
    scratch_size = g.numel() + batch * heads * count * (4096 + 1)
    scratch_size += v.numel()
    workspace = torch.empty(scratch_size, device=q.device, dtype=g.dtype)
    history = (torch.empty((batch, heads, count, 64, 64), device=v.device, dtype=v.dtype)
               if sequence % 64 else torch.empty_like(v))
    grid = (count, batch * heads)
    _short_local_kernel[grid](
        q, k, v, g, scales, _level_lut(q.device, 64), out, workspace,
        sequence, heads, levels
    )
    _short_tree_kernel[(64, batch * heads)](workspace, history, count, sequence, 1 << depth, depth)
    _short_output_kernel[grid](q, scales, workspace, history, out, sequence, heads, levels)
    return out


@triton.jit
def _full_leaf_kernel(k, v, prefix, states, T: tl.constexpr, H: tl.constexpr,
                      K: tl.constexpr, V: tl.constexpr, N: tl.constexpr):
    # Only complete chunks followed by a query need a history entry.
    chunk = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2)
    keys = tile // (V // 64) * 64 + tl.arange(0, 64)
    cols = tile % (V // 64) * 64 + tl.arange(0, 64)
    t = (bh // H) * T + chunk * 64 + tl.arange(0, 64)
    gate = tl.load(prefix + t * H + bh % H)
    last_gate = tl.load(prefix + ((bh // H) * T + chunk * 64 + 63) * H + bh % H)
    decay = tl.exp((last_gate - gate).to(tl.float32))
    kk = tl.load(k + t[:, None] * K + keys[None, :])
    vv = tl.load(v + (t[:, None] * H + bh % H) * V + cols[None, :])
    leaf = tl.dot(tl.trans(kk), (vv * decay[:, None]).to(tl.bfloat16))
    ptr = states + (bh * N + chunk) * K * V
    tl.store(ptr + keys[:, None] * V + cols[None, :], leaf)


@triton.jit
def _merge_full_pairs_kernel(states, prefix, T: tl.constexpr, H: tl.constexpr,
                             KV: tl.constexpr, N: tl.constexpr, HALF: tl.constexpr):
    bh = tl.program_id(1).to(tl.int64)
    end = (tl.program_id(0) + 1) * (2 * HALF) - 1
    x = tl.program_id(2) * 256 + tl.arange(0, 256)
    gate = prefix + ((bh // H) * T + (end + 1) * 64 - 1) * H + bh % H
    decay = tl.exp((tl.load(gate) - tl.load(gate - HALF * 64 * H)).to(tl.float32))
    right = states + (bh * N + end) * KV + x
    tl.store(right, tl.load(right - HALF * KV) * decay + tl.load(right))


@triton.jit
def _tail_output_kernel(q, k, v, prefix, scales, lut, states, out,
                        T: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                        L: tl.constexpr, N: tl.constexpr, DEPTH: tl.constexpr):
    chunk = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2) * 64 + tl.arange(0, 64)
    row = tl.arange(0, 64)
    pos = chunk * 64 + row
    valid = pos < T
    t = (bh // H) * T + pos
    keys = tl.arange(0, K)
    qk_ptr = t[:, None] * K + keys[None, :]
    query = tl.load(q + qk_ptr, valid[:, None], 0.)
    key = tl.load(k + qk_ptr, valid[:, None], 0.)
    gate = tl.load(prefix + t * H + bh % H, valid, 0.)
    level = tl.load(lut + row[:, None] * 64 + row[None, :])
    causal = valid[:, None] & valid[None, :] & (row[:, None] >= row[None, :])
    scale_ptr = scales + (t * H + bh % H) * L
    gain = tl.load(scale_ptr[:, None] + level, causal, 0.)
    delta = tl.where(causal, (gate[:, None] - gate[None, :]).to(tl.float32), -float("inf"))
    weight = tl.dot(query, tl.trans(key)) * (tl.exp(delta) * gain)
    value_ptr = (t[:, None] * H + bh % H) * V + cols[None, :]
    values = tl.load(v + value_ptr, valid[:, None], 0.)
    acc = tl.dot(weight.to(tl.bfloat16), values)
    for depth in tl.static_range(DEPTH):
        span = 1 << depth
        if chunk & span:
            end = (chunk // (2 * span)) * (2 * span) + span - 1
            ptr = states + (bh * N + end) * K * V
            hist = tl.load(ptr + keys[:, None] * V + cols[None, :]).to(tl.bfloat16)
            past = tl.load(prefix + ((bh // H) * T + (end + 1) * 64 - 1) * H + bh % H)
            factor = tl.load(scale_ptr + 7 + depth, valid, 0.)
            acc += tl.dot(query, hist) * (factor * tl.exp((gate - past).to(tl.float32)))[:, None]
    tl.store(out + value_ptr, acc, valid[:, None])


def _tail_forward(q, k, v, g, scales, out):
    batch, length, heads, width = v.shape
    key_dim = q.shape[-1]
    chunks = triton.cdiv(length, 64)
    history_count = chunks - 1
    prefix = torch.cumsum(g, dim=1, dtype=torch.float64)
    states = q
    if history_count:
        states = torch.empty((batch, heads, history_count, key_dim, width),
                             device=q.device, dtype=torch.float32)
        _full_leaf_kernel[(history_count, batch * heads, (key_dim // 64) * (width // 64))](
            k, v, prefix, states, length, heads, key_dim, width, history_count
        )
        # A node ending at j represents the largest completed dyadic interval ending there.
        half = 1
        while 2 * half <= history_count:
            groups = history_count // (2 * half)
            _merge_full_pairs_kernel[(groups, batch * heads, key_dim * width // 256)](
                states, prefix, length, heads, key_dim * width, history_count, half
            )
            half *= 2
    _tail_output_kernel[(chunks, batch * heads, width // 64)](
        q, k, v, prefix, scales, _level_lut(q.device, 64), states, out,
        length, heads, key_dim, width, scales.shape[-1], history_count, history_count.bit_length(),
    )
    return out


def _validate_inputs(q, k, v, g, level_scales):
    tensors = (q, k, v, g, level_scales)
    if not all(tensor.is_cuda for tensor in tensors):
        raise ValueError("chunk_log_linear_attn requires CUDA tensors")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all inputs must be on the same CUDA device")
    if any(tensor.requires_grad for tensor in tensors):
        raise RuntimeError("chunk_log_linear_attn is forward-only and does not support autograd")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("chunk_log_linear_attn supports BF16 q, k, and v")
    if g.dtype != torch.float32:
        raise ValueError("g must use float32")
    if level_scales.dtype != q.dtype:
        raise ValueError("level_scales must have the same dtype as q")
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 tensors with matching q/k shapes")
    if q.shape[2] != 1 or k.shape[2] != 1:
        raise ValueError("chunk_log_linear_attn requires one shared Q/K head")
    batch, sequence, _, key_dim = q.shape
    heads, value_dim = v.shape[2], v.shape[-1]
    if v.shape[:2] != (batch, sequence):
        raise ValueError("v must have shape [B, T, H, V]")
    if g.shape != (batch, sequence, heads):
        raise ValueError("g must have shape [B, T, H]")
    if sequence < 1:
        raise ValueError("sequence length must be positive")
    if key_dim not in (64, 128, 256) or value_dim not in (64, 128, 256):
        raise ValueError("this kernel supports K/V in {64, 128, 256}")
    if level_scales.ndim != 4:
        raise ValueError("level_scales must be rank 4")
    levels = level_scales.shape[-1]
    if level_scales.shape[:3] != (batch, sequence, heads):
        raise ValueError("level_scales must have shape [B, T, H, L]")
    if levels != math.ceil(math.log2(sequence)) + 1:
        raise ValueError("invalid level_scales level count")
    return batch, sequence, heads, key_dim, value_dim, levels


def chunk_log_linear_attn(q, k, v, g, level_scales):
    """Compute causal Log-Linear Attention for BF16 inputs with one shared Q/K head."""
    batch, sequence, heads, key_dim, value_dim, levels = _validate_inputs(q, k, v, g, level_scales)
    q, k, v, g, level_scales = (x.contiguous() for x in (q, k, v, g, level_scales))
    out = torch.empty_like(v)
    if batch == 0 or heads == 0:
        return out

    # Check the short specialization before the general partial-chunk fallback.
    if key_dim == value_dim == 64 and sequence < 2048:
        return _short_forward(q, k, v, g, level_scales, out)

    if sequence < 64 or sequence & (sequence - 1):
        return _tail_forward(q, k, v, g, level_scales, out)

    chunk = min(256, sequence)
    count = sequence // chunk
    tree_levels = count.bit_length() - 1
    history = prefix = inter_weights = q
    if tree_levels:
        local_g = torch.empty_like(g)
        scaled_v = torch.empty_like(v)
        _gate_values_kernel[(batch * count, heads, value_dim // 64)](
            v, g, scaled_v, local_g, heads, value_dim, chunk, 64
        )
        prefix = torch.empty((batch, heads, count + 1), device=q.device, dtype=torch.float64)
        if count <= 4096:
            _chunk_prefix_kernel[(batch * heads,)](local_g, prefix, count, heads, chunk)
        else:
            tails = local_g.view(batch, count, chunk, heads)[:, :, -1].transpose(1, 2)
            prefix[..., 0].zero_()
            torch.cumsum(tails, -1, dtype=torch.float64, out=prefix[..., 1:])
        width = heads * value_dim
        # K is shared by all value heads. One GEMM produces all leaf states as [K,H*V].
        states = torch.bmm(
            k.view(-1, chunk, key_dim).transpose(1, 2),
            scaled_v.view(-1, chunk, width),
            out_dtype=torch.float32,
        )
        del scaled_v
        history = torch.empty((batch, count, heads, key_dim, value_dim),
                              device=q.device, dtype=q.dtype)
        step = 1
        columns = triton.cdiv(key_dim * width, 256)
        while step * 4 <= count:
            groups = count // (4 * step)
            roots = (torch.empty((batch * groups, key_dim, width), device=q.device,
                                 dtype=torch.float32) if groups > 1 else states)
            _fold_four_kernel[(columns, batch * groups)](
                states, history, prefix, roots, count, heads, key_dim, value_dim, groups, step, 256
            )
            states = roots
            del roots
            step *= 4
        if step < count:
            _publish_left_kernel[(columns, batch)](states, history, count, heads, key_dim, value_dim, 256)
        del states
        inter_weights = torch.empty((batch, sequence, heads, tree_levels),
                                    device=q.device, dtype=torch.float32)

    else:
        local_g = g.cumsum(1)

    scores = torch.empty((batch, sequence, chunk), device=q.device, dtype=torch.float32)
    weight_tiles = (chunk // 32) * (chunk // 64)
    _qk_kernel[(weight_tiles, batch * count)](q, k, scores, key_dim, chunk)
    weights = torch.empty((batch, heads, sequence, chunk), device=q.device, dtype=q.dtype)
    _weight_kernel[(weight_tiles, batch * heads, count)](
        scores, local_g, level_scales, _level_lut(q.device, chunk), weights, prefix,
        inter_weights, sequence, heads, levels, chunk, count, tree_levels
    )
    rows = min(chunk, 128 if key_dim <= 128 else 64)
    _output_kernel[(heads * (value_dim // 64), sequence // rows, batch)](
        q, v, weights, history, inter_weights, out, sequence, heads, key_dim, value_dim,
        chunk, count, tree_levels, rows, 64, num_warps=4
    )
    return out


log_linear_attn = chunk_log_linear_attn
__all__ = ["log_linear_attn", "chunk_log_linear_attn"]
