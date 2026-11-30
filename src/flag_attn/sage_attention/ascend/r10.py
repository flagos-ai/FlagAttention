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

"""R10 causal SageAttention for Ascend."""

import torch
import triton
import triton.language as tl

from ..native.quantization import KEY_SCALE_BLOCK, QUERY_SCALE_BLOCK

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None


# The NPU launch limit is 65535 physical blocks. Leave headroom for the MIX
# launcher to expand logical blocks. Each program processes additional tiles.
_MAX_QUERY_PROGRAMS = 16384


def is_available(query):
    return (
        callable(getattr(tle, "load", None))
        and query.device.type == "npu"
        and query.shape[-1] in (64, 128)
        and query.shape[0] * query.shape[1] <= _MAX_QUERY_PROGRAMS
    )


def _tile_configs():
    # Candidate tiles divide the quantization blocks and keep the diagonal
    # aligned. Triton measures all candidates and caches the chosen config.
    return [
        triton.Config(
            {"BLOCK_M": QUERY_SCALE_BLOCK // q_parts, "BLOCK_N": KEY_SCALE_BLOCK // k_parts},
            num_warps=num_warps,
            num_stages=1,
        )
        for q_parts, k_parts in ((1, 1), (2, 1), (1, 2))
        for num_warps in (4, 8)
    ]


@triton.jit
def _attn_fwd_causal(acc, l_i, m_i, q, q_scale, kv_len,
                     K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                     start_m, offs_m, offs_n,
                     BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
                     K_SCALE_BLOCK: tl.constexpr,
                     DIAGONAL: tl.constexpr):
    # M64/M128 and N64 align the history/diagonal split to absolute K blocks.
    q_start = start_m * BLOCK_M
    lo, hi = 0, q_start
    if DIAGONAL:
        lo, hi = q_start, tl.minimum(q_start + BLOCK_M, kv_len)
    # Skip all key tiles after the current query block.
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k_ptrs = K_ptrs + start_n * stride_kn
        v_ptrs = V_ptrs + start_n * stride_vn
        k = tle.load(k_ptrs, mask=offs_n[None, :] < kv_len - start_n, other=0, is_async=True)
        v = tle.load(v_ptrs, mask=offs_n[:, None] < kv_len - start_n, other=0, is_async=True)
        k_scale = tl.load(K_scale_ptr + start_n // K_SCALE_BLOCK)
        qk = tl.dot(q, k).to(tl.float32) * q_scale
        qk = qk * k_scale
        if DIAGONAL:
            visible = (start_n + offs_n[None, :] <= offs_m[:, None]) & (start_n + offs_n[None, :] < kv_len)
            qk = tl.where(visible, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        # FP16 softmax bookkeeping: exp2 and the [BLOCK_M, HEAD_DIM]
        # accumulator rescale run on the AIV vector pipe, which executes
        # FP16 at twice the FP32 rate (msprof: aiv_vec_time is 40.7% of
        # block time on method-A). The row-sum stays FP32 to bound the
        # reduction error; scores and the max stay FP32 for range safety.
        p = tl.math.exp2(qk - m_ij[:, None]).to(tl.float16)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p.to(tl.float32), 1)
        alpha_h = alpha.to(tl.float16)
        acc = acc * alpha_h[:, None]
        acc += tl.dot(p, v, out_dtype=tl.float16)
        m_i = m_ij
    return acc, l_i, m_i


@triton.autotune(
    configs=_tile_configs(),
    key=["length", "HEAD_DIM", "HEADS", "KV_GROUPS"],
    cache_results=True,
)
@triton.jit
def _attn_fwd(
    Q, K, V, QScale, KScale, Out,
    stride_qb, stride_qh, stride_qs,
    stride_kb, stride_kh, stride_ks,
    stride_vb, stride_vh, stride_vs,
    stride_ob, stride_oh, stride_os,
    length, HEADS: tl.constexpr, KV_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    Q_SCALE_BLOCK: tl.constexpr, K_SCALE_BLOCK: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    kv_head = head // KV_GROUPS
    q_scale_base = QScale + (batch * HEADS + head) * tl.cdiv(length, Q_SCALE_BLOCK)
    k_scale = KScale + (batch * (HEADS // KV_GROUPS) + kv_head) * tl.cdiv(length, K_SCALE_BLOCK)
    q_base = Q + batch * stride_qb + head * stride_qh
    k_base = K + batch * stride_kb + kv_head * stride_kh
    v_base = V + batch * stride_vb + kv_head * stride_vh
    out_base = Out + batch * stride_ob + head * stride_oh
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    k_ptrs = k_base + offs_n[None, :] * stride_ks + offs_d[:, None]
    v_ptrs = v_base + offs_n[:, None] * stride_vs + offs_d[None, :]

    for tile in range(tl.program_id(0), tl.cdiv(length, BLOCK_M), tl.num_programs(0)):
        offs_m = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        q_ptrs = q_base + offs_m[:, None] * stride_qs + offs_d[None, :]
        q = tl.load(q_ptrs, mask=offs_m[:, None] < length, other=0)
        q_scale = tl.load(q_scale_base + (tile * BLOCK_M) // Q_SCALE_BLOCK)
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float16)

        acc, l_i, m_i = _attn_fwd_causal(
            acc, l_i, m_i, q, q_scale, length, k_ptrs, k_scale, v_ptrs,
            stride_ks, stride_vs, tile, offs_m, offs_n,
            BLOCK_M, HEAD_DIM, BLOCK_N, K_SCALE_BLOCK, False,
        )
        acc, l_i, m_i = _attn_fwd_causal(
            acc, l_i, m_i, q, q_scale, length, k_ptrs, k_scale, v_ptrs,
            stride_ks, stride_vs, tile, offs_m, offs_n,
            BLOCK_M, HEAD_DIM, BLOCK_N, K_SCALE_BLOCK, True,
        )
        out = out_base + offs_m[:, None] * stride_os + offs_d[None, :]
        tl.store(out, (acc / l_i[:, None]).to(Out.type.element_ty), mask=offs_m[:, None] < length)


def forward(q, k, v, q_scale, k_scale, output_dtype):
    """Launch R10 on equal-length HND tensors and block-quantized Q and K."""
    batch, heads, length, head_dim = q.shape
    kv_groups = heads // k.shape[1]
    q, k = q.contiguous(), k.contiguous()
    v = v.to(torch.float16).contiguous()
    out = torch.empty(q.shape, dtype=output_dtype, device=q.device)
    query_programs = _MAX_QUERY_PROGRAMS // (batch * heads)

    def grid(meta):
        return min(triton.cdiv(length, meta["BLOCK_M"]), query_programs), heads, batch

    _attn_fwd[grid](
        q, k, v, q_scale.contiguous(), k_scale.contiguous(), out,
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3],
        length, heads, kv_groups, HEAD_DIM=head_dim,
        Q_SCALE_BLOCK=QUERY_SCALE_BLOCK, K_SCALE_BLOCK=KEY_SCALE_BLOCK,
    )
    return out
