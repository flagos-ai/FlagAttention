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

from functools import lru_cache

import torch
import triton
import triton.language as tl

_Q_SCALE_BLOCK = 128
_K_SCALE_BLOCK = 64
_V_PACK_ELEMENTS = 16 * 128
_V_ROWS_PER_SM = 32 * 128  # Grouped V packing budgets 1 MiB per SM for FP16 at D=128.

_DEFAULT_CONFIGS = [
    triton.Config({"BLOCK_M": block_m, "BLOCK_N": block_n}, num_warps=num_warps, num_stages=1)
    for block_m, block_n in ((64, 64), (128, 64), (128, 32))
    for num_warps in (4, 8)
]

# At D=128, only 32-column tiles support explicit masks and partial KV blocks.
_D128_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=8, num_stages=2),
]

_D128_SPLIT_V = triton.Config(
    {"BLOCK_M": 64, "BLOCK_N": 64, "pipeline_load_num": 0, "scenario": "mla"},
    num_warps=4,
    num_stages=2,
)
_D128_TRANSPOSED = triton.Config(
    {"BLOCK_M": 128, "BLOCK_N": 64, "TRANSPOSED": True, "pipeline_load_num": 0, "scenario": "mla"},
    num_warps=4,
    num_stages=2,
)
_D128_ALIGNED = [_D128_SPLIT_V, _D128_TRANSPOSED]
_TILE_CONFIGS = _DEFAULT_CONFIGS + _D128_CONFIGS + _D128_ALIGNED


def _prune_tile_configs(configs, named_args, **kwargs):
    if kwargs.get("PACKED_V"):
        return [c for c in configs if c == _D128_TRANSPOSED]
    if kwargs["HEAD_DIM"] == 128:
        kv_len = named_args.get("kv_len")
        aligned = kv_len is not None and kv_len % 64 == 0 and named_args.get("mask") is None
        candidates = _D128_ALIGNED if aligned else _D128_CONFIGS
        return [c for c in configs if c in candidates]
    expected_warps = 4 if kwargs["HEAD_DIM"] == 64 else 8
    return [c for c in configs if c in _DEFAULT_CONFIGS and c.num_warps == expected_warps]


@triton.jit
def _attn_fwd_split_v(
    q, q_scale, K_ptrs, K_scale_ptr, V_ptrs,
    stride_kn, stride_vn, stride_vd, stride_ksn,
    kv_len, start_m, offs_m, offs_n,
    CAUSAL: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr, K_SCALE_BLOCK: tl.constexpr,
):
    tl.static_assert(BLOCK_M == BLOCK_N and BLOCK_N == K_SCALE_BLOCK)
    HALF: tl.constexpr = HEAD_DIM // 2

    acc_lo = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    sums = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    diagonal = start_m * BLOCK_M
    hi = tl.minimum(diagonal + BLOCK_M, kv_len) if CAUSAL else kv_len
    if CAUSAL:
        next_scale = tl.load(K_scale_ptr)

    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = tl.load(K_ptrs)
        if CAUSAL:
            k_scale = next_scale
        else:
            k_scale = tl.load(K_scale_ptr + (start_n // K_SCALE_BLOCK) * stride_ksn)

        qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)
        if CAUSAL:
            if start_n >= diagonal:
                visible = offs_m[:, None] >= start_n + offs_n[None, :]
                qk = tl.where(visible, qk, float("-inf"))
        else:
            v_lo = tl.load(V_ptrs)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        if CAUSAL:
            v_lo = tl.load(V_ptrs)
        v_hi = tl.load(V_ptrs + HALF * stride_vd)
        if CAUSAL:
            next_scale = tl.load(
                K_scale_ptr + (start_n // K_SCALE_BLOCK + 1) * stride_ksn,
                mask=start_n + BLOCK_N < hi,
                other=0.0,
            )

        alpha = tl.math.exp2(m_i - m_ij)
        sums = sums * alpha[:, None] + p
        acc_lo = acc_lo * alpha[:, None]
        acc_hi = acc_hi * alpha[:, None]
        p = p.to(tl.float16)
        acc_lo += tl.dot(p, v_lo, out_dtype=tl.float32)
        acc_hi += tl.dot(p, v_hi, out_dtype=tl.float32)
        m_i = m_ij

        K_ptrs += BLOCK_N * stride_kn
        V_ptrs += BLOCK_N * stride_vn

    # Undo the interleaving from tl.join to keep the two channel ranges contiguous.
    pair = tl.permute(tl.join(acc_lo, acc_hi), (0, 2, 1))
    return tl.reshape(pair, (BLOCK_M, HEAD_DIM)), sums, m_i


@triton.jit
def _split_kv_halves(x):
    # Move the KV half selector to the last axis for tl.split.
    rows: tl.constexpr = x.shape[0] // 2
    cols: tl.constexpr = x.shape[1]
    grouped = tl.reshape(x, (2, rows, cols))
    return tl.split(tl.permute(grouped, (1, 2, 0)))


@triton.jit
def _pack_v_kernel(V, Packed):
    # Pack each 16 x 128 slab as four panels with four adjacent KV rows per channel.
    offsets = tl.program_id(0).to(tl.int64) * 2048 + tl.arange(0, 2048)
    v = tl.reshape(tl.load(V + offsets), (4, 4, 4, 32))
    panels = tl.permute(v, (2, 0, 3, 1))
    tl.store(Packed + offsets, tl.reshape(panels, (2048,)))


@triton.jit
def _attn_fwd_transposed(
    q, q_scale, K_ptrs, K_scale_ptr, V_ptrs,
    stride_kn, stride_vn, stride_ksn,
    kv_len, start_m, offs_n,
    CAUSAL: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr, K_SCALE_BLOCK: tl.constexpr, PACKED_V: tl.constexpr,
):
    # Accumulate PV as [D/2, Q] to match the [KV, Q] score layout.
    tl.static_assert(BLOCK_N == K_SCALE_BLOCK and BLOCK_M % BLOCK_N == 0)
    HALF: tl.constexpr = HEAD_DIM // 2

    acc_even = tl.zeros([HALF, BLOCK_M], dtype=tl.float32)
    acc_odd = tl.zeros([HALF, BLOCK_M], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    sums = tl.zeros([BLOCK_N, BLOCK_M], dtype=tl.float32)

    diagonal = start_m * BLOCK_M
    hi = tl.minimum(diagonal + BLOCK_M, kv_len) if CAUSAL else kv_len

    if not CAUSAL:
        next_qk_scale = q_scale * tl.load(K_scale_ptr, mask=hi > 0, other=0.0)

    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        if CAUSAL:
            qk_scale = q_scale * tl.load(K_scale_ptr)
        else:
            qk_scale = next_qk_scale

        k = tl.load(tl.trans(K_ptrs))
        qk_t = tl.dot(k, tl.trans(q)).to(tl.float32) * qk_scale
        if CAUSAL:
            if start_n >= diagonal:
                visible = offs_n[:, None] + (start_n - diagonal) <= tl.arange(0, BLOCK_M)[None, :]
                qk_t = tl.where(visible, qk_t, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk_t, 0))
        alpha = tl.math.exp2(m_i - m_ij)
        acc_even = acc_even * alpha[None, :]
        acc_odd = acc_odd * alpha[None, :]

        if PACKED_V:
            packed_lo = tl.load(V_ptrs)
        p_t = tl.math.exp2(qk_t - m_ij[None, :])

        if PACKED_V:
            packed_hi = tl.load(V_ptrs + (BLOCK_N // 2) * HEAD_DIM)
            values = tl.trans(tl.join(packed_lo, packed_hi))
            panels = tl.reshape(values, (4, 4, 4, 32, 4))
            v = tl.reshape(tl.permute(panels, (0, 2, 4, 1, 3)), (BLOCK_N, HEAD_DIM))
        else:
            v = tl.load(V_ptrs)

        if CAUSAL:
            p16 = p_t.to(tl.float16)
            v_even, v_odd = tl.split(tl.reshape(v, (BLOCK_N, HALF, 2)))
            sums = sums * alpha[None, :] + p_t
            acc_even += tl.dot(tl.trans(v_even), p16, out_dtype=tl.float32)
            acc_odd += tl.dot(tl.trans(v_odd), p16, out_dtype=tl.float32)
        else:
            sums = sums * alpha[None, :] + p_t
            v_even, v_odd = tl.split(tl.reshape(v, (BLOCK_N, HALF, 2)))
            even_lo, even_hi = _split_kv_halves(v_even)
            odd_lo, odd_hi = _split_kv_halves(v_odd)
            p_lo, p_hi = _split_kv_halves(p_t)
            p_lo = p_lo.to(tl.float16)
            p_hi = p_hi.to(tl.float16)

            # Accumulate both KV halves in FP32 before adding the rescaled history.
            pv_even = tl.dot(tl.trans(even_lo), p_lo, out_dtype=tl.float32)
            pv_even = tl.dot(tl.trans(even_hi), p_hi, acc=pv_even, out_dtype=tl.float32)
            pv_odd = tl.dot(tl.trans(odd_lo), p_lo, out_dtype=tl.float32)
            pv_odd = tl.dot(tl.trans(odd_hi), p_hi, acc=pv_odd, out_dtype=tl.float32)
            acc_even += pv_even
            acc_odd += pv_odd

            next_qk_scale = q_scale * tl.load(
                K_scale_ptr + stride_ksn,
                mask=hi - start_n > BLOCK_N,
                other=0.0,
            )

        m_i = m_ij
        K_scale_ptr += stride_ksn
        K_ptrs += BLOCK_N * stride_kn
        V_ptrs += BLOCK_N * stride_vn

    pair = tl.join(tl.trans(acc_even), tl.trans(acc_odd))
    return tl.reshape(pair, (BLOCK_M, HEAD_DIM)), tl.trans(sums), m_i


@triton.jit
def _attn_fwd_inner(
    q, q_scale, qo_len, kv_len, K_ptrs, K_scale_ptr, V_ptrs,
    stride_kn, stride_vn, stride_ksn,
    start_m, mask_ptrs, stride_maskn,
    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,
    K_SCALE_BLOCK: tl.constexpr, FULL_KV: tl.constexpr, SPLIT_SUM: tl.constexpr,
):
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    if SPLIT_SUM:
        l_i = tl.zeros([BLOCK_M, 8], dtype=tl.float32)
    else:
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0

    diagonal = start_m * BLOCK_M
    hi = tl.minimum(diagonal + BLOCK_M, kv_len) if CAUSAL else kv_len

    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_block = None
        skip = False
        if mask_ptrs is not None:
            valid = (offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n)
            if mask_ptrs.dtype.element_ty == tl.int1:
                # Skip only fully masked tiles. Masked rows in mixed tiles keep the finite bias.
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=valid, other=False)
                if tl.max(mask_block) == 0:
                    skip = True
            else:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=valid, other=-1.0e6)

        if not skip:
            k_mask = offs_n[None, :] < (kv_len - start_n)
            k = tl.load(K_ptrs) if FULL_KV else tl.load(K_ptrs, mask=k_mask, other=0)
            k_scale = tl.load(K_scale_ptr + (start_n // K_SCALE_BLOCK) * stride_ksn)

            qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)

            if CAUSAL:
                if start_n >= diagonal:
                    visible = offs_m[:, None] >= start_n + offs_n[None, :]
                    if not FULL_KV:
                        visible = visible & k_mask
                    qk = tl.where(visible, qk, float("-inf"))
            elif mask_block is not None:
                if mask_block.dtype == tl.int1:
                    qk = qk + tl.where(mask_block, 0, -1.0e6)
                else:
                    qk = qk + mask_block
            elif not FULL_KV:
                qk += tl.where(k_mask, 0, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            alpha = tl.math.exp2(m_i - m_ij)

            # Merge the eight partial sums only after the last KV tile.
            if SPLIT_SUM:
                partial = tl.sum(tl.reshape(p, (BLOCK_M, BLOCK_N // 8, 8)), 1)
                l_i = l_i * alpha[:, None] + partial
            else:
                l_i = l_i * alpha + tl.sum(p, 1)

            acc = acc * alpha[:, None]
            v = (
                tl.load(V_ptrs)
                if FULL_KV
                else tl.load(V_ptrs, mask=offs_n[:, None] < (kv_len - start_n), other=0.0)
            )
            p = p.to(tl.float16)
            acc += tl.dot(p, v, out_dtype=tl.float32)
            m_i = m_ij

        K_ptrs += BLOCK_N * stride_kn
        V_ptrs += BLOCK_N * stride_vn

    return acc, l_i, m_i


@triton.autotune(
    configs=_TILE_CONFIGS,
    key=["qo_len", "kv_len", "H", "HEAD_DIM", "num_kv_groups", "STAGE", "RETURN_LSE", "PACKED_V"],
    prune_configs_by={"early_config_prune": _prune_tile_configs},
    cache_results=True,
)
@triton.heuristics(
    {
        "DENSE_KV": lambda args: args["stride_kn"] == args["stride_vn"] == args["HEAD_DIM"],
        "FULL_KV": lambda args: args["kv_len"] % args["BLOCK_N"] == 0,
    }
)
@triton.jit
def _attn_fwd(
    Q, K, V, Q_scale, K_scale, Out, mask, Lse,
    stride_qz, stride_qh, stride_qn, stride_qd,
    stride_kz, stride_kh, stride_kn, stride_kd,
    stride_vz, stride_vh, stride_vn, stride_vd,
    stride_qsz, stride_qsh, stride_qsn,
    stride_ksz, stride_ksh, stride_ksn,
    stride_oz, stride_oh, stride_on,
    stride_maskz, stride_maskh, stride_maskm, stride_maskn,
    qo_len, kv_len, H: tl.constexpr, num_kv_groups: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr, RETURN_LSE: tl.constexpr, FULL_KV: tl.constexpr,
    Q_SCALE_BLOCK: tl.constexpr, K_SCALE_BLOCK: tl.constexpr,
    DENSE_KV: tl.constexpr,
    PACKED_V: tl.constexpr = False, TRANSPOSED: tl.constexpr = False,
):
    # A short query can make FlagTree shrink BLOCK_M below one KV tile.
    TILE_M: tl.constexpr = max(BLOCK_M, BLOCK_N) if HEAD_DIM == 128 else BLOCK_M
    tl.static_assert(Q_SCALE_BLOCK % TILE_M == 0)
    tl.static_assert(K_SCALE_BLOCK % BLOCK_N == 0)
    tl.static_assert(TILE_M % BLOCK_N == 0)

    transposed: tl.constexpr = (
        TRANSPOSED
        and HEAD_DIM == 128
        and BLOCK_N == K_SCALE_BLOCK
        and FULL_KV
        and mask is None
    )
    tl.static_assert(not PACKED_V or (transposed and STAGE == 1 and DENSE_KV and TILE_M == 128))

    start_m = tl.program_id(0)
    if transposed and STAGE == 3:
        # Pair short and long causal prefixes across adjacent heads.
        last_m = tl.cdiv(qo_len, TILE_M) - 1
        start_m = tl.where(tl.program_id(1) % 2 == 0, start_m, last_m - start_m)

    off_z = tl.program_id(2).to(tl.int64)
    off_h = tl.program_id(1).to(tl.int64)
    kv_head = off_h // num_kv_groups

    offs_m = start_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)

    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + kv_head * stride_kh
    Q_ptrs = q_base + offs_m[:, None] * stride_qn + offs_k[None, :] * stride_qd
    K_ptrs = k_base + offs_n[None, :] * stride_kn + offs_k[:, None] * stride_kd

    q_block = (start_m * TILE_M) // Q_SCALE_BLOCK
    Q_scale_ptr = Q_scale + off_z * stride_qsz + off_h * stride_qsh + q_block * stride_qsn
    K_scale_ptr = K_scale + off_z * stride_ksz + kv_head * stride_ksh

    split_v: tl.constexpr = (
        HEAD_DIM == 128
        and TILE_M == 64
        and BLOCK_N == K_SCALE_BLOCK
        and FULL_KV
        and mask is None
    )
    v_base = V + (off_z * stride_vz + kv_head * stride_vh)
    if PACKED_V:
        V_ptrs = v_base + tl.arange(0, (BLOCK_N // 2) * HEAD_DIM)
    else:
        offs_v = tl.arange(0, HEAD_DIM // 2) if split_v and not transposed else offs_k
        V_ptrs = v_base + offs_n[:, None] * stride_vn + offs_v[None, :] * stride_vd

    O_block_ptr = (
        Out + (off_z * stride_oz + off_h * stride_oh)
        + offs_m[:, None] * stride_on
        + offs_k[None, :]
    )

    if mask is None:
        mask_ptrs = None
    else:
        mask_base = mask + off_z * stride_maskz + off_h * stride_maskh
        mask_ptrs = mask_base + offs_m[:, None] * stride_maskm + offs_n[None, :] * stride_maskn

    split_sum: tl.constexpr = (HEAD_DIM == 64 or HEAD_DIM == 128) and FULL_KV and mask is None

    q = tl.load(Q_ptrs, mask=offs_m[:, None] < qo_len)
    q_scale = tl.load(Q_scale_ptr)

    if transposed:
        acc, l_i, m_i = _attn_fwd_transposed(
            q, q_scale, K_ptrs, K_scale_ptr, V_ptrs,
            HEAD_DIM if DENSE_KV else stride_kn,
            HEAD_DIM if DENSE_KV else stride_vn,
            stride_ksn,
            kv_len, start_m, offs_n, STAGE == 3,
            TILE_M, BLOCK_N, HEAD_DIM, K_SCALE_BLOCK, PACKED_V,
        )
    elif split_v:
        acc, l_i, m_i = _attn_fwd_split_v(
            q, q_scale, K_ptrs, K_scale_ptr, V_ptrs,
            stride_kn, stride_vn, stride_vd, stride_ksn,
            kv_len, start_m, offs_m, offs_n, STAGE == 3,
            TILE_M, BLOCK_N, HEAD_DIM, K_SCALE_BLOCK,
        )
    else:
        acc, l_i, m_i = _attn_fwd_inner(
            q, q_scale, qo_len, kv_len, K_ptrs, K_scale_ptr, V_ptrs,
            stride_kn, stride_vn, stride_ksn,
            start_m, mask_ptrs, stride_maskn,
            TILE_M, HEAD_DIM, BLOCK_N, STAGE == 3, offs_m, offs_n,
            K_SCALE_BLOCK, FULL_KV, split_sum,
        )

    if split_sum:
        l_i = tl.sum(l_i, 1)
    acc = acc / l_i[:, None]
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask=offs_m[:, None] < qo_len)

    if RETURN_LSE:
        lse_ptrs = Lse + (off_z * qo_len * H + off_h * qo_len) + offs_m
        l_i = tl.log2(l_i) + m_i
        tl.store(lse_ptrs, l_i, mask=offs_m < qo_len)


@lru_cache(maxsize=None)
def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _packed_groups(q, k, v, q_scale, k_scale, out, lse, groups, return_lse, capacity):
    # One logical batch contains a KV head and all query heads that share it.
    total = k.shape[0] * k.shape[1]
    nq, nk, dim = q.shape[2], k.shape[2], q.shape[3]
    kv_size = nk * dim
    try:
        packed = torch.empty((capacity, kv_size), device=v.device, dtype=v.dtype)
    except torch.OutOfMemoryError:
        return False

    q = q.view(total, groups, nq, dim)
    k = k.view(total, 1, nk, dim)
    v = v.view(total, 1, nk, dim)
    q_scale = q_scale.view(total, groups, -1)
    k_scale = k_scale.view(total, 1, -1)
    out = out.view_as(q)
    if return_lse:
        lse = lse.view(total, groups, nq)

    # Stream ordering allows each group to reuse the same packed V buffer.
    for first in range(0, total, capacity):
        count = min(total - first, capacity)
        heads = slice(first, first + count)
        _pack_v_kernel[(count * kv_size // _V_PACK_ELEMENTS,)](v[heads], packed, num_warps=4)
        _attn_fwd[(triton.cdiv(nq, _Q_SCALE_BLOCK), groups, count)](
            q[heads], k[heads], packed, q_scale[heads], k_scale[heads],
            out[heads], None, lse[heads] if return_lse else lse,
            *q.stride(), *k.stride(), *v.stride(),
            *q_scale.stride(), *k_scale.stride(), *out.stride()[:3],
            0, 0, 0, 0,
            nq, nk, groups, groups,
            HEAD_DIM=dim, STAGE=1, RETURN_LSE=return_lse,
            Q_SCALE_BLOCK=_Q_SCALE_BLOCK, K_SCALE_BLOCK=_K_SCALE_BLOCK, PACKED_V=True,
        )
    return True


def _scale_view(scale, batch, heads, blocks):
    shape = (batch, heads, blocks)
    if scale.shape == shape:
        return scale
    if scale.numel() != batch * heads * blocks:
        raise ValueError(f"Expected block scales compatible with {shape}, got {tuple(scale.shape)}")
    return scale.view(shape)


def forward(
    q, k, v, q_scale, k_scale,
    tensor_layout="HND", attn_mask=None,
    output_dtype=torch.float16, return_lse=False, maxnreg=None, is_causal=True,
):
    """Run causal self-attention by default. Masks and unequal lengths require is_causal=False."""
    if is_causal and attn_mask is not None:
        raise ValueError("is_causal cannot be combined with attn_mask")
    if maxnreg is not None and maxnreg <= 0:
        raise ValueError("maxnreg must be positive")
    if tensor_layout not in ("HND", "NHD"):
        raise ValueError(f"tensor_layout {tensor_layout} not supported")

    device = q.device
    output_shape = q.shape
    if tensor_layout == "NHD":
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    b, h_qo, qo_len, head_dim = q.shape
    kb, h_kv, kv_len, kv_dim = k.shape
    if kb != b or kv_dim != head_dim or v.shape != k.shape:
        raise ValueError("Q, K and V must agree on batch and head dimension, and K and V must have the same shape")
    if not h_kv or not h_qo or h_qo % h_kv:
        raise ValueError("The number of query heads must be a positive multiple of the number of KV heads")
    if is_causal and qo_len != kv_len:
        raise ValueError("Q and K sequence lengths must be equal for causal attention")

    num_kv_groups = h_qo // h_kv
    q_scale = _scale_view(q_scale, b, h_qo, (qo_len + _Q_SCALE_BLOCK - 1) // _Q_SCALE_BLOCK)
    k_scale = _scale_view(k_scale, b, h_kv, (kv_len + _K_SCALE_BLOCK - 1) // _K_SCALE_BLOCK)

    mask_strides = (0, 0, 0, 0)
    if attn_mask is not None:
        attn_mask = attn_mask.expand(b, h_qo, qo_len, kv_len)
        mask_strides = attn_mask.stride()

    output = torch.empty(output_shape, dtype=output_dtype, device=device)
    out = output.transpose(1, 2) if tensor_layout == "NHD" else output
    if return_lse:
        lse = torch.empty((b, h_qo, qo_len), dtype=torch.float32, device=device)
    else:
        lse = torch.empty(0, dtype=torch.float32, device="cpu")

    # Packing fixes the tile at 128 x 64. Leave small grids free to select 64-row tiles.
    pack_v = (
        tensor_layout == "HND"
        and not is_causal
        and attn_mask is None
        and maxnreg is None
        and head_dim == 128
        and qo_len >= 16 * _Q_SCALE_BLOCK
        and kv_len >= 2 * _K_SCALE_BLOCK
        and kv_len % _K_SCALE_BLOCK == 0
        and q.dtype == k.dtype == torch.int8
        and v.dtype == torch.float16
        and k.stride(2) == head_dim
        and v.is_contiguous()
    )
    if pack_v:
        sms = _num_sms(device)
        pack_v = b * h_qo * ((qo_len + 63) // 64) > sms

        # Split only when the workspace budget yields at least two full groups.
        capacity = _V_ROWS_PER_SM * sms // kv_len
        if pack_v and b * h_kv >= 2 * capacity:
            can_group = (
                capacity > 0
                and q.is_contiguous()
                and k.is_contiguous()
                and q_scale.is_contiguous()
                and k_scale.is_contiguous()
            )
            if can_group and _packed_groups(
                q, k, v, q_scale, k_scale, out, lse, num_kv_groups, return_lse, capacity
            ):
                return output, lse
            pack_v = False

    if pack_v:
        try:
            packed = torch.empty_like(v)
        except torch.OutOfMemoryError:
            pack_v = False
        else:
            _pack_v_kernel[(v.numel() // _V_PACK_ELEMENTS,)](v, packed, num_warps=4)
            v = packed

    def grid(meta):
        return triton.cdiv(qo_len, meta["BLOCK_M"]), h_qo, b

    launch_options = {} if maxnreg is None else {"maxnreg": maxnreg}
    _attn_fwd[grid](
        q, k, v, q_scale, k_scale, out, attn_mask, lse,
        *q.stride(), *k.stride(), *v.stride(),
        *q_scale.stride(), *k_scale.stride(), *out.stride()[:3],
        *mask_strides,
        qo_len, kv_len, h_qo, num_kv_groups,
        HEAD_DIM=head_dim, STAGE=3 if is_causal else 1, RETURN_LSE=return_lse,
        Q_SCALE_BLOCK=_Q_SCALE_BLOCK, K_SCALE_BLOCK=_K_SCALE_BLOCK, PACKED_V=pack_v,
        **launch_options,
    )
    return output, lse
