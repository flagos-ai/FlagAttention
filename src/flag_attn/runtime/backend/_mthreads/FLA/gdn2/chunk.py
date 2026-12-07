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


from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..index import prepare_chunk_indices, prepare_chunk_offsets

RCP_LN2 = 1.4426950408889634


@triton.jit
def exp2(x):
    return tl.math.exp2(x.to(tl.float32))


@triton.jit
def softplus(x):
    return tl.maximum(x, 0.0) + libdevice.log1p(tl.exp(-tl.abs(x)))


@lru_cache(maxsize=None)
def _supports_backend_opt(target):
    make_backend = getattr(triton.compiler, "make_backend", None)
    if target is None or make_backend is None:
        return False
    return "enable_backend_opt" in vars(make_backend(target).parse_options({}))


def _has_full_chunks(args):
    return args["cu_seqlens"] is None and args["T"] % args["BT"] == 0


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "FULL_CHUNKS": _has_full_chunks,
        "STORE_QG": lambda args: args["qg"] is not None,
        "STORE_KG": lambda args: args["kg"] is not None,
        "USE_GATE_IN_KERNEL": lambda args: args["A_log"] is not None,
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
        "HAS_DT_BIAS": lambda args: args["dt_bias"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gdn2_fwd_intra_infer_kernel(
    q,
    k,
    v,
    g,
    b,
    write_w_gate,
    w_wy,
    u_wy,
    qg,
    kg,
    Aqk,
    Akk,
    g_out,
    A_log,
    dt_bias,
    lower_bound,
    scale: float,
    g_scale: float,
    l2norm_eps: float,
    use_qk_l2norm: tl.constexpr,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    FULL_CHUNKS: tl.constexpr,
    STORE_QG: tl.constexpr,
    STORE_KG: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // H
    i_h = i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos = i_b * T
        eos = i_b * T + T

    if IS_VARLEN and i_t * BT >= T:
        return

    q += (bos * H + i_h).to(tl.int64) * K
    k += (bos * H + i_h).to(tl.int64) * K
    g += (bos * H + i_h).to(tl.int64) * K
    b += (bos * H + i_h).to(tl.int64) * K
    g_out += (bos * H + i_h).to(tl.int64) * K
    v += (bos * H + i_h).to(tl.int64) * V
    write_w_gate += (bos * H + i_h).to(tl.int64) * V
    Aqk += (bos * H + i_h).to(tl.int64) * BT
    if Akk is not None:
        Akk += (bos * H + i_h).to(tl.int64) * BT
    w_wy += (bos * H + i_h).to(tl.int64) * K
    u_wy += (bos * H + i_h).to(tl.int64) * V

    if STORE_QG:
        qg += (bos * H + i_h).to(tl.int64) * K
    if STORE_KG:
        kg += (bos * H + i_h).to(tl.int64) * K

    o_i = tl.arange(0, BT)
    o_c = i_t * BT + o_i
    m_c = FULL_CHUNKS | (o_c < T)
    TIME_CHECK: tl.constexpr = () if FULL_CHUNKS else (0,)
    KEY_CHECK: tl.constexpr = () if FULL_CHUNKS and K % BK == 0 else (0, 1)
    VALUE_CHECK: tl.constexpr = () if FULL_CHUNKS and V % BV == 0 else (0, 1)

    if use_qk_l2norm:
        b_q_ss = tl.zeros([BT], dtype=tl.float32)
        b_k_ss = tl.zeros([BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_q = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
            p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
            b_q_blk = tl.load(p_q, boundary_check=KEY_CHECK).to(tl.float32)
            b_k_blk = tl.load(p_k, boundary_check=KEY_CHECK).to(tl.float32)
            b_q_ss += tl.sum(b_q_blk * b_q_blk, 1)
            b_k_ss += tl.sum(b_k_blk * b_k_blk, 1)
        b_q_rstd = 1.0 / tl.sqrt(b_q_ss + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(b_k_ss + l2norm_eps)
    else:
        b_q_rstd = tl.full([BT], 1.0, dtype=tl.float32)
        b_k_rstd = tl.full([BT], 1.0, dtype=tl.float32)

    b_Aqk = tl.zeros([BT, BT], dtype=tl.float32)
    b_Akk = tl.zeros([BT, BT], dtype=tl.float32)

    if USE_GATE_IN_KERNEL:
        # exp(A_log) in base 2: exp(A_log) = exp2(A_log / ln(2))
        b_A = exp2(tl.load(A_log + i_h).to(tl.float32) * g_scale)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_g = tl.make_block_ptr(g, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_b = tl.make_block_ptr(b, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))

        b_q_blk = tl.load(p_q, boundary_check=KEY_CHECK).to(tl.float32) * b_q_rstd[:, None]
        b_k_blk = tl.load(p_k, boundary_check=KEY_CHECK).to(tl.float32) * b_k_rstd[:, None]
        b_g_blk = tl.load(p_g, boundary_check=KEY_CHECK).to(tl.float32)
        b_erase_blk = tl.load(p_b, boundary_check=KEY_CHECK).to(tl.float32)

        if USE_GATE_IN_KERNEL:
            if HAS_DT_BIAS:
                p_dt = tl.make_block_ptr(dt_bias + i_h * K, (K,), (1,), (i_k * BK,), (BK,), (0,))
                b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
                b_g_blk += b_bias[None, :]
            if USE_LOWER_BOUND:
                b_g_blk = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g_blk)
            else:
                b_g_blk = -b_A * softplus(b_g_blk) * g_scale
        else:
            b_g_blk *= g_scale

        b_g_blk = tl.cumsum(b_g_blk, axis=0)
        p_g_out = tl.make_block_ptr(g_out, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        tl.store(p_g_out, b_g_blk.to(g_out.dtype.element_ty), boundary_check=KEY_CHECK)

        b_gq = tl.where(m_c[:, None], exp2(b_g_blk), 0.0)
        b_gk = tl.where(m_c[:, None], exp2(-b_g_blk), 0.0)

        b_kgt = tl.trans(b_k_blk * b_gk)
        b_Aqk += tl.dot(b_q_blk * b_gq, b_kgt)
        # Apply the per-key erase gate before reducing over K.
        b_Akk += tl.dot(b_k_blk * b_erase_blk * b_gq, b_kgt)

    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk, 0.0)

    p_Aqk = tl.make_block_ptr(Aqk, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), boundary_check=TIME_CHECK)

    # The strictly lower triangular 16x16 matrix has L**16 = 0.
    b_L = b_Akk.to(tl.float16)
    b_Ai = m_I.to(tl.float16) - b_L
    b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float16)
    b_Ai += tl.dot(b_Ai, b_L2, out_dtype=tl.float16)
    b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float16)
    b_Ai += tl.dot(b_Ai, b_L4, out_dtype=tl.float16)
    b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float16)
    b_Ai += tl.dot(b_Ai, b_L8, out_dtype=tl.float16)

    if Akk is not None:
        p_Akk = tl.make_block_ptr(Akk, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
        tl.store(p_Akk, b_Ai.to(Akk.dtype.element_ty), boundary_check=TIME_CHECK)

    # Apply the inverse to the gated values.
    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_write = tl.make_block_ptr(write_w_gate, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_u = tl.make_block_ptr(u_wy, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v_blk = tl.load(p_v, boundary_check=VALUE_CHECK)
        b_write_blk = tl.load(p_write, boundary_check=VALUE_CHECK).to(tl.float32)
        b_v_write = (b_v_blk.to(tl.float32) * b_write_blk).to(b_v_blk.dtype)
        b_u_blk = tl.dot(b_Ai.to(b_v_write.dtype), b_v_write)
        tl.store(p_u, b_u_blk.to(u_wy.dtype.element_ty), boundary_check=VALUE_CHECK)

    # Form the gated queries and keys, then apply the inverse to the erase term.
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_b = tl.make_block_ptr(b, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_gk = tl.make_block_ptr(g_out, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))

        b_k_blk = tl.load(p_k, boundary_check=KEY_CHECK).to(tl.float32) * b_k_rstd[:, None]
        b_erase_blk = tl.load(p_b, boundary_check=KEY_CHECK).to(tl.float32)
        b_gk_blk = tl.load(p_gk, boundary_check=KEY_CHECK).to(tl.float32)
        b_k_erase = b_k_blk * b_erase_blk * exp2(b_gk_blk)

        if STORE_QG:
            p_q = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
            p_qg = tl.make_block_ptr(qg, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
            b_q_blk = tl.load(p_q, boundary_check=KEY_CHECK).to(tl.float32) * b_q_rstd[:, None]
            b_qg_val = b_q_blk * exp2(b_gk_blk)
            tl.store(p_qg, b_qg_val.to(qg.dtype.element_ty), boundary_check=KEY_CHECK)

        if STORE_KG:
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            last_idx = tl.minimum(i_t * BT + BT, T) - 1
            b_gn = tl.load(g_out + last_idx * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_kg_val = b_k_blk * tl.where(m_c[:, None], exp2(b_gn[None, :] - b_gk_blk), 0.0)
            p_kg = tl.make_block_ptr(kg, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
            tl.store(p_kg, b_kg_val.to(kg.dtype.element_ty), boundary_check=KEY_CHECK)

        p_w = tl.make_block_ptr(w_wy, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_w_blk = tl.dot(b_Ai.to(b_k_erase.dtype), b_k_erase)
        tl.store(p_w, b_w_blk.to(w_wy.dtype.element_ty), boundary_check=KEY_CHECK)


def chunk_gdn2_fwd_intra_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
    return_inverse: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
]:
    """Fused intra-chunk GDN-2 inference preprocessing for BT=16.

    Returns (w_wy, u_wy, qg, kg, Aqk, Akk_inv, g_cumsum_base2).
    Akk_inv is None when return_inverse is false.
    """
    B, T_len, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size

    if BT != 16:
        raise ValueError(f"Flash-style GDN-2 fused inference requires chunk_size=16, got {BT}.")

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
    grid = (NT, B * H)

    g_out = torch.empty(B, T_len, H, K, device=q.device, dtype=torch.float32)
    w_wy = torch.empty(B, T_len, H, K, device=q.device, dtype=q.dtype)
    u_wy = torch.empty(B, T_len, H, V, device=q.device, dtype=v.dtype)
    qg = torch.empty(B, T_len, H, K, device=q.device, dtype=q.dtype)
    kg = torch.empty(B, T_len, H, K, device=q.device, dtype=k.dtype)
    Aqk = torch.empty(B, T_len, H, BT, device=q.device, dtype=q.dtype)
    Akk = torch.empty_like(Aqk) if return_inverse else None

    wide_value = V >= 256
    _chunk_gdn2_fwd_intra_infer_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        write_w_gate=w_gate,
        w_wy=w_wy,
        u_wy=u_wy,
        qg=qg,
        kg=kg,
        Aqk=Aqk,
        Akk=Akk,
        g_out=g_out,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        scale=scale,
        g_scale=RCP_LN2,
        l2norm_eps=1e-12,
        use_qk_l2norm=use_qk_l2norm,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T_len,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=16,
        BV=128 if wide_value else 64,
        num_warps=4 if wide_value else 2,
        num_stages=1,
    )
    return w_wy, u_wy, qg, kg, Aqk, Akk, g_out


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "STORE_H": lambda args: args["h"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "FULL_CHUNKS": _has_full_chunks,
    }
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gdn2_fwd_h_o_infer_kernel(
    kg,
    w_wy,
    u_wy,
    gk,
    qg,
    Aqk,
    o,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    scale: float,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    FULL_CHUNKS: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STORE_H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)

    if IS_VARLEN:
        i_n = i_nh // H
        i_h = i_nh % H
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        i_n = i_nh // H
        i_h = i_nh % H
        bos = i_n * T
        eos = i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    kg += (bos * H + i_h).to(tl.int64) * K
    w_wy += (bos * H + i_h).to(tl.int64) * K
    u_wy += (bos * H + i_h).to(tl.int64) * V
    gk += (bos * H + i_h).to(tl.int64) * K
    qg += (bos * H + i_h).to(tl.int64) * K
    Aqk += (bos * H + i_h).to(tl.int64) * BT
    o += (bos * H + i_h).to(tl.int64) * V

    # Each value tile holds the entire key axis for the state recurrence.
    BK: tl.constexpr = max(16, triton.next_power_of_2(K))
    keys = tl.arange(0, BK)
    values = i_v * BV + tl.arange(0, BV)
    rows = tl.arange(0, BT)
    state_mask = (keys[:, None] < K) & (values[None, :] < V)
    if STATE_V_FIRST:
        state_offsets = keys[:, None] + values[None, :] * K
    else:
        state_offsets = keys[:, None] * V + values[None, :]
    state_base = i_nh.to(tl.int64) * K * V + state_offsets
    if USE_INITIAL_STATE:
        state = tl.load(h0 + state_base, mask=state_mask, other=0).to(tl.float32)
    else:
        state = tl.full((BK, BV), 0, tl.float32)
    if STORE_H:
        h += (boh.to(tl.int64) * H + i_h) * K * V

    for i_t in range(NT):
        if STORE_H:
            tl.store(h + i_t.to(tl.int64) * H * K * V + state_offsets, state, mask=state_mask)
        tokens = i_t * BT + rows
        key_offsets = tokens[:, None].to(tl.int64) * H * K + keys[None, :]
        value_offsets = tokens[:, None].to(tl.int64) * H * V + values[None, :]
        valid = FULL_CHUNKS | (tokens[:, None] < T)
        key_mask = valid & (keys[None, :] < K)
        value_mask = valid & (values[None, :] < V)

        erase = tl.load(w_wy + key_offsets, mask=key_mask, other=0)
        query = tl.load(qg + key_offsets, mask=key_mask, other=0)
        key = tl.load(kg + key_offsets, mask=key_mask, other=0)
        u = tl.load(u_wy + value_offsets, mask=value_mask, other=0)
        score_offsets = tokens[:, None].to(tl.int64) * H * BT + rows[None, :]
        scores = tl.load(Aqk + score_offsets, mask=valid, other=0)
        last = (i_t + 1) * BT - 1
        if not FULL_CHUNKS:
            last = tl.minimum(last, T - 1)
        decay = exp2(tl.load(gk + last.to(tl.int64) * H * K + keys, mask=keys < K, other=0))
        delta = u - tl.dot(erase, state.to(erase.dtype))
        output = scale * tl.dot(query, state.to(query.dtype)) + tl.dot(scores.to(tl.float32), delta)
        tl.store(o + value_offsets, output, mask=value_mask)
        state = state * decay[:, None] + tl.dot(tl.trans(key), delta.to(key.dtype))

    if STORE_FINAL_STATE:
        tl.store(ht + state_base, state, mask=state_mask)


def chunk_gdn2_fwd_h_o_infer(
    kg: torch.Tensor,
    w_wy: torch.Tensor,
    u_wy: torch.Tensor,
    gk: torch.Tensor,
    qg: torch.Tensor,
    Aqk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Fused GDN-2 state propagation + output for BT=16 inference."""
    B, T, H, K = kg.shape
    V = u_wy.shape[-1]
    BT = chunk_size

    if BT != 16:
        raise ValueError(f"Flash-style GDN-2 fused inference requires chunk_size=16, got {BT}.")

    if cu_seqlens is None:
        N = B
        NT = triton.cdiv(T, BT)
        chunk_offsets = None
    else:
        N = len(cu_seqlens) - 1
        NT = len(chunk_indices) if chunk_indices is not None else None
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
        if NT is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
            NT = len(chunk_indices)

    final_state = None
    if output_final_state:
        if state_v_first:
            final_state = kg.new_empty(N, H, V, K, dtype=torch.float32)
        else:
            final_state = kg.new_empty(N, H, K, V, dtype=torch.float32)

    h = None
    if return_intermediate_states:
        if state_v_first:
            h = kg.new_empty(N, NT, H, V, K, dtype=torch.bfloat16)
        else:
            h = kg.new_empty(N, NT, H, K, V, dtype=torch.bfloat16)

    o = torch.empty(B, T, H, V, device=kg.device, dtype=u_wy.dtype)

    # Use the wider tile for aligned 256-key states. Transposed layouts
    # and history stores need the smaller shared-memory footprint.
    wide_state = K == 256 and V % 128 == 0 and not state_v_first and not return_intermediate_states
    block_v = 128 if wide_state else 64
    grid = (triton.cdiv(V, block_v), N * H)
    driver = getattr(triton.runtime.driver, "active", None)
    get_target = getattr(driver, "get_current_target", None)
    target = get_target() if get_target is not None else None
    backend_options = {"enable_backend_opt": K <= 128} if _supports_backend_opt(target) else {}

    _chunk_gdn2_fwd_h_o_infer_kernel[grid](
        kg=kg,
        w_wy=w_wy,
        u_wy=u_wy,
        gk=gk,
        qg=qg,
        Aqk=Aqk,
        o=o,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        BV=block_v,
        num_warps=8 if wide_state else 4,
        num_stages=1 if K <= 128 else 3,
        **backend_options,
    )

    if return_intermediate_states:
        return o, final_state, h
    return o, final_state


def chunk_gdn2_fwd_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    chunk_size: int = 16,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    cp_context: "None" = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Run fused 16-token GDN2 prefill with post-activation erase and write gates."""
    if cp_context is not None:
        raise NotImplementedError("chunk_gdn2_fwd_infer currently does not support context parallelism.")
    if chunk_size != 16:
        raise ValueError(f"Flash-style GDN-2 fused inference requires chunk_size=16, got {chunk_size}.")
    if q.shape != k.shape or q.shape != g.shape or q.shape != b.shape:
        raise ValueError(
            f"q, k, g, b must all have shape [B,T,H,K]; got "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, g={tuple(g.shape)}, b={tuple(b.shape)}."
        )
    if v.shape != w.shape:
        raise ValueError(f"v and w must both have shape [B,T,H,V]; got v={tuple(v.shape)}, w={tuple(w.shape)}.")
    if q.shape[:3] != v.shape[:3]:
        raise ValueError(f"q/k/g/b and v/w must match on [B,T,H]; got q={tuple(q.shape)}, v={tuple(v.shape)}.")
    if q.shape[-1] > 256:
        raise ValueError(f"GDN-2 fused inference supports K <= 256, got K={q.shape[-1]}.")
    if initial_state is not None and initial_state.dtype != torch.float32:
        raise ValueError("initial_state must be float32.")
    if use_gate_in_kernel and A_log is None:
        raise ValueError("A_log must be provided when use_gate_in_kernel=True.")
    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError("lower_bound must be set when safe_gate=True and use_gate_in_kernel=True.")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"lower_bound must be in [-5, 0), got {lower_bound}.")

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

    w_wy, u_wy, qg, kg, Aqk, _Akk, g_cumsum = chunk_gdn2_fwd_intra_infer(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w_gate=w,
        scale=scale,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        lower_bound=lower_bound if use_gate_in_kernel else None,
        A_log=A_log if use_gate_in_kernel else None,
        dt_bias=dt_bias if use_gate_in_kernel else None,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        return_inverse=False,
    )

    return chunk_gdn2_fwd_h_o_infer(
        kg=kg,
        w_wy=w_wy,
        u_wy=u_wy,
        gk=g_cumsum,
        qg=qg,
        Aqk=Aqk,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )


def chunk_gdn2(
    q,
    k,
    v,
    g,
    b,
    w,
    *,
    A_log=None,
    dt_bias=None,
    scale=None,
    initial_state=None,
    output_final_state=False,
    state_v_first=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    safe_gate=False,
    lower_bound=None,
    chunk_size=16,
    return_intermediate_states=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    chunk_indices=None,
):
    return chunk_gdn2_fwd_infer(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        chunk_size=chunk_size,
        return_intermediate_states=return_intermediate_states,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_indices=chunk_indices,
    )
