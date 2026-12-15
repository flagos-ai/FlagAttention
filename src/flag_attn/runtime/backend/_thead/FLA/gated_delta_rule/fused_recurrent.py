# Copyright 2026 FlagOS Contributors

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# Adapted from vLLM
# vllm/third_party/flash_linear_attention/ops/fused_recurrent.py
# for the T-Head backend. Warp32 reductions retain FP32 state arithmetic.
# Value tiling remains fixed at the original BV8. The explicit layout uses
# two independent sixteen-lane reduction groups. Inputs are packed for indexing.

import logging

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from flag_attn.FLA.compat import libentry
from flag_attn.FLA.utils import exp

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,
    T: tl.int64,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * HV + i_hv) * V + o_v
    else:
        p_beta = beta + bos * HV + i_hv

    if not IS_KDA:
        p_g = g + bos * HV + i_hv
    else:
        p_gk = g + (bos * HV + i_hv) * K + o_k

    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok).to(
                tl.int64
            )
            # NULL_BLOCK_ID is 0 in the vLLM state cache.
            if state_idx <= 0:
                for t in range(0, T):
                    tl.store(p_o + t * HV * V, 0, mask=mask_v)
                    if not INPLACE_FINAL_STATE:
                        p_ht = ht + (bos + t) * stride_final_state_token + i_hv * V * K
                        tl.store(p_ht + o_v[:, None] * K + o_k[None, :], 0, mask=mask_h)
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + i_n.to(tl.int64) * stride_init_state_token
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        if not IS_KDA:
            b_g = tl.load(p_g).to(tl.float32)
            b_h *= exp(b_g)
        else:
            b_gk = tl.load(p_gk).to(tl.float32)
            b_h *= exp(b_gk[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            final_state_idx = i_n.to(tl.int64)
            if IS_CONTINUOUS_BATCHING:
                final_state_idx = tl.load(
                    ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok
                ).to(tl.int64)
            if not IS_CONTINUOUS_BATCHING or final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        if not IS_KDA:
            p_g += HV
        else:
            p_gk += HV * K
        p_beta += HV * (V if IS_BETA_HEADWISE else 1)



@gluon.jit(do_not_specialize=["N", "T"])
def fused_recurrent_gated_delta_rule_gluon_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: gl.int64,
    T: gl.int64,
    B: gl.constexpr,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BK: gl.constexpr,
    BV: gl.constexpr,
    stride_init_state_token: gl.constexpr,
    stride_final_state_token: gl.constexpr,
    stride_indices_seq: gl.constexpr,
    stride_indices_tok: gl.constexpr,
    USE_INITIAL_STATE: gl.constexpr,
    INPLACE_FINAL_STATE: gl.constexpr,
    IS_BETA_HEADWISE: gl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: gl.constexpr,
    IS_VARLEN: gl.constexpr,
    IS_CONTINUOUS_BATCHING: gl.constexpr,
    IS_SPEC_DECODING: gl.constexpr,
    IS_KDA: gl.constexpr,
):
    i_k, i_v, i_nh = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            gl.load(cu_seqlens + i_n).to(gl.int64),
            gl.load(cu_seqlens + i_n + 1).to(gl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        return

    rows_per_warp: gl.constexpr = 2
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 4], [rows_per_warp, 32 // rows_per_warp], [1, 1], [1, 0]
    )
    o_k = i_k * BK + gl.arange(0, BK, layout=gl.SliceLayout(0, layout))
    o_v = i_v * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, layout))

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * HV + i_hv) * V + o_v
    else:
        p_beta = beta + bos * HV + i_hv

    if not IS_KDA:
        p_g = g + bos * HV + i_hv
    else:
        p_gk = g + (bos * HV + i_hv) * K + o_k

    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_h = gl.zeros([BV, BK], dtype=gl.float32, layout=layout)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = gl.load(num_accepted_tokens + i_n).to(gl.int64) - 1
            else:
                i_t = 0
            state_idx = gl.load(ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok).to(
                gl.int64
            )
            # NULL_BLOCK_ID is 0 in the vLLM state cache.
            if state_idx <= 0:
                for t in range(0, T):
                    gl.store(p_o + t * HV * V, 0, mask=mask_v)
                    if not INPLACE_FINAL_STATE:
                        p_ht = ht + (bos + t) * stride_final_state_token + i_hv * V * K
                        gl.store(p_ht + o_v[:, None] * K + o_k[None, :], 0, mask=mask_h)
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + i_n.to(gl.int64) * stride_init_state_token
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += gl.load(p_h0, mask=mask_h, other=0).to(gl.float32)

    for i_t in range(0, T):
        b_q = gl.load(p_q, mask=mask_k, other=0).to(gl.float32)
        b_k = gl.load(p_k, mask=mask_k, other=0).to(gl.float32)
        b_v = gl.load(p_v, mask=mask_v, other=0).to(gl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * gl.rsqrt(gl.sum(b_q * b_q) + 1e-6)
            b_k = b_k * gl.rsqrt(gl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        if not IS_KDA:
            b_g = gl.load(p_g).to(gl.float32)
            b_h *= gl.exp(b_g)
        else:
            b_gk = gl.load(p_gk).to(gl.float32)
            b_h *= gl.exp(b_gk[None, :])
        b_v -= gl.sum(b_h * b_k[None, :], 1)
        if IS_BETA_HEADWISE:
            b_beta = gl.load(p_beta, mask=mask_v, other=0).to(gl.float32)
        else:
            b_beta = gl.load(p_beta).to(gl.float32)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = gl.sum(b_h * b_q[None, :], 1)
        gl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            final_state_idx = i_n.to(gl.int64)
            if IS_CONTINUOUS_BATCHING:
                final_state_idx = gl.load(
                    ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok
                ).to(gl.int64)
            if not IS_CONTINUOUS_BATCHING or final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                gl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            gl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        if not IS_KDA:
            p_g += HV
        else:
            p_gk += HV * K
        p_beta += HV * (V if IS_BETA_HEADWISE else 1)

def _contiguous(x: torch.Tensor | None) -> torch.Tensor | None:
    if x is None or x.is_contiguous():
        return x
    return x.contiguous()


def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("THEAD FUSED RECURRENT GATED DELTA RULE FWD")
    q = _contiguous(q)
    k = _contiguous(k)
    v = _contiguous(v)
    g = _contiguous(g)
    beta = _contiguous(beta)
    cu_seqlens = _contiguous(cu_seqlens)
    num_accepted_tokens = _contiguous(num_accepted_tokens)

    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 8)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"
    num_stages = 3
    num_warps = 1

    o = q.new_empty(NK, *v.shape)
    if inplace_final_state:
        final_state = initial_state
    else:
        # Fixed-length inputs contain B*T tokens; packed inputs store their
        # total token count in T. The kernel writes one state per token.
        total_tokens = B * T
        final_state = q.new_empty(total_tokens, HV, V, K, dtype=initial_state.dtype)

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 0
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    # The same blocked layout uses BK masks for arbitrary key dimensions
    # and retains FP32 accumulation for all supported state storage dtypes.
    explicit_layout = True
    kernel = (
        fused_recurrent_gated_delta_rule_gluon_fwd_kernel
        if explicit_layout else fused_recurrent_gated_delta_rule_fwd_kernel
    )
    if explicit_layout:
        num_warps = 1
    kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        INPLACE_FINAL_STATE=inplace_final_state,
        IS_KDA=False,
        USE_INITIAL_STATE=initial_state is not None,
        IS_VARLEN=cu_seqlens is not None,
        IS_CONTINUOUS_BATCHING=ssm_state_indices is not None,
        IS_SPEC_DECODING=num_accepted_tokens is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    o = o.squeeze(0)
    return o, final_state
