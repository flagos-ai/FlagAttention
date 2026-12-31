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

"""Chunked Preconditioned KDA forward, backward, and public autograd API."""

from __future__ import annotations

import os

import torch

from flag_attn.utils import input_guard

from ._atk import chunk_atk_bwd, chunk_atk_fwd, chunk_atk_fwd_states, recompute_atk_fwd
from ._common import (
    RCP_LN2,
    _default_solve_tril_precision,
    chunk_gate_cumsum_bwd,
    chunk_gate_cumsum_fwd,
    chunk_gated_delta_rule_bwd_dhu,
    chunk_gated_delta_rule_fwd_h,
    chunk_gla_fwd_o_gk,
    l2norm_bwd,
    l2norm_fwd,
)
from ._fused_atk_diag import chunk_precond_kda_fwd_diag_inv_sub
from ._fused_atk_intra import chunk_precond_kda_fwd_atk_intra_wy_fused
from .chunk_bwd import chunk_precond_kda_bwd_dAv, chunk_precond_kda_bwd_wy_dqkg
from .chunk_intra import (
    chunk_precond_kda_bwd_intra,
    chunk_precond_kda_fwd_intra,
    chunk_precond_kda_fwd_kernel_inter_solve_fused,
)
from .wy_fast import recompute_w_u_fwd


def _select_fwd_mode(B: int, T: int, H: int, K: int, safe_gate: bool) -> str:
    """Select optimal forward path per hardware backend.

    - `fused`: monolithic ATK_out + Intra + doubling + (WY if K<=64)
      (BI-V150: 1.068-1.708x across 5/5 shapes; 810E small launch-bound: 1.417x)
    - `subchunk`: ATK(BK=64) + zero-spill diag_inv_sub + pre-inverted inter_solve + WY
      (810E large shapes: 1.035-1.061x vs unfused, 1.81-2.29x vs fused v4, 0 spills)
    - `unfused`: upstream reference path
    """
    env_mode = os.environ.get("FLAG_ATTN_PRECOND_KDA_MODE")
    if env_mode:
        return env_mode
    if os.environ.get("FLAG_ATTN_PRECOND_KDA_FUSED") == "0":
        return "unfused"
    if os.environ.get("FLAG_ATTN_PRECOND_KDA_FUSED") == "1":
        return "fused"
    try:
        from flag_attn.runtime import device as _fa_device

        vendor = _fa_device.vendor_name
    except Exception:
        vendor = ""
    if vendor == "iluvatar":
        return "fused"
    if vendor == "ascend":
        return "unfused"
    if vendor == "thead":
        if safe_gate:
            return "unfused"
        num_chunks = (T + 63) // 64
        # Small launch-bound shapes win from eliminating 3 kernel launches
        if K <= 64 and B * num_chunks * H <= 256:
            return "fused"
        return "subchunk"
    if vendor == "nvidia":
        if safe_gate:
            return "unfused"
        num_chunks = (T + 63) // 64
        # Small K<=64 launch-bound grids win with fused (1.74x); large grids avoid spill with subchunk (1.16x vs 1.03x)
        if K <= 64 and B * num_chunks * H <= 512:
            return "fused"
        return "subchunk"
    return "fused" if K <= 64 else "subchunk"


def chunk_precond_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    g_atk: torch.Tensor,
    beta_atk: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    initial_A_state: torch.Tensor | None,
    output_final_state: bool,
    chunk_size: int = 64,
    cu_seqlens: torch.LongTensor | None = None,
    cp_context=None,
    chunk_indices: torch.LongTensor | None = None,
    solve_tril_precision: str | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    x: float = 1.5,
    eps: float = 1e-6,
    log_atk_scale: torch.Tensor | None = None,
    transpose_state_layout: bool = False,
    store_akk: bool = True,
):
    del cp_context
    mode = (
        _select_fwd_mode(k.shape[0], k.shape[1], k.shape[2], k.shape[-1], safe_gate)
        if chunk_size == 64
        else "unfused"
    )

    if mode == "fused":
        H = k.shape[2]
        if log_atk_scale is None:
            log_atk_scale = torch.full((H,), -0.2, device=k.device, dtype=torch.float32)
        # Stage 1+2 (fused): ATK prefix states only (no k_precond HBM allocation/write)
        ac, at = chunk_atk_fwd_states(
            k=k,
            beta=beta_atk,
            log_g=g_atk,
            chunk_size=chunk_size,
            initial_A_state=initial_A_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )
        fuse_wy = os.environ.get("FLAG_ATTN_PRECOND_KDA_FUSE_WY", "auto")
        use_fused_wy = (k.shape[-1] <= 64) if fuse_wy == "auto" else (fuse_wy != "0")
        w, u, kg, Aqk, Akk = chunk_precond_kda_fwd_atk_intra_wy_fused(
            q=q,
            k=k,
            v=v,
            gk=g,
            g_atk=g_atk,
            beta_atk=beta_atk,
            beta=beta,
            ac=ac,
            initial_A_state=initial_A_state,
            log_atk_scale=log_atk_scale,
            x=x,
            eps=eps,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            solve_tril_precision=solve_tril_precision,
            store_akk=store_akk or (not use_fused_wy),
            fused_wy=use_fused_wy,
        )
        if not use_fused_wy:
            w, u, _, _ = recompute_w_u_fwd(
                k=k,
                k_precond=None,
                v=v,
                beta=beta,
                A=Akk,
                gk=g,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                output_qg=False,
                output_kg=False,
            )
    elif mode == "subchunk":
        # Zero-spill path: ATK(BK=64) + diag_inv_sub (nw=1, 0 spills) + pre-inverted inter_solve + WY
        k_precond, at = chunk_atk_fwd(
            k=k,
            beta=beta_atk,
            log_g=g_atk,
            chunk_size=chunk_size,
            initial_A_state=initial_A_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            x=x,
            eps=eps,
            log_atk_scale=log_atk_scale,
        )
        B, T, H, K = k.shape
        BT = chunk_size
        BC = 16
        prec = solve_tril_precision or _default_solve_tril_precision(k.device.index)
        if chunk_indices is None and cu_seqlens is not None:
            from ._common import prepare_chunk_indices

            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        import triton

        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        Aqk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)
        Akk = torch.zeros(B, T, H, BT, device=k.device, dtype=k.dtype)
        Akk_diag = torch.empty(B, T, H, BC, device=k.device, dtype=torch.float32)
        if NT > 0:
            chunk_precond_kda_fwd_diag_inv_sub(
                q=q,
                k=k,
                k_precond=k_precond,
                gk=g,
                beta=beta,
                Aqk=Aqk,
                Akk_diag=Akk_diag,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_size=BT,
                sub_chunk_size=BC,
                chunk_indices=chunk_indices,
                solve_tril_precision=prec,
            )
            chunk_precond_kda_fwd_kernel_inter_solve_fused[(NT, B * H)](
                q=q,
                k=k,
                k_precond=k_precond,
                g=g,
                beta=beta,
                Aqk=Aqk,
                Akk_diag=Akk_diag,
                Akk=Akk,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                H=H,
                K=K,
                BT=BT,
                BC=BC,
                SOLVE_TRIL_DOT_PRECISION=prec,
                USE_SAFE_GATE=True,
            )
        w, u, _, kg = recompute_w_u_fwd(
            k=k,
            k_precond=k_precond,
            v=v,
            beta=beta,
            A=Akk,
            gk=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    else:
        # Stage 1 (internal): ATK preconditioning with symmetric fast squash
        k_precond, at = chunk_atk_fwd(
            k=k,
            beta=beta_atk,
            log_g=g_atk,
            chunk_size=chunk_size,
            initial_A_state=initial_A_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            x=x,
            eps=eps,
            log_atk_scale=log_atk_scale,
        )

        # Stage 2: Asymmetric intra-chunk KKT/solve_tril/WY
        w, u, kg, Aqk, Akk = chunk_precond_kda_fwd_intra(
            q=q,
            k=k,
            k_precond=k_precond,
            v=v,
            gk=g,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            solve_tril_precision=solve_tril_precision,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
        )

    # Stage 3: Inter-chunk hidden state update (uses gated k_precond)
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        state_v_first=transpose_state_layout,
    )

    # Stage 4: Output computation
    o = chunk_gla_fwd_o_gk(
        q=q,
        v=v_new,
        g=g,
        A=Aqk,
        h=h,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        state_v_first=transpose_state_layout,
    )

    return o, Aqk, Akk, final_state, at, w, u, kg, v_new, h


def chunk_precond_kda_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    g_atk: torch.Tensor,
    beta_atk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    initial_A_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None = None,
    cp_context=None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    x: float = 1.5,
    eps: float = 1e-6,
    log_atk_scale: torch.Tensor | None = None,
    transpose_state_layout: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    w: torch.Tensor | None = None,
    u: torch.Tensor | None = None,
    kg: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
    dat: torch.Tensor | None = None,
):
    del cp_context
    k_precond, ac, a_atk, sa_atk = recompute_atk_fwd(
        k=k,
        beta=beta_atk,
        log_g=g_atk,
        chunk_size=chunk_size,
        initial_A_state=initial_A_state,
        cu_seqlens=cu_seqlens,
        x=x,
        eps=eps,
        log_atk_scale=log_atk_scale,
    )

    if not disable_recompute:
        w, u, qg, kg = recompute_w_u_fwd(
            k=k,
            k_precond=k_precond,
            v=v,
            beta=beta,
            A=Akk,
            gk=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            q=q,
            output_qg=True,
            output_kg=True,
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=kg,
            w=w,
            u=u,
            gk=g,
            initial_state=initial_state,
            output_final_state=False,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            state_v_first=transpose_state_layout,
        )
    else:
        _, _, qg, _ = recompute_w_u_fwd(
            k=k,
            k_precond=k_precond,
            v=v,
            beta=beta,
            A=Akk,
            gk=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            q=q,
            output_qg=True,
            output_kg=False,
        )

    BT = chunk_size
    dAqk, dv = chunk_precond_kda_bwd_dAv(
        q=q,
        k=k,
        v=v_new,
        do=do,
        A=Aqk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        chunk_indices=chunk_indices,
    )

    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q=qg,
        k=kg,
        w=w,
        gk=g,
        h0=initial_state,
        dht=dht,
        do=do,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        chunk_indices=chunk_indices,
        state_v_first=transpose_state_layout,
    )

    dq, dk, dkg, dv, dbeta, dg, dAkk = chunk_precond_kda_bwd_wy_dqkg(
        q=q,
        k=k,
        k_precond=k_precond,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=Akk,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        chunk_indices=chunk_indices,
        transpose_state_layout=transpose_state_layout,
    )

    dq2, dk_intra, dk_precond2, dbeta2, dg3 = chunk_precond_kda_bwd_intra(
        q=q,
        k=k,
        k_precond=k_precond,
        g=g,
        beta=beta,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dk=dk,
        dk_precond=dkg,
        db=dbeta,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=BT,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
    )

    dk_atk, dbeta_atk_grad, dg_atk, d_log_atk_scale, dh0_atk = chunk_atk_bwd(
        k=k,
        g_raw=g_atk,
        beta=beta_atk,
        ac=ac,
        a=a_atk,
        sa=sa_atk,
        dk_precond=dk_precond2,
        chunk_size=BT,
        initial_A_state=initial_A_state,
        cu_seqlens=cu_seqlens,
        x=x,
        eps=eps,
        log_atk_scale=log_atk_scale,
        dat=dat,
    )

    return dq2, dk_intra + dk_atk, dv, dg3, dg_atk, dbeta_atk_grad, dbeta2, d_log_atk_scale, dh0, dh0_atk


class ChunkPrecondKDAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        g_atk: torch.Tensor,
        beta_atk: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None,
        initial_A_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        safe_gate: bool = False,
        cp_context=None,
        transpose_state_layout: bool = False,
        x: float = 1.5,
        eps: float = 1e-6,
        log_atk_scale: torch.Tensor | None = None,
        lower_bound: float | None = None,
        solve_tril_precision: str | None = None,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
    ):
        del cu_seqlens_cpu
        chunk_size = 64

        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        g_org = g
        g = chunk_gate_cumsum_fwd(
            g=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            use_gate=use_gate_in_kernel,
        )

        store_akk = (not return_intermediate_states) and any(
            isinstance(t, torch.Tensor) and t.requires_grad
            for t in (q, k, v, g_org, g_atk, beta_atk, beta, initial_state, initial_A_state, A_log, dt_bias, log_atk_scale)
        )
        o, Aqk, Akk, final_state, at, w, u, kg, v_new, h = chunk_precond_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            g_atk=g_atk,
            beta_atk=beta_atk,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            initial_A_state=initial_A_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            cp_context=cp_context,
            chunk_indices=chunk_indices,
            solve_tril_precision=solve_tril_precision,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            x=x,
            eps=eps,
            log_atk_scale=log_atk_scale,
            transpose_state_layout=transpose_state_layout,
            store_akk=store_akk,
        )

        if return_intermediate_states:
            assert torch.is_inference_mode_enabled(), "return_intermediate_states is only allowed in inference mode"
            assert disable_recompute is False, "return_intermediate_states must be used with disable_recompute=False"
            return o.to(q.dtype), final_state, at, h

        if use_gate_in_kernel:
            g = None
        if not disable_recompute:
            w, u, kg, v_new, h = None, None, None, None, None

        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            g_org,
            g_atk,
            beta_atk,
            beta,
            Aqk,
            Akk,
            initial_state,
            A_log,
            dt_bias,
            log_atk_scale,
            cu_seqlens,
            chunk_indices,
            w,
            u,
            kg,
            v_new,
            h,
        )
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.safe_gate = safe_gate
        ctx.chunk_size = chunk_size
        ctx.initial_A_state = initial_A_state
        ctx.cp_context = cp_context
        ctx.transpose_state_layout = transpose_state_layout
        ctx.x = x
        ctx.eps = eps
        ctx.lower_bound = lower_bound
        ctx.disable_recompute = disable_recompute

        return o.to(q.dtype), final_state, at

    @staticmethod
    @input_guard
    def backward(ctx, do, dht, dat):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            g_org,
            g_atk,
            beta_atk,
            beta,
            Aqk,
            Akk,
            initial_state,
            A_log,
            dt_bias,
            log_atk_scale,
            cu_seqlens,
            chunk_indices,
            w,
            u,
            kg,
            v_new,
            h,
        ) = ctx.saved_tensors

        if ctx.use_gate_in_kernel:
            g = chunk_gate_cumsum_fwd(
                g=g_org,
                A_log=A_log,
                dt_bias=dt_bias,
                chunk_size=ctx.chunk_size,
                scale=RCP_LN2,
                lower_bound=ctx.lower_bound,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                use_gate=True,
            )

        dq, dk, dv, dg, dg_atk, dbeta_atk, dbeta, d_log_atk_scale, dh0, dh0_atk = chunk_precond_kda_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            g_atk=g_atk,
            beta_atk=beta_atk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=ctx.scale,
            initial_state=initial_state,
            initial_A_state=ctx.initial_A_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            cp_context=ctx.cp_context,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
            x=ctx.x,
            eps=ctx.eps,
            log_atk_scale=log_atk_scale,
            transpose_state_layout=ctx.transpose_state_layout,
            safe_gate=ctx.safe_gate,
            lower_bound=ctx.lower_bound,
            disable_recompute=ctx.disable_recompute,
            w=w,
            u=u,
            kg=kg,
            v_new=v_new,
            h=h,
            dat=dat,
        )

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)

        dg, dA_log, ddt_bias = chunk_gate_cumsum_bwd(
            dg=dg,
            g=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=ctx.chunk_size,
            lower_bound=ctx.lower_bound,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            use_gate=ctx.use_gate_in_kernel,
        )

        if log_atk_scale is not None and d_log_atk_scale is not None:
            d_log_atk_scale = d_log_atk_scale.to(log_atk_scale)
        else:
            d_log_atk_scale = None

        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(g_org),
            dg_atk.to(g_atk),
            dbeta_atk.to(beta_atk),
            dbeta.to(beta),
            None,
            dh0,
            dh0_atk,
            None,
            None,
            None,
            dA_log,
            ddt_bias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            d_log_atk_scale,
            None,
            None,
            None,
            None,
        )


def chunk_precond_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    g_atk: torch.Tensor,
    beta_atk: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_A_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_gate_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    cp_context=None,
    transpose_state_layout: bool = False,
    x: float = 1.5,
    eps: float = 1e-6,
    log_atk_scale: torch.Tensor | None = None,
    solve_tril_precision: str | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    **kwargs,
):
    """Chunked Preconditioned KDA (API parity with upstream `fla.ops.precond_kda.chunk_precond_kda`)."""
    if cp_context is not None:
        raise NotImplementedError("Context parallelism is not yet supported for chunk_precond_kda.")

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states ({initial_state.shape[0]}) must match "
                f"the number of sequences ({len(cu_seqlens) - 1})."
            )
        if initial_A_state is not None and initial_A_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial_A_state entries ({initial_A_state.shape[0]}) must match "
                f"the number of sequences ({len(cu_seqlens) - 1})."
            )
    if initial_state is not None and initial_state.dtype != torch.float32:
        raise AssertionError("initial_state must be in float32.")

    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    assert q.shape == k.shape == g.shape, "q, k, g must have the same shape."
    assert k.shape[-1] <= 256, "Currently only key headdim <= 256 is supported for Preconditioned KDA."
    assert beta.shape == q.shape[:3], "beta must be of shape (B, T, H)."
    assert g_atk.shape == q.shape[:3] and beta_atk.shape == q.shape[:3], "g_atk and beta_atk must be of shape (B, T, H)."
    assert v.shape == (*q.shape[:3], v.shape[-1]), "v must be of shape (B, T, H, V)."

    if scale is None:
        scale = k.shape[-1] ** -0.5

    H = k.shape[2]
    if log_atk_scale is None:
        log_atk_scale = torch.full((H,), -0.2, device=k.device, dtype=torch.float32)

    A_log, dt_bias = None, None
    if use_gate_in_kernel:
        assert "A_log" in kwargs, "A_log must be provided when use_gate_in_kernel=True."
        A_log, dt_bias = kwargs["A_log"], kwargs.get("dt_bias")

    results = ChunkPrecondKDAFunction.apply(
        q,
        k,
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        scale,
        initial_state,
        initial_A_state,
        output_final_state,
        True,  # use_qk_l2norm_in_kernel (matches upstream FLA)
        use_gate_in_kernel,
        A_log,
        dt_bias,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        safe_gate,
        cp_context,
        transpose_state_layout,
        x,
        eps,
        log_atk_scale,
        lower_bound,
        solve_tril_precision,
        disable_recompute,
        return_intermediate_states,
    )

    if return_intermediate_states:
        return results
    o, h_final, a_final = results
    return o, h_final, a_final
