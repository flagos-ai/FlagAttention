# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend orchestration for the GDN v1 chunk forward (fused, staged and fallback
paths).
"""

from __future__ import annotations

import os

import torch
import triton

from flag_attn.FLA.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from flag_attn.FLA.chunk_o import chunk_fwd_o
from flag_attn.FLA.gated_delta_rule.wy_fast import recompute_w_u_fwd

from .chunk_o_ascend import chunk_fwd_o_ascend
from .fused_ascend import (
    fold_ascend,
    fold_headfirst_strided_trim,
    fold_trim_enabled,
    fwd_h_o_2pass_ascend,
    fwd_h_o_ascend,
    prep_affine_ascend,
    prep_w_u_ascend,
)
from .fwd_h_ascend import chunk_gated_delta_rule_fwd_h_ascend
from .kkt import chunk_gated_delta_rule_prep
from .wy_fast_ascend import (
    chunk_gated_delta_rule_prep_ascend,
    chunk_local_cumsum_ascend,
    recompute_w_u_fwd_ascend,
)

_BT_ENV = "FLAG_ATTN_ASCEND_GDN_BT"
_FAST_ENV = "FLAG_ATTN_ASCEND_GDN_FAST"
_FUSE_ENV = "FLAG_ATTN_ASCEND_GDN_FUSE"
_RAW_INVERSE_ENV = "FLAG_ATTN_ASCEND_GDN_RAW_INVERSE"
_ONEPASS_SMALL_ENV = "FLAG_ATTN_ASCEND_GDN_ONEPASS_SMALL"
# Job-count threshold for the Raw inverse prep route (an empirical value for
# this backend): once the chunk/head grid reaches 1024 jobs the exact two-pass
# scan plus the Raw inverse pays off even for short sequences (NT >= 2).  Below
# it the Raw prep adds inverse materialisation work that the grid cannot hide.
_RAW_INVERSE_MIN_JOBS = 1024
# v1 fold trim (only materialise k_e/k_r) needs the Raw prep path and a grid
# large enough that the extra qe/vb recompute in the affine kernel is
# amortised; again an empirical job count for this backend.
_FOLD_TRIM_MIN_JOBS = 2048

_OFF = {"0", "false", "off", "no"}

# Two passes pay off with a long scan or enough independent chunk/head jobs.
_TWOPASS_MIN_CHUNKS = 32
_TWOPASS_MIN_JOBS = 1024


def _use_fused() -> bool:
    """Fused (fold+prep_w_u+fwd_h_o) is the default; the staged 5-launch path
    remains available via ``FLAG_ATTN_ASCEND_GDN_FUSE=0`` as a fallback."""
    forced = os.environ.get(_FUSE_ENV, "").lower()
    return forced not in _OFF if forced else True


def ascend_chunk_size() -> int:
    return int(os.environ.get(_BT_ENV, "64"))


def _use_fast_path(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if os.environ.get(_FAST_ENV, "1").lower() in _OFF:
        return False
    # The fused fold kernel tiles v_beta with the K slice, so it requires
    # K == V; other widths use the staged fast path.
    return (
        q.dtype in (torch.bfloat16, torch.float16)
        and k.shape[-1] <= 128
        and v.shape[-1] <= 128
        and k.shape[-1] == v.shape[-1]
    )


def _ascend_wu_tile(dim: int) -> int:
    """Return a dot-compatible power-of-two tile, capped at 128."""
    return min(128, max(16, 1 << (dim - 1).bit_length()))


def _fwd_legacy(q, k, v, g, beta, scale, initial_state, output_final_state,
                cu_seqlens, bt):
    supported = (
        q.dtype in (torch.bfloat16, torch.float16)
        and k.shape[-1] in (64, 128, 256)
        and 0 < v.shape[-1] <= 256
    )
    wu_ascend = supported and max(k.shape[-1], v.shape[-1]) > 128
    # Full-K state updates tile V by 64. Doubling BT halves the number
    # of state snapshots written and reloaded by the output kernel.
    wide_fixed = wu_ascend and cu_seqlens is None and v.shape[-1] >= 64
    bt = min(bt, 64 if wide_fixed else 32)
    g_cum, A = chunk_gated_delta_rule_prep(
        g=g,
        k=k,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_size=bt,
        output_dtype=k.dtype,
    )
    if wu_ascend:
        # W and U use independent masked tiles for nonmatching K/V.
        w, u = recompute_w_u_fwd_ascend(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g_cumsum=g_cum,
            cu_seqlens=cu_seqlens,
            bk=_ascend_wu_tile(k.shape[-1]),
            bv=_ascend_wu_tile(v.shape[-1]),
            num_warps=4,
            num_stages=2,
        )
    else:
        block_v = 128 if v.shape[-1] == 128 else 64
        pipe_stages = 5 if v.shape[-1] >= 256 else (3 if v.shape[-1] == 128 else 2)
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g_cumsum=g_cum,
            cu_seqlens=cu_seqlens,
            block_v=block_v,
            pipe_stages=pipe_stages,
        )
    fwd_h = (
        chunk_gated_delta_rule_fwd_h_ascend if wide_fixed else chunk_gated_delta_rule_fwd_h
    )
    h, v_new, final_state = fwd_h(
        k=k,
        w=w,
        u=u,
        g=g_cum,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=bt,
        cu_seqlens=cu_seqlens,
    )
    if wide_fixed or (supported and cu_seqlens is None and q.dtype == torch.float16):
        # Split oversized grids inside the fixed-config output kernel.
        output_bv = min(128, max(16, triton.next_power_of_2(v.shape[-1])))
        o = chunk_fwd_o_ascend(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g_cum,
            scale=scale,
            cu_seqlens=None,
            chunk_size=bt,
            bv=output_bv,
            num_warps=1,
        )
    else:
        o = chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g_cum,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=bt,
        )
    return g_cum, o, A, final_state


def _fwd_fast(q, k, v, g, beta, scale, initial_state, output_final_state,
              cu_seqlens, bt, head_first_strided=False):
    if _use_fused():
        nt = triton.cdiv(g.shape[1], bt)
        jobs = q.shape[0] * nt * beta.shape[2]
        two_pass_env = os.environ.get("FLAG_ATTN_ASCEND_GDN_TWOPASS", "")
        if two_pass_env:
            two_pass = cu_seqlens is None and two_pass_env.lower() not in _OFF
        else:
            two_pass = cu_seqlens is None and (
                nt >= _TWOPASS_MIN_CHUNKS
                or (nt >= 2 and jobs >= _TWOPASS_MIN_JOBS)
            )
            # Decide the scan before dropping qe/vb: one-pass needs both.
            if (
                two_pass
                and os.environ.get(_ONEPASS_SMALL_ENV, "1").lower() not in _OFF
                and bt == 64
                and q.dtype == torch.bfloat16
                and nt >= 8
                and nt % 2 == 0
                and q.shape[0] * beta.shape[2] == 8
            ):
                two_pass = False
        raw_inverse = (
            two_pass
            and os.environ.get(_RAW_INVERSE_ENV, "1").lower() not in _OFF
            and bt == 64
            and jobs >= _RAW_INVERSE_MIN_JOBS
        )
        if raw_inverse:
            from . import raw_inverse_prep as raw

            # The pure Triton path needs the full fold, including qe and vb.
            raw_inverse = raw.launch_inverse64_rawdiag_dual is not None
        trim = (
            raw_inverse
            and head_first_strided
            and fold_trim_enabled()
            and jobs >= _FOLD_TRIM_MIN_JOBS
        )
        if trim:
            g_cum, ke, kr, trim_ctx = fold_headfirst_strided_trim(
                g, q, k, v, beta, bt,
            )
        else:
            g_cum, qe, ke, kr, vb = fold_ascend(
                g, q, k, v, beta, cu_seqlens, bt,
                head_first_strided=head_first_strided,
            )
        if two_pass:
            if trim:
                qe2, au, cu, mw, a_masked = raw.raw_inverse_prep_affine_trim_ascend(
                    *trim_ctx, ke, kr, bt, output_dtype=q.dtype
                )
            elif raw_inverse:
                qe2, au, cu, mw, a_masked = raw.raw_inverse_prep_affine_ascend(
                    qe, ke, kr, vb, bt, output_dtype=q.dtype
                )
            else:
                qe2, au, cu, mw, a_masked = prep_affine_ascend(
                    qe, ke, kr, vb, bt, output_dtype=q.dtype
                )
            o, final_state = fwd_h_o_2pass_ascend(
                qe2, au, cu, mw, g_cum, scale, initial_state,
                output_final_state, bt,
            )
            return g_cum, o, a_masked, final_state
        w, u, a_masked = prep_w_u_ascend(
            qe, ke, kr, vb, cu_seqlens, bt, output_dtype=q.dtype
        )
        o, final_state = fwd_h_o_ascend(
            qe, a_masked, kr, w, u, g_cum, scale, initial_state,
            output_final_state, cu_seqlens, bt,
        )
        return g_cum, o, a_masked, final_state
    # The staged path uses FP32 gates for faster 2D gathers.
    g_cum, beta32 = chunk_local_cumsum_ascend(
        g, beta=beta, cu_seqlens=cu_seqlens, chunk_size=bt
    )
    g_cum, A = chunk_gated_delta_rule_prep_ascend(
        g=g,
        k=k,
        beta=beta32,
        cu_seqlens=cu_seqlens,
        chunk_size=bt,
        output_dtype=k.dtype,
        g_cum=g_cum,
    )
    w, u = recompute_w_u_fwd_ascend(
        k=k,
        v=v,
        beta=beta32,
        A=A,
        g_cumsum=g_cum,
        cu_seqlens=cu_seqlens,
    )
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h_ascend(
        k=k,
        w=w,
        u=u,
        g=g_cum,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=bt,
        cu_seqlens=cu_seqlens,
    )
    o = chunk_fwd_o_ascend(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g_cum,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=bt,
    )
    return g_cum, o, A, final_state


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int | None = None,
    head_first_strided: bool = False,
) -> tuple:
    """Forward pass; returns the generic ``(g, o, A, final_state, w, h, v_new)``."""
    chunk_size = int(chunk_size or ascend_chunk_size())
    if _use_fast_path(q, k, v):
        g_cum, o, A, final_state = _fwd_fast(
            q, k, v, g, beta, scale, initial_state, output_final_state,
            cu_seqlens, chunk_size, head_first_strided,
        )
    else:
        g_cum, o, A, final_state = _fwd_legacy(
            q, k, v, g, beta, scale, initial_state, output_final_state,
            cu_seqlens, chunk_size,
        )
    return g_cum, o, A, final_state, None, None, None
