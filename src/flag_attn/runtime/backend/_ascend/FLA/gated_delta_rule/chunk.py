# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend orchestration for the GDN v1 chunk forward (fused, staged and fallback)."""

from __future__ import annotations

import os

import torch
import triton

from flag_attn.FLA.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from flag_attn.FLA.chunk_o import chunk_fwd_o
from flag_attn.FLA.gated_delta_rule.wy_fast import recompute_w_u_fwd

from .chunk_o_ascend import chunk_fwd_o_ascend
from .fast_launch import begin_forward, end_forward
from .fused_ascend import (
    AscendRoute,
    _ascend_route_uses_fast_path,
    _scratch_enabled,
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

# Chunk count from which the exact two-pass state scan is preferred over the
# fused sequential one (an empirical value for this backend).  For NT < 32 the
# two-pass scan can still pay off on large grids, so the jobs threshold below
# is OR-ed in; NT=1 keeps the one-pass path because a second pass cannot pay
# for itself there.
_TWOPASS_MIN_CHUNKS = 32
_TWOPASS_MIN_JOBS = 1024
# The 8-head grid (one 8-head vector tile, under half of the 20 AIC cores)
# cannot fill a pass-1 wave, so the extra two-pass launch costs more than the
# short one-pass recurrence it would accelerate. Keep this specific measured
# head count on the one-pass scan; other grids keep the chunk/jobs thresholds.
_ONEPASS_SMALL_HEADS = 8
def _use_fused() -> bool:
    """Fused (fold+prep_w_u+fwd_h_o) is the default; the staged 5-launch path
    remains available via ``FLAG_ATTN_ASCEND_GDN_FUSE=0`` as a fallback."""
    forced = os.environ.get(_FUSE_ENV, "").lower()
    return forced not in _OFF if forced else True


_ALLOWED_BT = (16, 32, 64)


def ascend_chunk_size() -> int:
    raw = os.environ.get(_BT_ENV)
    if raw is None:
        return 64
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        raise ValueError(
            f"{_BT_ENV} must be one of {{16, 32, 64}}, got {raw!r}"
        ) from None
    if value not in _ALLOWED_BT:
        raise ValueError(
            f"{_BT_ENV} must be one of {{16, 32, 64}}, got {raw!r}"
        )
    return value


def _use_fast_path(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if os.environ.get(_FAST_ENV, "1").lower() in _OFF:
        return False
    # The fused fold kernel tiles v_beta with the K slice, so it requires
    # K == V; other widths use the legacy path.
    return (
        q.dtype in (torch.bfloat16, torch.float16)
        and k.shape[-1] <= 128
        and v.shape[-1] <= 128
        and k.shape[-1] == v.shape[-1]
    )


def _ascend_wu_tile(dim: int) -> int:
    """Return a dot-compatible power-of-two tile, capped at 128."""
    return min(128, max(16, 1 << (dim - 1).bit_length()))


def _expect_raw_inverse(q, k, v, beta, cu_seqlens, chunk_size,
                        expect_two_pass):
    if not expect_two_pass or cu_seqlens is not None:
        return False
    if int(chunk_size) != 64:
        return False
    if os.environ.get(_RAW_INVERSE_ENV, "1").lower() in _OFF:
        return False
    nt = -(-q.shape[1] // int(chunk_size))
    jobs = q.shape[0] * nt * beta.shape[2]
    return (
        jobs >= _RAW_INVERSE_MIN_JOBS
        and k.shape[-1] == v.shape[-1]
        and 0 < k.shape[-1] <= 128
        and q.dtype in (torch.bfloat16, torch.float16)
    )


def _select_ascend_route(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int | None = None,
    *,
    g: torch.Tensor | None = None,
    return_aux: bool = True,
    head_first_strided: bool = False,
) -> AscendRoute:
    """Classify the Ascend GDN forward route in one place."""
    if beta is None:
        beta = g
    if beta is None:
        raise ValueError("_select_ascend_route requires beta or g")
    bt = int(chunk_size) if chunk_size is not None else ascend_chunk_size()
    if _use_fast_path(q, k, v):
        if not _use_fused():
            return AscendRoute.STAGED
        nt = -(-q.shape[1] // bt)
        jobs = q.shape[0] * nt * beta.shape[2]
        onepass_small = (
            os.environ.get(_ONEPASS_SMALL_ENV, "1").lower() not in _OFF
            and bt == 64
            and q.dtype == torch.bfloat16
            and k.shape[-1] == v.shape[-1]
            and 0 < k.shape[-1] <= 128
            and nt >= 8
            and nt % 2 == 0
            and q.shape[0] * beta.shape[2] == _ONEPASS_SMALL_HEADS
        )
        two_pass_env = os.environ.get("FLAG_ATTN_ASCEND_GDN_TWOPASS", "")
        if two_pass_env:
            expect_two_pass = two_pass_env.lower() not in _OFF
        else:
            expect_two_pass = (
                cu_seqlens is None
                and (
                    nt >= _TWOPASS_MIN_CHUNKS
                    or (nt >= 2 and jobs >= _TWOPASS_MIN_JOBS)
                )
                and not onepass_small
            )
        if expect_two_pass and cu_seqlens is None:
            return AscendRoute.TWO_PASS
        return AscendRoute.FUSED
    return AscendRoute.LEGACY


def _fwd_legacy(q, k, v, g, beta, scale, initial_state, output_final_state,
                cu_seqlens, bt, *, return_aux=False, route=None):
    g_cum, A = chunk_gated_delta_rule_prep(
        g=g,
        k=k,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_size=bt,
        output_dtype=k.dtype,
    )
    block_v = 128 if v.shape[-1] == 128 else 64
    pipe_stages = 5 if v.shape[-1] >= 256 else (3 if v.shape[-1] == 128 else 2)
    wu_ascend = (
        q.dtype in (torch.bfloat16, torch.float16)
        and max(k.shape[-1], v.shape[-1]) > 128
        and k.shape[-1] in (64, 128, 256)
        and 0 < v.shape[-1] <= 256
    )
    if wu_ascend:
        # This only replaces legacy W/U with an API key width accepted by the
        # full-K prep dot and dimensions <=256. The kernel supports fixed and
        # packed-varlen W/U (including chunk-index
        # lookup) and independent K/V tails; round each tile up to a valid
        # power of two (capped at 128) so e.g. V=192 uses masked 128-wide
        # tiles.  The <=128 bf16 fused path never reaches here.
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
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g_cum,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=bt,
        cu_seqlens=cu_seqlens,
    )
    output_bv = min(128, max(16, triton.next_power_of_2(v.shape[-1])))
    fixed_output_supported = (
        q.dtype in (torch.bfloat16, torch.float16)
        and k.shape[-1] in (64, 128, 256)
        and 0 < v.shape[-1] <= 256
        and cu_seqlens is None
    )
    # Use the fixed one-warp output kernel for fixed-length FP16 shapes in this
    # supported width range.  Besides staying within ACL's coreDim limit on
    # large grids, this avoids the generic autotuner's much slower output
    # configs on this backend.  The fixed route is also used for K=V=256 bf16.
    needs_fixed_output = q.dtype == torch.float16 or (
        k.shape[-1] == 256 and v.shape[-1] == 256
    )
    if fixed_output_supported and needs_fixed_output:
        # The fixed-config output kernel bounds each launch to the ACL budget;
        # oversized supported grids are covered by multiple offset flat-PID
        # launches.  A single full-K dot avoids the generic loop-carried fp32
        # dot accumulator, while V is split into 128-wide tiles.  All
        # preceding legacy stages remain unchanged.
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
              cu_seqlens, bt, head_first_strided=False, write_a=True,
              write_g_cum=True, *, route=None):
    # One vector-only pass produces the chunk-local cumsum and an fp32 copy of
    # ``beta``; the fp32 copy matters because 2D gathers of bf16 data are much
    # slower than fp32 gathers on this backend (see wy_fast_ascend.py).
    if route is not AscendRoute.STAGED:
        # The normal path uses vector folds -> prep (KKT/Newton+w/u+A) ->
        # state scan + output. Long fixed sequences fuse prep with the affine
        # precompute below, removing the W/U GM round trip, the A reload, and
        # one launch. A is still written because this function returns it.
        #
        # v1 fold trim: on BF16 fixed-length Raw-prep grids (jobs >= 2048) the
        # strided fold only materialises k_e/k_r; qe/vb are recomputed inside
        # the Raw affine kernel from q/v and the small fp32 factor buffers,
        # which removes the GM traffic of writing and reloading them.  FP16
        # keeps the full fold.
        nt = -(-g.shape[1] // bt)
        jobs = q.shape[0] * nt * beta.shape[2]
        expect_raw = _expect_raw_inverse(
            q, k, v, beta, cu_seqlens, bt, route is AscendRoute.TWO_PASS,
        )
        trim = (
            expect_raw
            and head_first_strided
            and fold_trim_enabled()
            and q.dtype == torch.bfloat16
            and jobs >= _FOLD_TRIM_MIN_JOBS
        )
        trim_ctx = None
        if trim:
            g_cum, ke, kr, trim_ctx = fold_headfirst_strided_trim(
                g, q, k, v, beta, bt,
            )
            qe = vb = None
        else:
            g_cum, qe, ke, kr, vb = fold_ascend(
                g, q, k, v, beta, cu_seqlens, bt,
                head_first_strided=head_first_strided,
            )
        if route is AscendRoute.TWO_PASS:
            if expect_raw:
                # This route is chosen for workloads with at least 1024
                # independent chunk/head jobs (see _RAW_INVERSE_MIN_JOBS).
                # Below that the fused prep wins because Raw adds inverse
                # materialization work; one-pass and varlen keep fused prep.
                if trim_ctx is not None:
                    from .raw_inverse_prep import (
                        raw_inverse_prep_affine_trim_ascend,
                    )

                    qe2, au, cu, mw, a_masked = (
                        raw_inverse_prep_affine_trim_ascend(
                            *trim_ctx, ke, kr, bt, output_dtype=q.dtype
                        )
                    )
                else:
                    from .raw_inverse_prep import (
                        raw_inverse_prep_affine_ascend,
                    )

                    qe2, au, cu, mw, a_masked = raw_inverse_prep_affine_ascend(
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
    """Return (gate prefix, output, A, final state, None, None, None).

    Ascend fused prep returns causal scores in A; staged/legacy prep
    returns the triangular inverse. These auxiliaries are not interchangeable.
    """
    return _chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, scale, initial_state, output_final_state,
        cu_seqlens, chunk_size, head_first_strided,
    )


def _chunk_gated_delta_rule_fwd(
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
    *,
    return_aux: bool = True,
    route: AscendRoute | None = None,
) -> tuple:
    """Only the two-result API may elide the auxiliary gate and score outputs."""
    if cu_seqlens is not None:
        # Loads use unit stride. A new view also invalidates identity-based
        # chunk metadata in the staged and legacy fallbacks after copy_.
        cu_seqlens = cu_seqlens.contiguous().view(-1)
    if initial_state is not None and not initial_state.is_contiguous():
        # Ascend scan/prep kernels load h0 through fixed contiguous (K,V),(V,1)
        # block pointers. Normalize transposed-storage views (for example a
        # prefix final_state cast with .to(dtype), which preserves strides) so
        # continuation matches the generic backend contract.
        initial_state = initial_state.contiguous()
    chunk_size = int(chunk_size or ascend_chunk_size())
    try:
        begin_forward(q.device)
        if route is None:
            route = _select_ascend_route(
                q, k, v, beta, cu_seqlens, chunk_size, g=g,
                return_aux=return_aux, head_first_strided=head_first_strided,
            )
        if _ascend_route_uses_fast_path(route):
            g_cum, o, A, final_state = _fwd_fast(
                q, k, v, g, beta, scale, initial_state, output_final_state,
                cu_seqlens, chunk_size, head_first_strided, write_a=return_aux,
                write_g_cum=return_aux, route=route,
            )
        else:
            legacy_bt = min(chunk_size, 32)
            g_cum, o, A, final_state = _fwd_legacy(
                q, k, v, g, beta, scale, initial_state, output_final_state,
                cu_seqlens, legacy_bt, return_aux=return_aux, route=route,
            )
    finally:
        end_forward()
    return g_cum, o, A, final_state, None, None, None
