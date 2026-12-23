# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend orchestration for the GDN v1 chunk forward (fused, staged and fallback)."""

from __future__ import annotations

import os
from functools import lru_cache

import torch
import triton
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from flag_attn.FLA.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from flag_attn.FLA.chunk_o import chunk_fwd_o
from flag_attn.FLA.gated_delta_rule.wy_fast import recompute_w_u_fwd

from .chunk_o_ascend import chunk_fwd_o_ascend
from .fast_launch import begin_forward, end_forward
from .fused_ascend import (
    AscendRoute,
    _ascend_route_uses_fast_path,
    fold_headfirst_strided_trim,
)
from .kkt import chunk_gated_delta_rule_prep
from .wy_fast_ascend import recompute_w_u_fwd_ascend

_BT_ENV = "FLAG_ATTN_ASCEND_GDN_BT"
_FAST_ENV = "FLAG_ATTN_ASCEND_GDN_FAST"
_FUSE_ENV = "FLAG_ATTN_ASCEND_GDN_FUSE"
_RAW_INVERSE_ENV = "FLAG_ATTN_ASCEND_GDN_RAW_INVERSE"
# Job-count threshold for the Raw inverse prep route (an empirical value for
# this backend): once the chunk/head grid reaches 1024 jobs the exact two-pass
# scan plus the Raw inverse pays off even for short sequences (NT >= 2).  Below
# it the Raw prep adds inverse materialisation work that the grid cannot hide.
_RAW_INVERSE_MIN_JOBS = 1024

_OFF = {"0", "false", "off", "no"}

@lru_cache(maxsize=1)
def _has_mixed_core_tle() -> bool:
    """Return True when the Ascend MIX/TLE extensions are available."""
    try:
        from triton.experimental import tle
        from triton.experimental.tle.language.dsa import extract_slice
        from triton.experimental.tle.language.dsa.ascend import (
            PIPE,
            sub_vec_id,
            sync_block_set,
            sync_block_wait,
        )
        from triton.experimental.tle.language.raw import call
    except ImportError:
        return False
    return all((hasattr(tle, "scope"), PIPE, sub_vec_id,
                sync_block_set, sync_block_wait, call, extract_slice))


def _use_fused() -> bool:
    """Permit the fixed-length narrow scans by default."""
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


def _ascend_wu_tile(dim: int) -> int:
    """Return a dot-compatible power-of-two tile, capped at 128."""
    return min(128, max(16, 1 << (dim - 1).bit_length()))


def _wide256_eligible(q, k, v, g, beta, chunk_size, cu_seqlens, *, return_aux):
    """Single wide2 eligibility predicate shared by routing and legacy."""
    if g is None or beta is None:
        return False
    return (
        not return_aux
        and os.environ.get(_FAST_ENV, "1").lower() not in _OFF
        and cu_seqlens is None
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == k.dtype == v.dtype == g.dtype == beta.dtype
        and q.ndim == k.ndim == v.ndim == 4
        and g.ndim == beta.ndim == 3
        and q.shape[-1] == 256
        and k.shape[-1] == 256
        and v.shape[-1] == 256
        and tuple(q.shape) == tuple(k.shape)
        and int(chunk_size) == 64
        and q.shape[1] > 0
        and q.shape[1] % (8 * 64) == 0
        and q.shape[0] == k.shape[0] == v.shape[0] == g.shape[0] == beta.shape[0]
        and q.shape[1] == k.shape[1] == v.shape[1] == g.shape[1] == beta.shape[1]
        and q.shape[2] == k.shape[2] == v.shape[2] == 32
        and tuple(g.shape) == (q.shape[0], q.shape[1], v.shape[2])
        and tuple(beta.shape) == (q.shape[0], q.shape[1], v.shape[2])
        and _has_mixed_core_tle()
    )


def _wide256_error(q, k, v, chunk_size, cu_seqlens, *, return_aux, route=None):
    fast_on = os.environ.get(_FAST_ENV, "1").lower() not in _OFF
    route_text = f", route={route.value}" if route is not None else ""
    return ValueError(
        "Ascend wide2 forward requires K=V=256, BT=64, 32 matching q/k/v heads, T>0 with T%512==0, "
        "cu_seqlens=None, fp16/bf16 dtype, return_aux=False, "
        "FLAG_ATTN_ASCEND_GDN_FAST enabled, and mixed-core TLE support; "
        f"got K={k.shape[-1]}, V={v.shape[-1]}, BT={chunk_size}, "
        f"T={q.shape[1]}, dtype={q.dtype}, "
        f"cu_seqlens={'set' if cu_seqlens is not None else 'None'}, "
        f"return_aux={return_aux}, fast_enabled={fast_on}, "
        f"mixed_core={_has_mixed_core_tle()}{route_text}"
    )


def _select_ascend_route(
    q, k, v, beta=None, cu_seqlens=None, chunk_size=None, *,
    g=None, return_aux=True, head_first_strided=False,
    initial_state=None, output_final_state=True,
):
    """Classify the packed wide path, the aligned narrow paths, and legacy."""
    if beta is None:
        beta = g
    if beta is None:
        raise ValueError("_select_ascend_route requires beta or g")
    bt = int(chunk_size) if chunk_size is not None else ascend_chunk_size()
    if _wide256_eligible(q, k, v, g, beta, bt, cu_seqlens, return_aux=return_aux):
        return AscendRoute.WIDE256
    if (return_aux or cu_seqlens is not None or bt != 64 or
            not head_first_strided or q.shape[1] % bt or
            k.shape[-1] != v.shape[-1] or k.shape[-1] not in (64, 128) or
            q.dtype not in (torch.float16, torch.bfloat16) or g is None or
            not (q.dtype == k.dtype == v.dtype == g.dtype == beta.dtype) or
            not q.shape[2] or v.shape[2] % q.shape[2] or
            os.environ.get(_FAST_ENV, "1").lower() in _OFF or
            os.environ.get(_RAW_INVERSE_ENV, "1").lower() in _OFF or
            not _use_fused() or not _has_mixed_core_tle()):
        return AscendRoute.LEGACY
    nheads = q.shape[0] * v.shape[2]
    nt = q.shape[1] // bt
    jobs = nheads * nt
    if jobs < _RAW_INVERSE_MIN_JOBS or jobs % 4:
        return AscendRoute.LEGACY
    if k.shape[-1] == 128:
        if q.dtype == torch.float16 and (initial_state is not None or not output_final_state
                                         or nheads > 256 or nheads % 2 or v.shape[2] % 8
                                         or jobs < 2048):
            return AscendRoute.LEGACY
        if q.dtype == torch.bfloat16 and nt < 32:
            return AscendRoute.LEGACY
    return AscendRoute.FP16_SAFE_SCAN if q.dtype == torch.float16 else AscendRoute.BF16_RAW_SCAN


def _fwd_legacy_varlen_capture(
    q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, bt,
):
    """Give the legacy kernels device-built chunk indices on a static grid."""
    if cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must contain at least two offsets")

    from flag_attn.FLA.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    from flag_attn.FLA.chunk_o import chunk_fwd_kernel_o
    from flag_attn.FLA.gated_delta_rule.wy_fast import recompute_w_u_fwd_kernel

    from .fast_launch import fast_launch
    from .kkt import _chunk_gated_delta_rule_prep_kernel
    from .wy_fast_ascend import _recompute_w_u_kernel

    B, T, Hg, K = k.shape
    H, V = v.shape[-2:]
    nseq = cu_seqlens.numel() - 1
    # The extra row per sequence covers partial chunks for every replay.
    # Padded jobs point beyond the last sequence's tokens and are masked by
    # the existing legacy kernels. The state grid covers only real sequences.
    nc = triton.cdiv(T, bt) + nseq - 1
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    counts = (lengths + bt - 1) // bt
    starts = torch.cat((torch.zeros_like(cu_seqlens[:1]), counts)).cumsum(dim=0)
    slots = torch.arange(nc, dtype=cu_seqlens.dtype, device=q.device)
    owners = torch.searchsorted(starts[1:], slots, right=True).clamp_max(nseq - 1)
    indices = torch.stack((owners, slots - starts.index_select(0, owners)), dim=1)

    g_cum = torch.empty_like(g, dtype=torch.float32)
    scores = torch.zeros((B, T, H, bt), device=q.device, dtype=k.dtype)
    _chunk_gated_delta_rule_prep_kernel[(nc, H)](
        g, g_cum, k, beta, scores, cu_seqlens, indices,
        T, H, Hg, K, bt, max(1, bt.bit_length() - 2), True,
    )
    w = k.new_empty(B, T, H, K)
    u = torch.empty_like(v)
    if (q.dtype in (torch.bfloat16, torch.float16)
            and max(K, V) > 128 and K in (64, 128, 256) and 0 < V <= 256):
        fast_launch(_recompute_w_u_kernel, (nc, H), 4, 2)(
            k, v, beta.float(), w, u, scores, g_cum, cu_seqlens, indices,
            T, H, Hg, K, V, bt, _ascend_wu_tile(K), _ascend_wu_tile(V), True,
        )
    else:
        recompute_w_u_fwd_kernel[(nc, H)](
            k=k, v=v, beta=beta, w=w, u=u, A=scores, g=g_cum,
            cu_seqlens=cu_seqlens, chunk_indices=indices, T=T, H=H, Hg=Hg,
            K=K, V=V, BT=bt, BK=64, BV=128 if V == 128 else 64,
        )
    h = k.new_empty(B, nc, H, K, V)
    v_new = torch.empty_like(v)
    final_state = (
        k.new_empty(nseq, H, K, V, dtype=torch.float32) if output_final_state else None
    )
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[
        lambda meta: (triton.cdiv(V, meta["BV"]), nseq * H)
    ](
        k=k, v=u, w=w, v_new=v_new, g=g_cum, gk=None, h=h,
        h0=initial_state, ht=final_state, cu_seqlens=cu_seqlens,
        chunk_offsets=starts, T=T, H=H, Hg=Hg, K=K, V=V, BT=bt, N=nseq,
    )
    o = torch.empty_like(v)
    chunk_fwd_kernel_o[lambda meta: (triton.cdiv(V, meta["BV"]), nc, H)](
        q, k, v_new, h, g_cum, o, cu_seqlens, indices,
        K ** -0.5 if scale is None else scale, T=T, H=H, Hg=Hg, K=K, V=V, BT=bt,
    )
    return g_cum, o, scores, final_state


def _fwd_legacy(q, k, v, g, beta, scale, initial_state, output_final_state,
                cu_seqlens, bt, *, return_aux=False, route=None):
    if route is None:
        route = _select_ascend_route(
            q, k, v, beta, cu_seqlens, bt, g=g,
            return_aux=return_aux, head_first_strided=False,
        )
    if route is AscendRoute.WIDE256:
        if not _wide256_eligible(
            q, k, v, g, beta, bt, cu_seqlens, return_aux=return_aux
        ):
            raise _wide256_error(
                q, k, v, bt, cu_seqlens,
                return_aux=return_aux, route=route,
            )
        from .wide_ascend import (
            repair_wide2_unsafe_heads,
            wide2_fwd_h_o_ascend,
            wide2_prep_wu_ascend,
        )

        (
            beta32, ex, fac, w, u, a_out, A, q_scaled, sf
        ) = wide2_prep_wu_ascend(
            q, k, v, g, beta, bt, scale=scale,
        )
        del beta32  # prep consumed it; release before allocating scan scratch
        o, final_state = wide2_fwd_h_o_ascend(
            q, k, w, u, ex, fac, a_out, initial_state,
            output_final_state, bt, q_scaled=q_scaled,
        )
        repair_scale = scale if scale is not None else k.shape[-1] ** -0.5
        repair_wide2_unsafe_heads(
            q, k, v, g, beta, sf, o, final_state, initial_state, repair_scale,
        )
        return None, o, A, final_state
    if bt == 64:
        raise _wide256_error(
            q, k, v, bt, cu_seqlens,
            return_aux=return_aux, route=route,
        )
    if cu_seqlens is not None and torch.npu.is_current_stream_capturing():
        return _fwd_legacy_varlen_capture(
            q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, bt,
        )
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
        # tiles.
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


def _fwd_fast(q, k, v, g, beta, scale, initial_state, output_final_state, bt, route):
    from .fused_scan_ascend import repair_unsafe_heads

    if route is AscendRoute.FP16_SAFE_SCAN:
        from .fused_ascend import factor_headfirst_strided
        from .fused_scan_safe_ascend import fused_scan_safe_ascend

        g_cum, e1, b1, be1, w1, factor_t, rep, g1, sf = factor_headfirst_strided(
            g, q, k, v, beta, bt, defer_kernel=True, need_g_cum=False,
        )
        scan = fused_scan_safe_ascend(
            q, k, v, e1, b1, factor_t, rep, bt, scale,
            initial_state, output_final_state, output_dtype=q.dtype,
            be1=be1, w1=w1, g1=g1, sf=sf, write_a=False,
            fused_factor=(g, beta),
        )
    else:
        from .fused_scan_ascend import fused_scan_raw_ascend

        g_cum, ke, kr, ctx = fold_headfirst_strided_trim(
            g, q, k, v, beta, bt, chunk_major=True,
            precompute_kkt=k.shape[-1] == 128, need_g_cum=False,
        )
        q0, v0, e1, b1, factor_t, rep, g1, sf = ctx[:8]
        scan = fused_scan_raw_ascend(
            q0, v0, e1, b1, factor_t, rep, ke, kr, bt, scale,
            initial_state, output_final_state, output_dtype=q.dtype,
            write_a=False, precomputed_l=ctx[8] if len(ctx) > 8 else None,
        )
    if scan is None:
        return None
    o, final_state, a_masked = scan[:3]
    repair_unsafe_heads(
        q, k, v, g, beta, sf, o, final_state, initial_state, scale,
    )
    return g_cum, o, a_masked, final_state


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
        # legacy chunk metadata after copy_.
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
                initial_state=initial_state, output_final_state=output_final_state,
            )
        result = None
        if _ascend_route_uses_fast_path(route):
            try:
                result = _fwd_fast(
                    q, k, v, g, beta, scale, initial_state, output_final_state,
                    chunk_size, route,
                )
            except (CompilationError, OutOfResources):
                pass
            if result is None:
                route = AscendRoute.LEGACY
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
                g, beta = g.contiguous(), beta.contiguous()
        if result is None:
            if route is AscendRoute.WIDE256:
                legacy_bt = 64
            elif k.shape[-1] == v.shape[-1] and k.shape[-1] in (64, 128, 256):
                # Bound the legacy KKT's reciprocal gate at exp(80) for g=-5.
                legacy_bt = min(chunk_size, 16)
            else:
                legacy_bt = min(chunk_size, 32)
            result = _fwd_legacy(
                q, k, v, g, beta, scale, initial_state, output_final_state,
                cu_seqlens, legacy_bt, return_aux=return_aux, route=route,
            )
        g_cum, o, A, final_state = result
    finally:
        end_forward()
    return g_cum, o, A, final_state, None, None, None
