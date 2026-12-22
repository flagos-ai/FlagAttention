# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright 2026 FlagOS Contributors
# See src/flag_attn/FLA/wall_attn/parallel.py for the MIT notice and upstream credits.

import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_attn.FLA.wall_attn.parallel import _LAST_ROUTE, get_last_route as get_last_route

from ..index import prepare_chunk_indices
from ..nsa.bwd_preprocess import parallel_attn_bwd_preprocess
from ..utils import input_guard
from . import parallel_fwd
from .parallel_fwd import RCP_LN2, _online_softmax

_DEBUG_ASSERTS = os.environ.get("WALL_ATTN_DEBUG", "0") == "1"


@lru_cache(maxsize=16)
def _is_bw1000(index):
    with torch.cuda.device(index):
        return triton.runtime.driver.active.get_current_target().arch == "gfx936"


@triton.jit(do_not_specialize=["T"])
def _prefix_kernel(X, Y, Cu, T, HQ: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
                   BD: tl.constexpr, REVERSE: tl.constexpr):
    seq, head = tl.program_id(1) // HQ, tl.program_id(1) % HQ
    if Cu is None:
        bos = seq.to(tl.int64) * T
        n = T
    else:
        bos = tl.load(Cu + seq).to(tl.int64)
        n = (tl.load(Cu + seq + 1).to(tl.int64) - bos).to(tl.int32)
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    carry = tl.zeros((BD,), tl.float32)
    for start in range(0, n, BT):
        step = start + tl.arange(0, BT)
        row = n - 1 - step if REVERSE else step
        idx = ((bos + row) * HQ + head)[:, None] * D + d[None, :]
        valid = (step[:, None] < n) & (d[None, :] < D)
        x = tl.load(X + idx, valid, other=0.).to(tl.float32)
        prefix = tl.cumsum(x, 0) + carry[None, :]
        carry += tl.sum(x, 0)
        if not REVERSE:
            prefix *= 1.4426950216
        tl.store(Y + idx, prefix, valid)


def _prefix(x, cu, reverse=False):
    if x is None:
        return None
    b, t, hq = x.shape[:3]
    d = x.shape[3] if x.ndim == 4 else 1
    sequences = b if cu is None else cu.numel() - 1
    bd = min(16, triton.next_power_of_2(d))
    out = torch.empty_like(x, dtype=torch.float32)
    _prefix_kernel[(triton.cdiv(d, bd), sequences * hq)](
        x, out, cu, t, hq, d, 256 if d == 1 else 64, bd, reverse,
        num_warps=1 if d == 1 else 2, num_stages=1,
    )
    return out


@triton.jit
def _tile_bounds(Cu, Tiles, T, HQ: tl.constexpr, BT: tl.constexpr):
    tile, bh = tl.program_id(0), tl.program_id(1)
    if Cu is None:
        return (bh // HQ).to(tl.int64) * T, T, tile * BT
    else:
        seq = tl.load(Tiles + 2 * tile).to(tl.int32)
        start = tl.load(Cu + seq).to(tl.int64)
        length = (tl.load(Cu + seq + 1).to(tl.int64) - start).to(tl.int32)
        return start, length, tl.load(Tiles + 2 * tile + 1).to(tl.int32) * BT


@triton.jit
def _rows(X, indices, valid, D: tl.constexpr, BD: tl.constexpr):
    d = tl.arange(0, BD)
    return tl.load(X + indices[:, None] * D + d[None, :], valid[:, None] & (d[None, :] < D), other=0.)


@triton.jit
def _write_rows(X, indices, valid, value, D: tl.constexpr, BD: tl.constexpr):
    d = tl.arange(0, BD)
    tl.store(X + indices[:, None] * D + d[None, :], value, valid[:, None] & (d[None, :] < D))


@triton.jit
def _tile_dot(a, b, diagonal, dtype: tl.constexpr):
    # Only the diagonal can have a positive exponent on the key side.
    if diagonal:
        result = tl.dot(a, b)
    else:
        result = tl.dot(a.to(dtype), b.to(dtype))
    return result


@triton.jit(do_not_specialize=["T"])
def _wall_queries(Q, K, V, P, Scalar, Bias, Cu, Tiles, O, LSE, DO, Delta, DQ, DP, DC, T, scale,
                  H: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
                  W: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
    bos, n, first = _tile_bounds(Cu, Tiles, T, HQ, BT)
    head = tl.program_id(1) % HQ
    kv_head = head // (HQ // H)
    i = first + tl.arange(0, BT)
    qi = (bos + i) * HQ + head
    q = _rows(Q, qi, i < n, D, BK)
    pq = _rows(P, qi, i < n, D, BK)
    d = tl.arange(0, BK)
    ref = tl.load(P + ((bos + first) * HQ + head) * D + d, d < D, other=0.)
    q_scale = tl.exp2(tl.where((i < n)[:, None], pq - ref[None, :], 0.))
    qs = q.to(tl.float32) * q_scale
    if Scalar is not None:
        sq = tl.load(Scalar + qi, i < n, other=0.)
    if DO is None:
        acc = tl.zeros((BT, BV), tl.float32)
        maximum = tl.full((BT,), -float("inf"), tl.float32)
        denom = tl.zeros((BT,), tl.float32)
    else:
        do = _rows(DO, qi, i < n, DV, BV)
        delta = tl.load(Delta + qi, i < n, other=0.)
        lse = tl.load(LSE + qi, i < n, other=0.)
        dq = tl.zeros((BT, BK), tl.float32)
        dc = tl.zeros((BT,), tl.float32)

    left = tl.maximum(first - W + 1, 0) // BT * BT if W is not None else 0
    for pos in range(left, first + BT, BT):
        j = pos + tl.arange(0, BT)
        kj = (bos + j) * H + kv_head
        pj = (bos + j) * HQ + head
        keys = _rows(K, kj, j < n, D, BK)
        v = _rows(V, kj, j < n, DV, BV)
        pk = _rows(P, pj, j < n, D, BK)
        ks = keys.to(tl.float32) * tl.exp2(tl.minimum(ref[None, :] - pk, 110.))
        scores = _tile_dot(qs, tl.trans(ks), pos == first, q.dtype) * scale * 1.4426950216
        if Scalar is not None:
            sk = tl.load(Scalar + pj, j < n, other=0.)
            scores += sq[:, None] - sk[None, :]
        allowed = (i[:, None] >= j[None, :]) & (j[None, :] < n)
        if W is not None:
            allowed &= i[:, None] - j[None, :] < W
        scores = tl.where(allowed, scores, -float("inf"))
        if DO is None:
            maximum, denom, acc = _online_softmax(scores, v, maximum, denom, acc)
        else:
            prob = tl.exp2(scores - lse[:, None])
            ds = prob * (tl.dot(do, tl.trans(v)) - delta[:, None])
            dq += _tile_dot(ds, ks, pos == first, q.dtype)
            if Scalar is not None:
                dc += tl.sum(ds, 1)

    if DO is None:
        if Bias is not None:
            maximum = tl.where(maximum == -float("inf"), 0., maximum)
            denom += tl.exp2(tl.load(Bias + head).to(tl.float32) - maximum)
        _write_rows(O, qi, i < n, acc / denom[:, None], DV, BV)
        tl.store(LSE + qi, maximum + tl.log2(denom), i < n)
    else:
        dq = (dq * scale) * q_scale
        _write_rows(DQ, qi, i < n, dq, D, BK)
        _write_rows(DP, qi, i < n, q.to(tl.float32) * dq, D, BK)
        if Scalar is not None:
            tl.store(DC + qi, dc, i < n)


@triton.jit(do_not_specialize=["T"])
def _wall_keys(Q, K, V, P, Scalar, Cu, Tiles, LSE, DO, Delta, DK, DVout, DP, DC, T, scale,
               H: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
               W: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
    bos, n, first = _tile_bounds(Cu, Tiles, T, HQ, BT)
    head = tl.program_id(1) % HQ
    kv_head = head // (HQ // H)
    j = first + tl.arange(0, BT)
    kj = (bos + j) * H + kv_head
    pj = (bos + j) * HQ + head
    k = _rows(K, kj, j < n, D, BK)
    v = _rows(V, kj, j < n, DV, BV)
    pk = _rows(P, pj, j < n, D, BK)
    d = tl.arange(0, BK)
    if Scalar is not None:
        sk = tl.load(Scalar + pj, j < n, other=0.)
        dc = tl.load(DC + pj, j < n, other=0.)
    dk = tl.zeros((BT, BK), tl.float32)
    dv = tl.zeros((BT, BV), tl.float32)
    end = tl.minimum(n, first + BT + W - 1) if W is not None else n
    for pos in range(first, end, BT):
        i = pos + tl.arange(0, BT)
        qi = (bos + i) * HQ + head
        q = _rows(Q, qi, i < n, D, BK)
        pq = _rows(P, qi, i < n, D, BK)
        do = _rows(DO, qi, i < n, DV, BV)
        delta = tl.load(Delta + qi, i < n, other=0.)
        lse = tl.load(LSE + qi, i < n, other=0.)
        ref = tl.load(P + ((bos + pos) * HQ + head) * D + d, d < D, other=0.)
        qs = q.to(tl.float32) * tl.exp2(tl.where((i < n)[:, None], pq - ref[None, :], 0.))
        k_scale = tl.exp2(tl.minimum(ref[None, :] - pk, 110.))
        ks = k.to(tl.float32) * k_scale
        scores = _tile_dot(ks, tl.trans(qs), pos == first, q.dtype) * scale * 1.4426950216
        if Scalar is not None:
            sq = tl.load(Scalar + qi, i < n, other=0.)
            scores += sq[None, :] - sk[:, None]
        allowed = (j[:, None] <= i[None, :]) & (i[None, :] < n)
        if W is not None:
            allowed &= i[None, :] - j[:, None] < W
        prob = tl.where(allowed, tl.exp2(scores - lse[None, :]), 0.)
        dv += tl.dot(prob.to(do.dtype), do)
        ds = prob * (tl.dot(v, tl.trans(do)) - delta[None, :])
        dk += (_tile_dot(ds, qs, pos == first, q.dtype) * scale) * k_scale
        if Scalar is not None:
            dc -= tl.sum(ds, 1)

    # Each query head owns its prefix gradient, including grouped KV heads.
    dp = _rows(DP, pj, j < n, D, BK) - k.to(tl.float32) * dk
    _write_rows(DP, pj, j < n, dp, D, BK)
    _write_rows(DK, pj, j < n, dk, D, BK)
    _write_rows(DVout, pj, j < n, dv, DV, BV)
    if Scalar is not None:
        tl.store(DC + pj, dc, j < n)


class _WallAttention(torch.autograd.Function):
    @staticmethod
    @input_guard
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, g, scalar, sink, scale, window, cu):
        b, t, hq, d = q.shape
        h, dv = k.shape[2], v.shape[-1]
        if cu is not None and b != 1:
            raise ValueError("`cu_seqlens` (varlen) requires batch size 1")
        if scalar is not None and scalar.shape != q.shape[:-1]:
            raise ValueError("`g_scalar` must have shape [B, T, HQ]")
        if sink is not None and sink.shape != (hq,):
            raise ValueError("`sink_bias` must have shape [HQ]")
        if d > 256:
            raise ValueError("The key dimension can not be larger than 256")

        if any(x is not None and x.device != q.device for x in (scalar, sink, cu)):
            raise ValueError("All Wall Attention inputs must share a device")
        if _DEBUG_ASSERTS:
            assert all(torch.isfinite(x).all() for x in (q, k, v, g, scalar) if x is not None)

        # Limit live FP32 tiles to fit the 64 KiB LDS budget on gfx936.
        bt = 16 if max(d, dv) > 128 else 32
        chunks = prepare_chunk_indices(cu, bt) if cu is not None else None
        ctx.grid = (len(chunks) if chunks is not None else triton.cdiv(t, bt), b * hq)
        ctx.meta = dict(
            T=t, H=h, HQ=hq, D=d, DV=dv, W=window, scale=scale, BT=bt,
            BK=max(16, triton.next_power_of_2(d)), BV=max(16, triton.next_power_of_2(dv)),
            num_warps=2 if max(d, dv) <= 64 else 4, num_stages=1,
        )
        p = _prefix(g, cu)
        c = _prefix(scalar, cu)
        bias = sink * RCP_LN2 if sink is not None else None
        out = v.new_empty((b, t, hq, dv))
        lse = q.new_empty((b, t, hq), dtype=torch.float32)
        _wall_queries[ctx.grid](
            q, k, v, p, c, bias, cu, chunks, out, lse, None, None, None, None, None, **ctx.meta,
        )
        if _DEBUG_ASSERTS:
            assert torch.isfinite(out).all() and torch.isfinite(p).all()
        ctx.save_for_backward(q, k, v, out, p, c, bias, lse, cu, chunks)
        return out.to(q.dtype)

    @staticmethod
    @input_guard
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, do):
        q, k, v, out, p, c, bias, lse, cu, chunks = ctx.saved_tensors
        b, t, hq, d = q.shape
        h, dv = k.shape[2], v.shape[-1]
        groups = hq // h
        delta = parallel_attn_bwd_preprocess(out, do)
        dq = torch.empty_like(q)
        dk = torch.empty_like(q, dtype=k.dtype if groups == 1 else torch.float32)
        dv_heads = torch.empty_like(out, dtype=v.dtype if groups == 1 else torch.float32)
        dp = torch.empty_like(p)
        dc = torch.empty_like(c) if c is not None else None
        _wall_queries[ctx.grid](
            q, k, v, p, c, None, cu, chunks, None, lse, do, delta, dq, dp, dc, **ctx.meta,
        )
        _wall_keys[ctx.grid](
            q, k, v, p, c, cu, chunks, lse, do, delta, dk, dv_heads, dp, dc, **ctx.meta,
        )
        if groups > 1:
            dk = dk.view(b, t, h, groups, d).sum(3)
            dv_heads = dv_heads.view(b, t, h, groups, dv).sum(3)
        # d(logit)/d(gate) uses natural logs. The log2 prefix factors cancel.
        dg = _prefix(dp, cu, reverse=True)
        ds = _prefix(dc, cu, reverse=True)
        db = -(torch.exp2(bias[None, None, :] - lse) * delta).sum((0, 1)) if bias is not None else None
        if _DEBUG_ASSERTS:
            assert all(torch.isfinite(x).all() for x in (do, dq, dk, dv_heads, dg))
        return dq.to(q), dk.to(k), dv_heads.to(v), dg, ds, db, None, None, None


def select_route(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    *,
    g_scalar: torch.Tensor | None = None,
    sink_bias: torch.Tensor | None = None,
    scale: float | None = None,
    window_size: int | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> str:
    """Route by metadata so future tokens cannot affect earlier outputs."""
    if not isinstance(q, torch.Tensor) or q.ndim != 4 or not q.is_cuda or not _is_bw1000(q.device.index):
        return "official_fallback"
    if cu_seqlens is not None:
        return "hygon_varlen"
    if _DEBUG_ASSERTS or any(x is not None for x in (g_scalar, sink_bias, window_size)):
        return "official_fallback"
    if any(type(x) is not torch.Tensor for x in (q, k, v, g)):
        return "official_fallback"
    if q.device.index != torch.cuda.current_device() or k.ndim != 4 or k.shape[2] not in (2, 8):
        return "official_fallback"
    t, h = q.shape[1], k.shape[2]
    short = 256 <= t <= 1024
    if not (short or t == 2048 or 4096 <= t <= 8192):
        return "official_fallback"
    if q.dtype not in (torch.bfloat16, torch.float16) or (scale is not None and type(scale) is not float):  # noqa: E721
        return "official_fallback"
    if not parallel_fwd.can_launch(short, t, q.dtype):
        return "official_fallback"

    # Raw compiled launchers specialize for dense, aligned, 32-bit-addressable inputs.
    grad_enabled = torch.is_grad_enabled()
    for tensor, heads in ((q, 8), (k, h), (v, h), (g, 8)):
        if (
            tensor.shape != (1, t, heads, 64)
            or tensor.device != q.device
            or tensor.dtype != q.dtype
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or (grad_enabled and tensor.requires_grad)
            or tensor.is_neg()
            or tensor.data_ptr() % 16
            or tensor.untyped_storage().nbytes() > 2**31 - 1
        ):
            return "official_fallback"
    return "hygon_short" if short else "hygon_dense"


def parallel_wall_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    *,
    g_scalar: torch.Tensor | None = None,
    sink_bias: torch.Tensor | None = None,
    scale: float | None = None,
    window_size: int | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> torch.Tensor:
    _LAST_ROUTE.set(None)
    route = select_route(q, k, v, g, g_scalar=g_scalar, sink_bias=sink_bias, scale=scale,
                         window_size=window_size, cu_seqlens=cu_seqlens)
    if route in ("hygon_short", "hygon_dense"):
        out = parallel_fwd.dense_forward(
            q, k, v, g, 0.125 if scale is None else scale, short=route == "hygon_short",
        )
    else:
        if any(t.ndim != 4 or t.device != q.device for t in (q, k, v, g)):
            raise ValueError("q, k, v, g must have rank four and be on the same device")
        if g.shape != q.shape or k.shape[:2] != q.shape[:2] or v.shape[:3] != k.shape[:3]:
            raise ValueError("Incompatible q, k, v, g shapes")
        if k.shape[-1] != q.shape[-1] or not k.shape[2] or q.shape[2] % k.shape[2]:
            raise ValueError("q and k require matching dimensions and HQ divisible by H")
        out = _WallAttention.apply(
            q, k, v, g, g_scalar, sink_bias, q.shape[-1] ** -0.5 if scale is None else scale,
            window_size, cu_seqlens,
        )
    _LAST_ROUTE.set(route)
    return out
