# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

from flag_attn.FLA.wall_attn.decode import build_wall_kv_cache as _reference_cache

from .parallel_fwd import _launcher_reuse_allowed


@triton.jit
def _build_cache(K, Prefix, Keys, Anchors, T, NC, H: tl.constexpr, HQ: tl.constexpr,
                 D: tl.constexpr, C: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    bh = tl.program_id(1)
    batch, head = bh // HQ, bh % HQ
    kh = head // (HQ // H)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    mask = (t[:, None] < T) & (d[None, :] < D)
    base = batch.to(tl.int64) * T
    key = ((base + t[:, None]) * H + kh) * D + d[None, :]
    pos = ((base + t[:, None]) * HQ + head) * D + d[None, :]
    anchor = ((base + t[:, None] // C * C) * HQ + head) * D + d[None, :]
    k = tl.load(K + key, mask, other=0.).to(tl.float32)
    p = tl.load(Prefix + pos, mask, other=0.)
    r = tl.load(Prefix + anchor, mask, other=0.)
    tl.store(Keys + pos, k * tl.exp2(r - p), mask)
    dst = ((batch.to(tl.int64) * NC + t[:, None] // C) * HQ + head) * D + d[None, :]
    tl.store(Anchors + dst, r, mask & (t[:, None] % C == 0))


def build_wall_kv_cache(
    k: torch.Tensor,
    g_cumsum: torch.Tensor,
    chunk_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-query-head keys and chunk-start anchors in log2 units."""
    if k.ndim != 4 or g_cumsum.ndim != 4:
        raise ValueError("k and g_cumsum must be rank-four tensors")
    b, t, h, d = k.shape
    hq = g_cumsum.shape[2]
    if g_cumsum.shape != (b, t, hq, d) or not h or not hq or hq % h:
        raise ValueError("k and g_cumsum require matching B, T, D and HQ divisible by H")
    if k.device != g_cumsum.device or chunk_size <= 0:
        raise ValueError("cache inputs must share a device and chunk_size must be positive")
    dtype = k.dtype if out_dtype is None else out_dtype
    if (
        not k.is_cuda or g_cumsum.dtype != torch.float32
        or k.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not (b and t and 0 < d <= 256)
        or (torch.is_grad_enabled() and (k.requires_grad or g_cumsum.requires_grad))
    ):
        return _reference_cache(k, g_cumsum, chunk_size, out_dtype=out_dtype)
    nc = triton.cdiv(t, chunk_size)
    keys = k.new_empty((b, t, hq, d), dtype=dtype)
    anchors = g_cumsum.new_empty((b, nc, hq, d))
    bt = 16
    with torch.cuda.device(k.device):
        _build_cache[(triton.cdiv(t, bt), b * hq)](
            k.resolve_neg().contiguous(), g_cumsum.resolve_neg().contiguous(), keys, anchors,
            t, nc, h, hq, d, chunk_size, triton.next_power_of_2(d), bt, num_warps=4, num_stages=1,
        )
    return keys, anchors


@triton.jit(do_not_specialize=["T_kv", "NC"])
def parallel_wall_attn_decode_kernel(
    Q, Keys, V, Prefix, Anchors, Scalar, Sink, Out, LSE, scale, T_q, T_kv, NC,
    H: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
    C: tl.constexpr, BT: tl.constexpr, BS: tl.constexpr, BK: tl.constexpr,
    BV: tl.constexpr, SPLITS: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950216
    NV: tl.constexpr = tl.cdiv(DV, BV)
    bh, tile, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    batch, head = (bh // HQ).to(tl.int64), bh % HQ
    kv_head = head // (HQ // H)
    rows = tile // NV * BT + tl.arange(0, BT)
    d = tl.arange(0, BK)
    dv = tile % NV * BV + tl.arange(0, BV)
    row = (batch * T_q + rows) * HQ + head
    q_idx = row[:, None] * D + d[None, :]
    q_mask = (rows[:, None] < T_q) & (d[None, :] < D)
    q = tl.load(Q + q_idx, q_mask, other=0.)
    p = tl.load(Prefix + q_idx, q_mask, other=0.).to(tl.float32)
    if Scalar is not None:
        tail = (batch + 1) * T_kv - T_q
        sq = tl.load(Scalar + (tail + rows) * HQ + head, rows < T_q, other=0.).to(tl.float32)

    # Partition on anchor boundaries. Every query attends to the full supplied cache.
    chunks = tl.cdiv(T_kv, C)
    start = chunks * part // SPLITS
    stop = chunks * (part + 1) // SPLITS
    maximum = tl.full((BT,), -float("inf"), tl.float32)
    denom = tl.zeros((BT,), tl.float32)
    acc = tl.zeros((BT, BV), tl.float32)
    for block in range(start, stop):
        anchor = ((batch * NC + block) * HQ + head) * D
        r = tl.load(Anchors + anchor + d, d < D, other=0.).to(tl.float32)
        scaled = (q.to(tl.float32) * tl.exp2(p - r[None, :])).to(q.dtype)
        for sub in range(0, C, BS):
            offset = sub + tl.arange(0, BS)
            col = block * C + offset
            valid = (offset < C) & (col < T_kv)
            token = batch * T_kv + col
            k_idx = (token * HQ + head)[:, None] * D + d[None, :]
            v_idx = (token * H + kv_head)[:, None] * DV + dv[None, :]
            k = tl.load(Keys + k_idx, valid[:, None] & (d[None, :] < D), other=0.)
            v = tl.load(V + v_idx, valid[:, None] & (dv[None, :] < DV), other=0.)
            if BT == 1:
                scores = tl.sum(k.to(tl.float32) * scaled.to(tl.float32), 1)[None, :]
            elif scaled.dtype == k.dtype:
                scores = tl.dot(scaled, tl.trans(k))
            else:
                scores = tl.dot(scaled.to(tl.float32), tl.trans(k.to(tl.float32)))
            scores = scores * scale * LOG2E
            if Scalar is not None:
                sk = tl.load(Scalar + token * HQ + head, valid, other=0.).to(tl.float32)
                scores += sq[:, None] - sk[None, :]
            scores = tl.where(valid[None, :], scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            ref = tl.where(new_max == -float("inf"), 0., new_max)
            alpha = tl.exp2(maximum - ref)
            weights = tl.exp2(scores - ref[:, None])
            denom = denom * alpha + tl.sum(weights, 1)
            w = weights.to(v.dtype)
            if BT == 1:
                update = tl.sum(tl.trans(w).to(tl.float32) * v.to(tl.float32), 0)[None, :]
            else:
                update = tl.dot(w, v)
            acc = acc * alpha[:, None] + update
            maximum = new_max

    mask = (rows[:, None] < T_q) & (dv[None, :] < DV)
    if SPLITS == 1:
        if Sink is not None:
            maximum = tl.where(maximum == -float("inf"), 0., maximum)
            denom += tl.exp2(tl.load(Sink + head).to(tl.float32) * LOG2E - maximum)
        tl.store(Out + row[:, None] * DV + dv[None, :], acc / denom[:, None], mask)
        if tile % NV == 0:
            tl.store(LSE + row, maximum + tl.log2(denom), rows < T_q)
    else:
        base = (row * SPLITS + part) * (DV + 2)
        tl.store(Out + base[:, None] + dv[None, :], acc, mask)
        if tile % NV == 0:
            tl.store(Out + base + DV, maximum, rows < T_q)
            tl.store(Out + base + DV + 1, denom, rows < T_q)


@triton.jit
def _merge_decode(Parts, Sink, Out, LSE, HQ: tl.constexpr, DV: tl.constexpr,
                  BV: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    dv = tl.program_id(1) * BV + tl.arange(0, BV)
    base = (row * SPLITS + tl.arange(0, SPLITS)) * (DV + 2)
    maxima = tl.load(Parts + base + DV)
    sums = tl.load(Parts + base + DV + 1)
    acc = tl.load(Parts + base[:, None] + dv[None, :], dv[None, :] < DV, other=0.)
    maximum = tl.max(maxima, 0)
    ref = tl.where(maximum == -float("inf"), 0., maximum)
    ratios = tl.exp2(maxima - ref)
    denom = tl.sum(sums * ratios, 0)
    # The sink belongs to the entire cache and must be counted exactly once.
    if Sink is not None:
        maximum = ref
        denom += tl.exp2(tl.load(Sink + row % HQ).to(tl.float32) * 1.4426950216 - maximum)
    total = tl.sum(acc * ratios[:, None], 0)
    tl.store(Out + row * DV + dv, total / denom, dv < DV)
    if tl.program_id(1) == 0:
        tl.store(LSE + row, maximum + tl.log2(denom))


@lru_cache(maxsize=32)
def _decode_launchers(device, dtype, grid, meta, tq, warps, use_scalar, use_sink):
    # T_kv and NC stay dynamic as the cache grows between decode steps.
    x = torch.empty(16, device=device, dtype=dtype)
    p = torch.empty(16, device=device, dtype=torch.float32)
    scalar = p if use_scalar else None
    sink = p if use_sink else None
    _, hq, _, dv, _, _, _, _, bv, splits = meta
    compiled = parallel_wall_attn_decode_kernel.warmup(
        x, x, x, p, p, scalar, sink, x if splits == 1 else p, p, 0.125, tq, 129, 3,
        *meta, grid=grid, num_warps=warps, num_stages=1,
    )
    merge = None
    if splits > 1:
        merge_grid = (grid[0] * tq, grid[1], 1)
        merge = _merge_decode.warmup(
            p, sink, x, p, hq, dv, bv, splits,
            grid=merge_grid, num_warps=1, num_stages=1,
        )[merge_grid]
    return compiled[grid], merge


def _can_reuse_decode(q, v, p, k, r, scalar, sink):
    return (
        triton.__version__ in ("3.6.0", "3.7.0")
        and not getattr(parallel_wall_attn_decode_kernel, "pre_run_hooks", True)
        and not getattr(_merge_decode, "pre_run_hooks", True)
        and q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16)
        and p.dtype == r.dtype == torch.float32
        and (scalar is None or scalar.dtype == torch.float32)
        and (sink is None or sink.dtype == torch.float32)
        and _launcher_reuse_allowed()
        and all(type(x) is torch.Tensor and x.data_ptr() % 16 == 0 and x.untyped_storage().nbytes() < 2**31
                for x in (q, v, p, k, r, scalar, sink) if x is not None)
    )


def _split_count(t, c, workgroups):
    # Amortize the merge and target up to two workgroups per CU on gfx936.
    if t < 1024:
        return 1
    splits = 1
    while splits < 32 and splits * workgroups < 160 and t >= max(512, 2 * c) * splits:
        splits *= 2
    return splits


def parallel_wall_attn_decode(
    q: torch.Tensor,
    v: torch.Tensor,
    p_curr: torch.Tensor,
    k_tilde: torch.Tensor,
    r_cache: torch.Tensor,
    sink_bias: torch.Tensor | None,
    scale: float,
    cache_chunk_size: int,
    g_scalar_cumsum: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (output, log2 LSE) for queries attending to the supplied cache."""
    if any(x.ndim != 4 for x in (q, v, p_curr, k_tilde, r_cache)):
        raise ValueError("q, v, p_curr, k_tilde and r_cache must be rank-four tensors")
    b, tq, hq, d = q.shape
    bv, t, h, value_dim = v.shape
    c, nc = cache_chunk_size, r_cache.shape[1]
    if bv != b or not h or not hq or hq % h or not (0 < d <= 256):
        raise ValueError("decode requires matching batch sizes, HQ divisible by H and 0 < K <= 256")
    if p_curr.shape != q.shape or k_tilde.shape != (b, t, hq, d):
        raise ValueError("p_curr or k_tilde shape does not match the query and cache")
    if c <= 0 or r_cache.shape != (b, nc, hq, d) or nc * c < t:
        raise ValueError("r_cache must cover every KV chunk")
    if sink_bias is not None and sink_bias.shape != (hq,):
        raise ValueError("sink_bias must have shape [HQ]")
    if g_scalar_cumsum is not None and (g_scalar_cumsum.shape != (b, t, hq) or tq > t):
        raise ValueError("g_scalar_cumsum must cover the KV cache and the query tail")
    inputs = (q, v, p_curr, k_tilde, r_cache, g_scalar_cumsum)
    if any(x is not None and x.device != q.device for x in (*inputs, sink_bias)):
        raise ValueError("decode tensors must be on the same device")
    if any(x is not None and x.stride(-1) != 1 for x in inputs):
        raise ValueError("decode tensors must be contiguous in the last dimension")

    # A unit inner stride can still leave gaps between rows.
    q, v, p_curr, k_tilde, r_cache, g_scalar_cumsum, sink_bias = (
        x.resolve_neg().contiguous() if x is not None else None for x in (*inputs, sink_bias)
    )
    out = v.new_empty((b, tq, hq, value_dim))
    lse = q.new_empty((b, tq, hq), dtype=torch.float32)
    bt = 1 if tq == 1 else 16
    bk = max(16, triton.next_power_of_2(d))
    bs = min(32 if bk >= 256 else 64, max(16, triton.next_power_of_2(c)))
    block_v = min(64, max(16, triton.next_power_of_2(value_dim)))
    warps = 1 if bt == 1 and d <= 32 else 2
    with torch.cuda.device(q.device):
        reuse = 0 < tq <= bt and type(scale) is float and _can_reuse_decode(  # noqa: E721
            q, v, p_curr, k_tilde, r_cache, g_scalar_cumsum, sink_bias,
        )
        while True:
            nv = triton.cdiv(value_dim, block_v)
            tiles = triton.cdiv(tq, bt) * nv
            splits = _split_count(t, c, b * hq * tiles)
            grid = (b * hq, tiles, splits)
            meta = (h, hq, d, value_dim, c, bt, bs, bk, block_v, splits)
            dst = out if splits == 1 else lse.new_empty((b, tq, hq, splits, value_dim + 2))
            args = (q, k_tilde, v, p_curr, r_cache, g_scalar_cumsum, sink_bias, dst, lse, scale, tq, t, nc)
            try:
                if reuse:
                    launch, merge = _decode_launchers(
                        q.device, q.dtype, grid, meta, tq, warps, g_scalar_cumsum is not None, sink_bias is not None,
                    )
                    stream = triton.runtime.driver.active.get_current_stream(q.device.index)
                    launch(*args, *meta, stream=stream)
                    if merge is not None:
                        merge(dst, sink_bias, out, lse, hq, value_dim, block_v, splits, stream=stream)
                else:
                    parallel_wall_attn_decode_kernel[grid](*args, *meta, num_warps=warps, num_stages=1)
                    if splits > 1:
                        _merge_decode[(b * tq * hq, nv)](
                            dst, sink_bias, out, lse, hq, value_dim, block_v, splits, num_warps=1, num_stages=1,
                        )
                return out, lse
            except OutOfResources:
                if block_v <= 16:
                    raise
                block_v //= 2
