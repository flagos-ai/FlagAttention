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

"""Paged relative attention on Hygon BW1000."""

from __future__ import annotations

import os
from collections import namedtuple
from functools import partial

import torch
import triton
import triton.language as tl

from flag_attn.inkling_fa4.inkling_fa4_rel_attention import _validate_inputs

from .launch_configs import MERGE_WAVES, get_launch_config

_TLE_REASON = "the selected device has no Inkling FA4 TLE implementation"


def tle_available() -> tuple[bool, str]:
    return False, _TLE_REASON


def _unsupported_tle(*args, **kwargs):
    raise RuntimeError(_TLE_REASON)


def _select(name):
    selected = (name or os.getenv("INKLING_FA4_BACKEND", "auto")).strip().lower()
    if selected in ("auto", "triton", "base"):
        return inkling_fa4_rel_attention_triton
    if selected in ("tle", "triton_tle", "triton-tle"):
        return _unsupported_tle
    raise ValueError(
        f"unknown Inkling FA4 backend={selected!r}; "
        "choose from auto, base, tle, triton, triton-tle, triton_tle"
    )


def get_backend(name: str | None = None):
    impl = _select(name)
    if impl is _unsupported_tle:
        raise ImportError(f"Inkling FA4 TLE unavailable: {_TLE_REASON}")
    return impl


def inkling_fa4_rel_attention_triton(*args, **kwargs) -> torch.Tensor:
    return inkling_fa4_rel_attention(*args, backend="triton", **kwargs)


def _window(causal, window):
    left, right = window
    if causal:
        right = 0
    # A mixed -1 is a signed bound whenever the interval is non-empty.
    if left + right >= 0:
        return False, True, left, right
    return bool(causal), False, 0, 0


_guards = getattr(getattr(torch._C, "_dynamo", None), "guards", None)
_tensor_guards = getattr(_guards, "TensorGuards", None)
_supports_cache = (
    _tensor_guards is not None
    and torch.__version__.startswith("2.13.")
    and triton.__version__ in ("3.6.0", "3.7.0")
)

_Meta = namedtuple(
    "_Meta",
    "SQ SK SV SR SO ST "
    "H HK PAGE DQ DV BQ BV "
    "EXTENT CAUSAL LOCAL LEFT RIGHT "
    "SPLITS PITCH M N SUM_LANES SMALL_TABLE FULL_BIAS",
)
_Plan = namedtuple("_Plan", "check launch meta spans get_stream reduction")

_plans = {}
_current_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)


def _can_reuse_launcher():
    try:
        knobs = triton.knobs
        runtime = knobs.runtime
        return (
            not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and not runtime.interpret
            and not runtime.debug
            and not runtime.override_arch
            and not runtime.jit_cache_hook
            and not runtime.jit_post_compile_hook
            and not knobs.compilation.instrumentation_mode
            and not _paged_kernel.pre_run_hooks
            and not _merge_kernel.pre_run_hooks
            and not runtime.launch_enter_hook.calls
            and not runtime.launch_exit_hook.calls
        )
    except AttributeError:
        return False


def _bind(kernel, grid, *args, **options):
    compiled = kernel.warmup(*args, grid=grid, **options)
    if hasattr(compiled, "result"):
        compiled = compiled.result()
    return compiled[grid]


def _make_plan(
    tensors,
    max_q,
    flags,
    extent,
    splits,
    scale,
    spans,
):
    cacheable = spans is not None
    q, k, v, _, out, table, lengths, _ = tensors
    tokens, heads, dq = q.shape
    page, kv_heads, dv = k.shape[1], k.shape[2], v.shape[3]

    cfg = get_launch_config(
        max_q,
        lengths.numel(),
        tokens,
        heads,
        kv_heads,
        table.shape[1],
        page,
        dq,
        dv,
        splits,
        allow_v_tiles=cacheable,
    )

    meta = _Meta(
        *(t.stride() for t in tensors[:6]),
        heads,
        kv_heads,
        page,
        dq,
        dv,
        cfg.q_width,
        cfg.v_width,
        extent,
        *flags,
        splits,
        cfg.pitch,
        cfg.tile_q,
        cfg.tile_k,
        cfg.sum_lanes,
        cacheable and table.shape[1] <= 32,
        page * table.shape[1] <= extent,
    )

    guard = None
    if cacheable and tokens * heads * cfg.pitch < 2**29:
        try:
            guard = _tensor_guards(
                *tensors,
                dynamic_dims_sizes=None,
                dynamic_dims_strides=None,
            ).check
        except (AttributeError, TypeError):
            pass

    def launcher(kernel, grid, *args, **opts):
        if guard is None:
            return partial(kernel[grid], **opts)
        return _bind(kernel, grid, *args, **opts)

    split_kv = cfg.merge_grid is not None
    scratch = torch.float32 if split_kv else out
    launch = launcher(
        _paged_kernel,
        cfg.grid,
        *tensors,
        scratch,
        scale,
        meta,
        num_warps=cfg.waves,
        num_stages=cfg.stages,
    )

    reduction = None
    if split_kv:
        args = (
            out.stride(),
            heads,
            dv,
            cfg.v_width,
            splits,
            triton.next_power_of_2(splits),
            cfg.pitch,
        )
        merge = launcher(
            _merge_kernel,
            cfg.merge_grid,
            scratch,
            out,
            *args,
            num_warps=MERGE_WAVES,
        )
        reduction = merge, args, (tokens * heads, cfg.pitch)

    get_stream = (
        triton.runtime.driver.active.get_current_stream
        if guard is not None
        else None
    )
    return _Plan(
        guard,
        launch,
        meta,
        spans,
        get_stream,
        reduction,
    )


# Resolve explicit backend errors even for capability probes without tensor arguments.
_MISSING = object()


def inkling_fa4_rel_attention(
    q: torch.Tensor = _MISSING,
    key_cache: torch.Tensor = _MISSING,
    value_cache: torch.Tensor = _MISSING,
    *,
    block_table: torch.Tensor = _MISSING,
    cache_seqlens: torch.Tensor = _MISSING,
    cu_seqlens_q: torch.Tensor = _MISSING,
    max_seqlen_q: int = _MISSING,
    softmax_scale: float = _MISSING,
    causal: bool = _MISSING,
    window_size: tuple[int, int] = _MISSING,
    rel_extent: int = _MISSING,
    rel_logits: torch.Tensor = _MISSING,
    num_splits: int = 1,
    out: torch.Tensor | None = None,
    backend: str | None = None,
) -> torch.Tensor:
    """Run paged relative attention with the requested KV split count."""
    if _select(backend) is _unsupported_tle:
        return _unsupported_tle()

    if (
        q is _MISSING
        or key_cache is _MISSING
        or value_cache is _MISSING
        or block_table is _MISSING
        or cache_seqlens is _MISSING
        or cu_seqlens_q is _MISSING
        or max_seqlen_q is _MISSING
        or softmax_scale is _MISSING
        or causal is _MISSING
        or window_size is _MISSING
        or rel_extent is _MISSING
        or rel_logits is _MISSING
    ):
        raise TypeError("missing required Inkling attention argument")

    key = None
    plan = None

    # Exact types prevent cache collisions between bool and int keys.
    if (
        _supports_cache
        and type(q) is torch.Tensor
        and q.is_cuda
        and type(max_seqlen_q) is int  # noqa: E721
        and type(rel_extent) is int  # noqa: E721
        and type(num_splits) is int  # noqa: E721
        and type(softmax_scale) is float  # noqa: E721
        and type(causal) is bool  # noqa: E721
        and type(window_size) is tuple
        and len(window_size) == 2
        and type(window_size[0]) is int  # noqa: E721
        and type(window_size[1]) is int  # noqa: E721
        and _can_reuse_launcher()
    ):
        key = (
            _current_device(),
            max_seqlen_q,
            causal,
            window_size,
            rel_extent,
            num_splits,
        )
        plan = _plans.get(key)

    if out is None and q.ndim == 3 and value_cache.ndim == 4:
        out = torch.empty(
            (*q.shape[:2], value_cache.shape[3]),
            dtype=q.dtype,
            device=q.device,
        )

    tensors = (
        q,
        key_cache,
        value_cache,
        rel_logits,
        out,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
    )

    if plan is not None and (out is None or not plan.check(*tensors)):
        plan = None

    if plan is None:
        _validate_inputs(
            q=q,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            window_size=window_size,
            rel_extent=rel_extent,
            rel_logits=rel_logits,
            num_splits=num_splits,
            out=out,
        )

        if cache_seqlens.numel() == 0 or q.shape[0] == 0:
            with torch.no_grad():
                return out.zero_()
        if max_seqlen_q == 0:
            raise ValueError("max_seqlen_q must be positive for non-empty q")

        if key is not None and not all(
            type(t) is torch.Tensor
            and t.device.index == key[0]
            and t.is_contiguous()
            and t.numel() < 2**29
            for t in tensors
        ):
            key = None

    # Tensor guards fix byte lengths, but a new view can change alignment or alias the output.
    spans = None
    if key is not None:
        qa, ka, va = (
            q.data_ptr(),
            key_cache.data_ptr(),
            value_cache.data_ptr(),
        )
        ra, oa = (
            rel_logits.data_ptr(),
            out.data_ptr(),
        )
        ba, la, ca = (
            block_table.data_ptr(),
            cache_seqlens.data_ptr(),
            cu_seqlens_q.data_ptr(),
        )

        spans = (
            plan.spans
            if plan is not None
            else tuple(t.nbytes for t in tensors[:5])
        )
        qs, ks, vs, rs, out_bytes = spans
        end = oa + out_bytes

        if (
            (qa | ka | va | ra | oa | ba | la | ca) & 15
            or (qa < end and oa < qa + qs)
            or (ka < end and oa < ka + ks)
            or (ra < end and oa < ra + rs)
            or (va < end and oa < va + vs)
        ):
            plan = spans = None

    if plan is None:
        plan = _make_plan(
            tensors,
            max_seqlen_q,
            _window(causal, window_size),
            rel_extent,
            num_splits,
            softmax_scale,
            spans,
        )
        if plan.check is not None:
            if key not in _plans and len(_plans) >= 128:
                _plans.clear()
            _plans[key] = plan

    guard, launch, meta, _, get_stream, reduction = plan
    output = out if guard is None else oa
    scratch = (
        output
        if reduction is None
        else torch.empty(reduction[2], dtype=torch.float32, device=out.device)
    )

    if guard is None:
        launch(*tensors, scratch, softmax_scale, meta)
    else:
        launch(
            qa,
            ka,
            va,
            ra,
            oa,
            ba,
            la,
            ca,
            scratch,
            softmax_scale,
            meta,
            stream=get_stream(key[0]),
        )

    if reduction is not None:
        merge, params, _ = reduction
        merge(scratch, output, *params)

    return out


@triton.jit
def _row_mass(weights, M: tl.constexpr, LANES: tl.constexpr):
    # Match the portable FP32 reduction tree, including (wave0 + wave2) + (wave1 + wave3).
    groups = tl.sum(tl.reshape(weights, (M, 8 // LANES, 4, LANES)), 1)
    sums = tl.sum(groups, 2)
    pairs = tl.sum(tl.reshape(sums, (M, 2, 2)), 1)
    return tl.sum(pairs, 1)


@triton.jit
def _relative_bias(
    Bias,
    bias_base,
    pos,
    key,
    live,
    valid,
    stage: tl.constexpr,
    META: tl.constexpr,
):
    distance = pos[:, None] - key[None, :]
    bias_ptr = Bias + bias_base[:, None] + distance * META.SR[2]
    visible = live[:, None] & valid[None, :]
    if stage == 0 and META.FULL_BIAS:
        bias = tl.load(bias_ptr)
    elif stage == 0:
        bias = tl.load(bias_ptr, live[:, None] & (distance < META.EXTENT), 0.0)
    else:
        if META.CAUSAL:
            visible &= distance >= 0
        elif META.LOCAL:
            visible &= (distance <= META.LEFT) & (distance >= -META.RIGHT)
        use_bias = visible & (distance >= 0) & (distance < META.EXTENT)
        bias = tl.load(bias_ptr, use_bias, 0.0)
    return bias, visible


@triton.jit
def _paged_kernel(
    Q,
    K,
    V,
    Bias,
    Out,
    Table,
    Lengths,
    Cu,
    Work,
    scale,
    META: tl.constexpr,
):
    M: tl.constexpr = META.M
    N: tl.constexpr = META.N
    BV: tl.constexpr = META.BV
    BQ: tl.constexpr = META.BQ
    SUM_LANES: tl.constexpr = META.SUM_LANES
    group: tl.constexpr = META.H // META.HK

    PREFIX: tl.constexpr = SUM_LANES != 0 and META.CAUSAL
    FULL_PREFIX: tl.constexpr = PREFIX and BV == META.DV
    TWO_PAGES: tl.constexpr = META.PAGE == 16 and N == 32
    PACK_V: tl.constexpr = (
        FULL_PREFIX
        and META.SMALL_TABLE
        and TWO_PAGES
        and BV == 128
    )

    batch_head = tl.program_id(0)
    tile = tl.program_id(1)
    batch = batch_head // META.HK
    kh = batch_head % META.HK

    first_q = tl.load(Cu + batch)
    nq = tl.load(Cu + batch + 1) - first_q
    nk = tl.load(Lengths + batch)
    active_tiles = tl.cdiv(nq * group, M)
    if tile >= active_tiles:
        return

    if META.CAUSAL or META.LOCAL:
        if FULL_PREFIX:
            # Reverse alternate bands to balance causal spans across the 80 CUs on BW1000.
            BAND: tl.constexpr = 72 if PACK_V else 64
            band = tile // BAND
            start = band * BAND
            last_tile = tl.minimum(active_tiles, start + BAND) - 1
            tile = tl.where(band % 2 == 1, last_tile - (tile - start), tile)
        tile = active_tiles - 1 - tile

    base = tile * M
    packed = base + tl.arange(0, M)
    live = packed < nq * group
    if PREFIX and META.FULL_BIAS:
        # Unmasked prefix bias loads need a valid address even for padded rows.
        packed = tl.minimum(packed, nq * group - 1)

    token = first_q + packed // group
    head = kh * group + packed % group
    pos = nk - nq + packed // group
    lo = tl.arange(0, BQ)
    col = tl.arange(0, BV)
    if BV < META.DV:
        col += tl.program_id(2) * BV

    q_offset = token * META.SQ[0] + head * META.SQ[1]
    query = tl.load(
        Q + q_offset[:, None] + lo[None, :] * META.SQ[2],
        live[:, None] & (lo[None, :] < META.DQ),
        0.0,
    )

    # Partition before window pruning to preserve the original KV split boundaries.
    blocks = tl.cdiv(nk, N)
    if META.SPLITS == 1:
        begin, end = 0, blocks
    else:
        part = tl.program_id(2)
        per_part = tl.cdiv(blocks, META.SPLITS)
        begin = part * per_part
        end = tl.minimum(begin + per_part, blocks)

    if META.CAUSAL or META.LOCAL:
        last = tl.minimum(nq - 1, (base + M - 1) // group) + nk - nq
        stop = tl.maximum(0, last + META.RIGHT + 1)
        end = tl.minimum(end, tl.cdiv(stop, N))
    if META.LOCAL:
        start = tl.maximum(0, base // group + nk - nq - META.LEFT)
        begin = tl.maximum(begin, start // N)

    peak = tl.full((M,), -float("inf"), tl.float32)
    mass = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, BV), tl.float32)
    lane = tl.arange(0, N)

    if PACK_V:
        pi = tl.arange(0, 32)
        table_ptr = Table + batch * META.ST[0] + pi * META.ST[1]
        npage = tl.cdiv(nk, META.PAGE)
        pages = tl.load(table_ptr, pi < npage, 0)
        # Transpose tokens within each page and apply the same permutation to the tail mask.
        v_lane = lane // 16 * 16 + (lane % 4) * 4 + lane % 16 // 4
    bias_base = token * META.SR[0] + head * META.SR[1]

    # Only whole blocks visible to the earliest query can skip the causal mask.
    cut = begin
    if PREFIX:
        cut = tl.maximum(begin, tl.minimum(end, (base // group + nk - nq + 1) // N))

    for stage in tl.static_range(0 if PREFIX else 1, 2):
        if stage == 0:
            start_block, stop_block = begin, cut
        else:
            start_block, stop_block = cut, end

        for block in tl.range(
            start_block,
            stop_block,
            num_stages=1 if PREFIX and stage == 1 else None,
        ):
            key = block * N + lane
            valid = tl.full((N,), True, tl.int1) if stage == 0 else key < nk

            if PACK_V:
                page = tl.gather(pages, 2 * block + lane // META.PAGE, axis=0)
            elif TWO_PAGES:
                table = Table + batch * META.ST[0] + (2 * block) * META.ST[1]
                low = tl.load(table)
                if stage == 0:
                    high = tl.load(table + META.ST[1])
                else:
                    high = tl.load(table + META.ST[1], block * N + 16 < nk, 0)
                page = tl.where(lane < 16, low, high)
            else:
                page = tl.load(
                    Table + batch * META.ST[0] + (key // META.PAGE) * META.ST[1],
                    valid,
                    0,
                )

            offset = key % META.PAGE
            k_addr = (
                page.to(tl.int64) * META.SK[0]
                + offset * META.SK[1]
                + kh * META.SK[2]
            )

            v_offset = v_lane % META.PAGE if PACK_V else offset
            v_addr = (
                page.to(tl.int64) * META.SV[0]
                + v_offset * META.SV[1]
                + kh * META.SV[2]
            )

            # Only packed V uses bias-first loading. Other layouts need QK first for bitwise parity.
            if PACK_V:
                bias, visible = _relative_bias(
                    Bias,
                    bias_base,
                    pos,
                    key,
                    live,
                    valid,
                    stage,
                    META,
                )

            keys = tl.load(
                K + k_addr[None, :] + lo[:, None] * META.SK[3],
                valid[None, :] & (lo[:, None] < META.DQ),
                0.0,
            )

            if PACK_V:
                v_ptr = V + v_addr[:, None] + col[None, :] * META.SV[3]
                if stage == 0:
                    raw = tl.load(v_ptr)
                else:
                    raw = tl.load(v_ptr, v_lane[:, None] < nk - block * N, 0.0)
                # Restore key order for the dot and keep V columns grouped until the final store.
                tiles = tl.reshape(raw, (2, 4, 4, 16, 8))
                values = tl.reshape(tl.permute(tiles, 0, 2, 1, 4, 3), (N, BV))

            score = tl.dot(query, keys).to(tl.float32) * scale
            if not PACK_V:
                bias, visible = _relative_bias(
                    Bias,
                    bias_base,
                    pos,
                    key,
                    live,
                    valid,
                    stage,
                    META,
                )

            logits = (score + bias.to(tl.float32)) * 1.4426950408889634
            if stage != 0:
                logits = tl.where(visible, logits, -float("inf"))

            updated = tl.maximum(peak, tl.max(logits, axis=1))
            safe_peak = tl.where(updated == -float("inf"), 0.0, updated)
            rescale = tl.where(peak == -float("inf"), 0.0, tl.exp2(peak - safe_peak))
            weights = tl.exp2(logits - safe_peak[:, None])
            if SUM_LANES:
                block_mass = _row_mass(weights, M, SUM_LANES)
            else:
                block_mass = tl.sum(weights, axis=1)
            mass = mass * rescale + block_mass

            if not PACK_V:
                values = tl.load(
                    V + v_addr[:, None] + col[None, :] * META.SV[3],
                    valid[:, None] & (col[None, :] < META.DV),
                    0.0,
                )
            acc = acc * rescale[:, None]
            acc += tl.dot(weights.to(values.dtype), values).to(tl.float32)
            peak = updated

    if PACK_V:
        acc = tl.reshape(
            tl.permute(tl.reshape(acc, (M, 8, 16)), 0, 2, 1),
            (M, BV),
        )

    keep = live[:, None] & (col[None, :] < META.DV)
    if META.SPLITS == 1:
        out_base = token * META.SO[0] + head * META.SO[1]
        result = acc / tl.where(mass > 0.0, mass, 1.0)[:, None]
        tl.store(
            Out + out_base[:, None] + col[None, :] * META.SO[2],
            result,
            keep,
        )
    else:
        row = (token * META.H + head).to(tl.int64) * META.PITCH
        tl.store(
            Work + row[:, None] + part * META.DV + col[None, :],
            acc,
            keep,
        )
        stats = Work + row + META.SPLITS * META.DV + part
        tl.store(stats, peak, live)
        tl.store(stats + META.SPLITS, mass, live)


@triton.jit
def _merge_kernel(
    Work,
    Out,
    SO: tl.constexpr,
    H: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    SPLITS: tl.constexpr,
    PAD: tl.constexpr,
    PITCH: tl.constexpr,
):
    row = tl.program_id(0)
    start = Work + row.to(tl.int64) * PITCH
    stats = start + SPLITS * DV
    s = tl.arange(0, PAD)
    d = tl.arange(0, BV)

    peaks = tl.load(stats + s, s < SPLITS, -float("inf"))
    max_logit = tl.max(peaks, axis=0)
    origin = tl.where(max_logit == -float("inf"), 0.0, max_logit)
    acc = tl.zeros((BV,), tl.float32)
    mass = 0.0

    for part in tl.static_range(SPLITS):
        peak = tl.load(stats + part)
        denom = tl.load(stats + SPLITS + part)
        factor = tl.where(peak == -float("inf"), 0.0, tl.exp2(peak - origin))
        partial = tl.load(start + part * DV + d, d < DV, 0.0)
        acc += partial * factor
        mass += denom * factor

    result = tl.where(mass > 0.0, acc / tl.where(mass > 0.0, mass, 1.0), 0.0)
    dst = Out + (row // H) * SO[0] + (row % H) * SO[1]
    tl.store(dst + d * SO[2], result, d < DV)
