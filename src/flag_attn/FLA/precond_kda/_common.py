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

"""Shared portable pure-Triton helpers for Preconditioned KDA.

Note: `chunk_gated_delta_rule_fwd_h`, `chunk_gated_delta_rule_bwd_dhu`, and
`chunk_gla_fwd_o_gk` here operate in **log2 space** (`exp2`, `RCP_LN2`), which
matches upstream `fla.ops.precond_kda` and avoids the natural-log `exp`
convention in `flag_attn.FLA.chunk_delta_h`.
"""

from __future__ import annotations

import math
import re

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
    prepare_lens,
)
from flag_attn.FLA.utils import (
    autotune_cache_kwargs,
    get_device_capability,
    is_nvidia_blackwell_device,
    is_nvidia_hopper_device,
)
from flag_attn.utils import check_shared_mem, input_guard

RCP_LN2: float = 1.0 / math.log(2.0)


def _triton_version_tuple() -> tuple[int, int, int]:
    parts = [int(p) for p in re.findall(r"\d+", str(getattr(triton, "__version__", "0.0.0")))[:3]]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _is_triton_above_3_8_0() -> bool:
    return _triton_version_tuple() >= (3, 8, 0)


def _check_shared_mem_arch(arch: str = "none", device_index: int | None = None) -> bool:
    """Return True if device meets shared memory thresholds for arch tier."""
    cap = get_device_capability(device_index)
    if cap is not None:
        if arch == "hopper":
            return cap[0] >= 9
        if arch == "ada":
            return cap >= (8, 9) or cap[0] >= 9
        if arch == "ampere":
            return cap[0] >= 8
    return check_shared_mem(arch, device_index or 0)


def _is_hygon_backend() -> bool:
    try:
        from flag_attn.runtime import device as _fa_device

        return _fa_device.vendor_name == "hygon"
    except Exception:
        return False


def _default_solve_tril_precision(device_index: int | None = None) -> str:
    if _is_hygon_backend():
        return "ieee"
    cap = get_device_capability(device_index)
    if cap is not None and cap[0] >= 8:
        return "tf32x3"
    return "ieee"


def _safe_gate_dot_precision(device_index: int | None = None) -> str:
    if _is_hygon_backend():
        return "ieee"
    cap = get_device_capability(device_index)
    if cap is not None and cap[0] >= 9:
        return "bf16x3"
    return "ieee"


def _is_ascend_backend() -> bool:
    try:
        from flag_attn.runtime import device as _fa_device

        return _fa_device.vendor_name == "ascend"
    except Exception:
        return False


def _get_fwd_h_num_warps() -> list[int]:
    if _is_ascend_backend():
        return [4]
    if is_nvidia_blackwell_device() and not _is_triton_above_3_8_0():
        return [2]
    if is_nvidia_hopper_device():
        return [2, 4]
    return [2, 4, 8]


def _get_bwd_dhu_num_warps() -> list[int]:
    if _is_ascend_backend():
        return [4]
    if is_nvidia_hopper_device():
        return [2, 4]
    return [2, 4, 8]


def get_max_num_splits(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> int:
    lens = prepare_lens(cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens)
    if lens.numel() == 0:
        return 0
    return triton.cdiv(int(lens.max()), chunk_size)


# ---------------------------------------------------------------------------
# Portable Triton math helpers
# ---------------------------------------------------------------------------


@triton.jit
def exp(x):
    return tl.exp(x.to(tl.float32))


@triton.jit
def exp2(x):
    return tl.math.exp2(x.to(tl.float32))


@triton.jit
def unflatten_program_id_2d(X: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    return pid % X, pid // X


@triton.jit
def unflatten_program_id(X: tl.constexpr, Y: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    return pid % X, (pid // X) % Y, pid // (X * Y)


@triton.jit
def _softplus_log1p(x):
    e = tl.exp(x)
    d = 1.0 + e
    return tl.log(d) + (e - (d - 1.0)) / d


@triton.jit
def softplus(x):
    x = x.to(tl.float32)
    pos = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.where(x > 20.0, 0.0, x))))
    neg = _softplus_log1p(tl.where(x < 0.0, x, 0.0))
    return tl.where(x < 0.0, neg, pos)


# ---------------------------------------------------------------------------
# L2 Normalization (portable pure Triton)
# ---------------------------------------------------------------------------


@triton.jit
def _l2norm_fwd_kernel_row(x, y, rstd, eps, D, BD: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    o_d = tl.arange(0, BD)
    mask = o_d < D
    b_x = tl.load(x + i_t * D + o_d, mask=mask, other=0.0).to(tl.float32)
    b_rstd = 1.0 / tl.sqrt(tl.sum(b_x * b_x) + eps)
    tl.store(y + i_t * D + o_d, (b_x * b_rstd).to(y.dtype.element_ty), mask=mask)
    tl.store(rstd + i_t, b_rstd)


@triton.jit
def _l2norm_bwd_kernel_row(y, rstd, dy, dx, D, BD: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    o_d = tl.arange(0, BD)
    mask = o_d < D
    b_y = tl.load(y + i_t * D + o_d, mask=mask, other=0.0).to(tl.float32)
    b_rstd = tl.load(rstd + i_t).to(tl.float32)
    b_dy = tl.load(dy + i_t * D + o_d, mask=mask, other=0.0).to(tl.float32)
    b_dx = b_dy * b_rstd - tl.sum(b_dy * b_y) * b_y * b_rstd
    tl.store(dx + i_t * D + o_d, b_dx.to(dx.dtype.element_ty), mask=mask)


@triton.autotune(
    configs=(
        [triton.Config({"BT": 32}, num_warps=4)]
        if _is_ascend_backend()
        else [triton.Config({"BT": BT}, num_warps=nw) for nw in [1, 2, 4, 8] for BT in [8, 16, 32, 64]]
    ),
    key=["D"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _l2norm_fwd_kernel(x, y, rstd, eps, T, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_x = m_t[:, None] & (o_d[None, :] < D)
    b_x = tl.load(x + o_t[:, None] * D + o_d[None, :], mask=m_x, other=0.0).to(tl.float32)
    b_rstd = 1.0 / tl.sqrt(tl.sum(b_x * b_x, 1) + eps)
    b_y = b_x * b_rstd[:, None]
    tl.store(y + o_t[:, None] * D + o_d[None, :], b_y.to(y.dtype.element_ty), mask=m_x)
    tl.store(rstd + o_t, b_rstd, mask=m_t)


@triton.autotune(
    configs=(
        [triton.Config({"BT": 32}, num_warps=4)]
        if _is_ascend_backend()
        else [triton.Config({"BT": BT}, num_warps=nw) for nw in [1, 2, 4, 8] for BT in [8, 16, 32, 64]]
    ),
    key=["D"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _l2norm_bwd_kernel(y, rstd, dy, dx, T, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_x = m_t[:, None] & (o_d[None, :] < D)
    b_y = tl.load(y + o_t[:, None] * D + o_d[None, :], mask=m_x, other=0.0).to(tl.float32)
    b_rstd = tl.load(rstd + o_t, mask=m_t, other=0.0).to(tl.float32)
    b_dy = tl.load(dy + o_t[:, None] * D + o_d[None, :], mask=m_x, other=0.0).to(tl.float32)
    b_dx = b_dy * b_rstd[:, None] - tl.sum(b_dy * b_y, 1)[:, None] * b_y * b_rstd[:, None]
    tl.store(dx + o_t[:, None] * D + o_d[None, :], b_dx.to(dx.dtype.element_ty), mask=m_x)


def l2norm_fwd(
    x: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_shape_og = x.shape
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    y = torch.empty_like(x_2d, dtype=output_dtype or x_2d.dtype)
    T, D = x_2d.shape
    BD = triton.next_power_of_2(D)
    rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    if D <= 512:
        _l2norm_fwd_kernel[lambda meta: (triton.cdiv(T, meta["BT"]),)](
            x=x_2d, y=y, rstd=rstd, eps=eps, T=T, D=D, BD=BD
        )
    else:
        _l2norm_fwd_kernel_row[(T,)](x=x_2d, y=y, rstd=rstd, eps=eps, D=D, BD=BD, num_warps=4)
    return y.view(x_shape_og), rstd.view(x_shape_og[:-1])


def l2norm_bwd(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    del eps
    y_shape_og = y.shape
    y_2d = y.reshape(-1, y.shape[-1]).contiguous()
    rstd_1d = rstd.reshape(-1).contiguous()
    dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()
    dx = torch.empty_like(y_2d)
    T, D = y_2d.shape
    BD = triton.next_power_of_2(D)
    if D <= 512:
        _l2norm_bwd_kernel[lambda meta: (triton.cdiv(T, meta["BT"]),)](
            y=y_2d, rstd=rstd_1d, dy=dy_2d, dx=dx, T=T, D=D, BD=BD
        )
    else:
        _l2norm_bwd_kernel_row[(T,)](y=y_2d, rstd=rstd_1d, dy=dy_2d, dx=dx, D=D, BD=BD, num_warps=4)
    return dx.view(y_shape_og)


# ---------------------------------------------------------------------------
# Fused gate activation + chunk-local cumsum (vector KDA gate)
# ---------------------------------------------------------------------------


@triton.heuristics(
    {
        "USE_A": lambda args: args["A_log"] is not None,
        "USE_BIAS": lambda args: args["dt_bias"] is not None,
        "USE_SCALE": lambda args: args["scale"] is not None,
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[triton.Config({"BS": BS}, num_warps=nw) for BS in [16, 32, 64] for nw in [2, 4]],
    key=["H", "S", "BT", "IS_VARLEN", "REVERSE", "USE_LOWER_BOUND", "USE_GATE"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gate_cumsum_fwd_vector_kernel(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_GATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_s, i_bh, i_t = unflatten_program_id(tl.cdiv(S, BS), B * H)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + (BT - 1 - tl.arange(0, BT)) if REVERSE else i_t * BT + tl.arange(0, BT)
    o_s = i_s * BS + tl.arange(0, BS)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_g = g + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_o = o + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]

    b_g = tl.load(p_g, mask=m_s, other=0.0).to(tl.float32)
    if USE_GATE:
        if USE_BIAS:
            b_bias = tl.load(dt_bias + i_h * S + o_s, mask=o_s < S, other=0.0).to(tl.float32)
            b_g = b_g + b_bias[None, :]
        if USE_A:
            b_A = exp(tl.load(A_log + i_h).to(tl.float32))
        else:
            b_A = 1.0
        if not USE_LOWER_BOUND:
            b_gate = -b_A * softplus(b_g)
        else:
            b_gate = lower_bound * tl.sigmoid(b_A * b_g)
    else:
        b_gate = b_g
    if REVERSE:
        b_gate = tl.where(m_s, b_gate, 0.0)

    b_o = tl.cumsum(b_gate, axis=0)
    if USE_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_s)


@triton.heuristics(
    {
        "USE_A": lambda args: args["A_log"] is not None,
        "USE_BIAS": lambda args: args["dt_bias"] is not None,
        "USE_SCALE": lambda args: args["scale"] is not None,
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[triton.Config({}, num_warps=nw) for nw in [1, 2, 4]],
    key=["H", "S", "BT", "BS", "IS_VARLEN", "REVERSE", "USE_LOWER_BOUND"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gate_cumsum_bwd_vector_kernel(
    dyg,
    g,
    A_log,
    dt_bias,
    dg,
    dA,
    dbias,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_s, i_bh, i_t = unflatten_program_id(tl.cdiv(S, BS), B * H)
    i_b, i_h = i_bh // H, i_bh % H
    o_s = i_s * BS + tl.arange(0, BS)
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        i_tg = i_b * tl.cdiv(T, BT) + i_t
        bos = i_b * T

    o_t = i_t * BT + (BT - 1 - tl.arange(0, BT)) if REVERSE else i_t * BT + tl.arange(0, BT)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_dyg = dyg + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_g = g + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_dg = dg + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]

    b_dyg = tl.load(p_dyg, mask=m_s, other=0.0).to(tl.float32)
    b_dyg = tl.cumsum(b_dyg, axis=0)
    if USE_SCALE:
        b_dyg *= scale
    b_dyg = tl.where(m_s, b_dyg, 0.0)

    b_g = tl.load(p_g, mask=m_s, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_bias = tl.load(dt_bias + i_h * S + o_s, mask=o_s < S, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_dg = -b_A * (b_dyg * tl.sigmoid(b_g))
        if USE_A:
            b_dA = tl.sum(b_dyg * (-b_A * softplus(b_g)))
    else:
        b_inner = b_A * b_g
        b_r = tl.exp(-tl.abs(b_inner))
        b_inv = 1.0 / (1.0 + b_r)
        b_dsig = b_r * (b_inv * b_inv)
        b_dg = b_dyg * (lower_bound * b_dsig) * b_A
        if USE_A:
            b_dA = tl.sum(b_dg * b_g)

    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_s)
    if USE_A:
        tl.store(dA + (i_tg * tl.cdiv(S, BS) + i_s) * H + i_h, b_dA)
    if USE_BIAS:
        tl.store(dbias + (i_tg * H + i_h) * S + o_s, tl.sum(b_dg, 0), mask=o_s < S)


@input_guard
def chunk_gate_cumsum_fwd(
    g: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    use_gate: bool = True,
) -> torch.Tensor:
    if cu_seqlens is not None:
        assert g.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H, S = g.shape
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = torch.empty_like(g, dtype=output_dtype or g.dtype)
    if NT == 0:
        return o

    def grid(meta):
        return (triton.cdiv(S, meta["BS"]) * B * H * NT,)

    _chunk_gate_cumsum_fwd_vector_kernel[grid](
        g=g,
        A_log=A_log if use_gate else None,
        dt_bias=dt_bias if use_gate else None,
        o=o,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        lower_bound=lower_bound if use_gate else None,
        T=T,
        B=B,
        H=H,
        S=S,
        BT=BT,
        REVERSE=reverse,
        USE_GATE=use_gate,
    )
    return o


@input_guard
def chunk_gate_cumsum_bwd(
    dg: torch.Tensor,
    g: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    lower_bound: float | None = None,
    reverse: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = None,
    use_gate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if not use_gate:
        dg_out = chunk_gate_cumsum_fwd(
            g=dg,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype if output_dtype is not None else torch.float,
            chunk_indices=chunk_indices,
            use_gate=False,
        )
        return dg_out, None, None
    if g is None:
        raise ValueError("`g` must be provided when `use_gate=True`.")
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H, S = dg.shape
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    dg_out = torch.empty_like(g, dtype=output_dtype or g.dtype)
    if NT == 0:
        dA = torch.zeros_like(A_log) if A_log is not None else None
        dbias = torch.zeros_like(dt_bias) if dt_bias is not None else None
        return dg_out, dA, dbias

    BS = 16 if S <= 256 else 32
    NS = triton.cdiv(S, BS)
    dA = dg.new_empty(B * NT * NS, H, dtype=torch.float32) if A_log is not None else None
    dbias = dg.new_empty(B * NT, H * S, dtype=torch.float32) if dt_bias is not None else None
    _chunk_gate_cumsum_bwd_vector_kernel[(NS * B * H * NT,)](
        dyg=dg,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        dg=dg_out,
        dA=dA,
        dbias=dbias,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        lower_bound=lower_bound,
        T=T,
        B=B,
        H=H,
        S=S,
        BT=BT,
        BS=BS,
        REVERSE=reverse,
    )
    dA_out = dA.sum(0).view_as(A_log).type_as(A_log) if A_log is not None else None
    dbias_out = dbias.sum(0).view_as(dt_bias).to(dt_bias) if dt_bias is not None else None
    return dg_out, dA_out, dbias_out


# ---------------------------------------------------------------------------
# Log2-space chunk_gated_delta_rule_fwd_h & chunk_gated_delta_rule_bwd_dhu
# ---------------------------------------------------------------------------


def _prune_fwd_h_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    max_bv = max(16, triton.next_power_of_2(args["V"]))
    return [c for c in configs if c.kwargs["BV"] <= max_bv]


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BV": BV}, num_warps=nw, num_stages=ns)
        for nw in _get_fwd_h_num_warps()
        for ns in ([2, 3, 4] if _check_shared_mem_arch("ampere") else [1, 2])
        for BV in ([16, 32, 64] if _check_shared_mem_arch("ada") else [16, 32])
    ],
    key=["H", "HV", "K", "V", "BT", "USE_G", "USE_GK", "STATE_V_FIRST"],
    prune_configs_by={"early_config_prune": _prune_fwd_h_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    h += (boh * HV + i_h).to(tl.int64) * K * V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h).to(tl.int64) * V
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += (bos * HV + i_h).to(tl.int64) * K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K * V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            b_h1 += tl.trans(tl.load(h0 + o_v[:, None] * K + o_k1[None, :], mask=m_v[:, None] & m_k1[None, :], other=0.0)).to(tl.float32)
        else:
            b_h1 += tl.load(h0 + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                b_h2 += tl.trans(tl.load(h0 + o_v[:, None] * K + o_k2[None, :], mask=m_v[:, None] & m_k2[None, :], other=0.0)).to(tl.float32)
            else:
                b_h2 += tl.load(h0 + o_k2[:, None] * V + o_v[None, :], mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                b_h3 += tl.trans(tl.load(h0 + o_v[:, None] * K + o_k3[None, :], mask=m_v[:, None] & m_k3[None, :], other=0.0)).to(tl.float32)
            else:
                b_h3 += tl.load(h0 + o_k3[:, None] * V + o_v[None, :], mask=m_k3[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                b_h4 += tl.trans(tl.load(h0 + o_v[:, None] * K + o_k4[None, :], mask=m_v[:, None] & m_k4[None, :], other=0.0)).to(tl.float32)
            else:
                b_h4 += tl.load(h0 + o_k4[:, None] * V + o_v[None, :], mask=m_k4[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(NT):
        i_t_i64 = i_t.to(tl.int64)
        o_t = i_t_i64 * BT + tl.arange(0, BT)
        m_t = o_t < T
        h_base = h + i_t_i64 * HV * K * V
        if STATE_V_FIRST:
            p_h1 = h_base + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_h1, tl.trans(b_h1.to(p_h1.dtype.element_ty)), mask=m_v[:, None] & m_k1[None, :])
        else:
            p_h1 = h_base + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            if STATE_V_FIRST:
                p_h2 = h_base + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_h2, tl.trans(b_h2.to(p_h2.dtype.element_ty)), mask=m_v[:, None] & m_k2[None, :])
            else:
                p_h2 = h_base + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
        if K > 128:
            if STATE_V_FIRST:
                p_h3 = h_base + o_v[:, None] * K + o_k3[None, :]
                tl.store(p_h3, tl.trans(b_h3.to(p_h3.dtype.element_ty)), mask=m_v[:, None] & m_k3[None, :])
            else:
                p_h3 = h_base + o_k3[:, None] * V + o_v[None, :]
                tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
        if K > 192:
            if STATE_V_FIRST:
                p_h4 = h_base + o_v[:, None] * K + o_k4[None, :]
                tl.store(p_h4, tl.trans(b_h4.to(p_h4.dtype.element_ty)), mask=m_v[:, None] & m_k4[None, :])
            else:
                p_h4 = h_base + o_k4[:, None] * V + o_v[None, :]
                tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])

        b_w = tl.load(w + o_t[:, None] * (HV * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            b_w = tl.load(w + o_t[:, None] * (HV * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h2.to(b_w.dtype), b_v)
        if K > 128:
            b_w = tl.load(w + o_t[:, None] * (HV * K) + o_k3[None, :], mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h3.to(b_w.dtype), b_v)
        if K > 192:
            b_w = tl.load(w + o_t[:, None] * (HV * K) + o_k4[None, :], mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h4.to(b_w.dtype), b_v)
        b_v = tl.load(v + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        if SAVE_NEW_VALUE:
            p_vn = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_vn, b_v.to(p_vn.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + last_idx.to(tl.int64) * HV).to(tl.float32)
            b_g = tl.load(g + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
            b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0.0)[:, None]
            b_g_last = exp2(b_g_last)
        if USE_GK:
            p_gk_last = gk + last_idx.to(tl.int64) * HV * K
        b_v = b_v.to(k.dtype.element_ty)

        b_k = tl.load(k + o_k1[:, None] + o_t[None, :] * (H * K), mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if USE_G:
            b_h1 *= b_g_last
        if USE_GK:
            b_h1 *= exp2(tl.load(p_gk_last + o_k1, mask=m_k1, other=0.0).to(tl.float32))[:, None]
        b_h1 = tl.dot(b_k, b_v, b_h1)
        if K > 64:
            b_k = tl.load(k + o_k2[:, None] + o_t[None, :] * (H * K), mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_h2 *= b_g_last
            if USE_GK:
                b_h2 *= exp2(tl.load(p_gk_last + o_k2, mask=m_k2, other=0.0).to(tl.float32))[:, None]
            b_h2 = tl.dot(b_k, b_v, b_h2)
        if K > 128:
            b_k = tl.load(k + o_k3[:, None] + o_t[None, :] * (H * K), mask=m_k3[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_h3 *= b_g_last
            if USE_GK:
                b_h3 *= exp2(tl.load(p_gk_last + o_k3, mask=m_k3, other=0.0).to(tl.float32))[:, None]
            b_h3 = tl.dot(b_k, b_v, b_h3)
        if K > 192:
            b_k = tl.load(k + o_k4[:, None] + o_t[None, :] * (H * K), mask=m_k4[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_h4 *= b_g_last
            if USE_GK:
                b_h4 *= exp2(tl.load(p_gk_last + o_k4, mask=m_k4, other=0.0).to(tl.float32))[:, None]
            b_h4 = tl.dot(b_k, b_v, b_h4)

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_ht, tl.trans(b_h1.to(p_ht.dtype.element_ty)), mask=m_v[:, None] & m_k1[None, :])
        else:
            p_ht = ht + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_ht, tl.trans(b_h2.to(p_ht.dtype.element_ty)), mask=m_v[:, None] & m_k2[None, :])
            else:
                p_ht = ht + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
        if K > 128:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k3[None, :]
                tl.store(p_ht, tl.trans(b_h3.to(p_ht.dtype.element_ty)), mask=m_v[:, None] & m_k3[None, :])
            else:
                p_ht = ht + o_k3[:, None] * V + o_v[None, :]
                tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
        if K > 192:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k4[None, :]
                tl.store(p_ht, tl.trans(b_h4.to(p_ht.dtype.element_ty)), mask=m_v[:, None] & m_k4[None, :])
            else:
                p_ht = ht + o_k4[:, None] * V + o_v[None, :]
                tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])


def _prune_bwd_dhu_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    single_stage = not _check_shared_mem_arch("ampere") or (
        args["K"] > 128 and args["q"].dtype == torch.float32 and not _check_shared_mem_arch("hopper")
    )
    configs = [c for c in configs if (c.num_stages == 1) == single_stage]
    if is_nvidia_blackwell_device() and args["K"] > 128:
        configs = [
            c
            for c in configs
            if not (c.kwargs["BV"] == 64 and c.num_warps == 4 and c.num_stages >= 2)
        ]
    return configs or [triton.Config({"BV": 32}, num_warps=4, num_stages=1)]


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["dh0"] is not None,
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BV": BV}, num_warps=nw, num_stages=ns)
        for nw in _get_bwd_dhu_num_warps()
        for ns in ([1, 2, 3] if _check_shared_mem_arch("ampere") else [1])
        for BV in ([32, 64] if _check_shared_mem_arch("ada") else [32])
    ],
    key=["H", "HV", "K", "V", "BT", "USE_G", "USE_GK", "STATE_V_FIRST"],
    prune_configs_by={"early_config_prune": _prune_bwd_dhu_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64(
    q,
    k,
    w,
    g,
    gk,
    dht,
    dh0,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    do += (bos * HV + i_h).to(tl.int64) * V
    dv += (bos * HV + i_h).to(tl.int64) * V
    dv2 += (bos * HV + i_h).to(tl.int64) * V
    dh += (boh * HV + i_h).to(tl.int64) * K * V
    if USE_GK:
        gk += (bos * HV + i_h).to(tl.int64) * K
    if USE_INITIAL_STATE:
        dh0 += i_nh * K * V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K

    if USE_FINAL_STATE_GRADIENT:
        if STATE_V_FIRST:
            b_dh1 += tl.trans(tl.load(dht + o_v[:, None] * K + o_k1[None, :], mask=m_v[:, None] & m_k1[None, :], other=0.0)).to(tl.float32)
        else:
            b_dh1 += tl.load(dht + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                b_dh2 += tl.trans(tl.load(dht + o_v[:, None] * K + o_k2[None, :], mask=m_v[:, None] & m_k2[None, :], other=0.0)).to(tl.float32)
            else:
                b_dh2 += tl.load(dht + o_k2[:, None] * V + o_v[None, :], mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                b_dh3 += tl.trans(tl.load(dht + o_v[:, None] * K + o_k3[None, :], mask=m_v[:, None] & m_k3[None, :], other=0.0)).to(tl.float32)
            else:
                b_dh3 += tl.load(dht + o_k3[:, None] * V + o_v[None, :], mask=m_k3[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                b_dh4 += tl.trans(tl.load(dht + o_v[:, None] * K + o_k4[None, :], mask=m_v[:, None] & m_k4[None, :], other=0.0)).to(tl.float32)
            else:
                b_dh4 += tl.load(dht + o_k4[:, None] * V + o_v[None, :], mask=m_k4[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        i_t_i64 = i_t.to(tl.int64)
        o_t = i_t_i64 * BT + tl.arange(0, BT)
        m_t = o_t < T
        dh_base = dh + i_t_i64 * HV * K * V
        if STATE_V_FIRST:
            p_dh1 = dh_base + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_dh1, tl.trans(b_dh1.to(p_dh1.dtype.element_ty)), mask=m_v[:, None] & m_k1[None, :])
        else:
            p_dh1 = dh_base + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            if STATE_V_FIRST:
                p_dh2 = dh_base + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_dh2, tl.trans(b_dh2.to(p_dh2.dtype.element_ty)), mask=m_v[:, None] & m_k2[None, :])
            else:
                p_dh2 = dh_base + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
        if K > 128:
            if STATE_V_FIRST:
                p_dh3 = dh_base + o_v[:, None] * K + o_k3[None, :]
                tl.store(p_dh3, tl.trans(b_dh3.to(p_dh3.dtype.element_ty)), mask=m_v[:, None] & m_k3[None, :])
            else:
                p_dh3 = dh_base + o_k3[:, None] * V + o_v[None, :]
                tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
        if K > 192:
            if STATE_V_FIRST:
                p_dh4 = dh_base + o_v[:, None] * K + o_k4[None, :]
                tl.store(p_dh4, tl.trans(b_dh4.to(p_dh4.dtype.element_ty)), mask=m_v[:, None] & m_k4[None, :])
            else:
                p_dh4 = dh_base + o_k4[:, None] * V + o_v[None, :]
                tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])

        last_idx = min((i_t_i64 + 1) * BT, T) - 1
        if USE_G:
            bg_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
            b_g = tl.load(g + bos * HV + i_h + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
            bg_last_exp = exp2(bg_last)
            b_g_exp = exp2(b_g)

        b_do = tl.load(do + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if USE_GK:
            b_gk_last1 = tl.load(gk + last_idx * HV * K + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
        if K > 64:
            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0.0)
            if USE_GK:
                b_gk_last2 = tl.load(gk + last_idx * HV * K + o_k2, mask=m_k2, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)
        if K > 128:
            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k3[None, :], mask=m_t[:, None] & m_k3[None, :], other=0.0)
            if USE_GK:
                b_gk_last3 = tl.load(gk + last_idx * HV * K + o_k3, mask=m_k3, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)
        if K > 192:
            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k4[None, :], mask=m_t[:, None] & m_k4[None, :], other=0.0)
            if USE_GK:
                b_gk_last4 = tl.load(gk + last_idx * HV * K + o_k4, mask=m_k4, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

        if USE_G:
            b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0.0)[:, None]
        b_dv += tl.load(dv + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        p_dv2 = dv2 + o_t[:, None] * (HV * V) + o_v[None, :]
        tl.store(p_dv2, b_dv.to(p_dv2.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        b_dv = -b_dv.to(w.dtype.element_ty)
        b_q = tl.load(q + o_k1[:, None] + o_t[None, :] * (H * K), mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_w = tl.load(w + o_k1[:, None] + o_t[None, :] * (HV * K), mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if USE_G:
            b_dh1 *= bg_last_exp
            b_q = b_q * b_g_exp[None, :]
        if USE_GK:
            b_dh1 *= exp2(b_gk_last1)[:, None]
        b_dh1 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh1)
        if K > 64:
            b_q = tl.load(q + o_k2[:, None] + o_t[None, :] * (H * K), mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(w + o_k2[:, None] + o_t[None, :] * (HV * K), mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh2 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh2 *= exp2(b_gk_last2)[:, None]
            b_dh2 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh2)
        if K > 128:
            b_q = tl.load(q + o_k3[:, None] + o_t[None, :] * (H * K), mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(w + o_k3[:, None] + o_t[None, :] * (HV * K), mask=m_k3[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh3 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh3 *= exp2(b_gk_last3)[:, None]
            b_dh3 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh3)
        if K > 192:
            b_q = tl.load(q + o_k4[:, None] + o_t[None, :] * (H * K), mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(w + o_k4[:, None] + o_t[None, :] * (HV * K), mask=m_k4[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh4 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh4 *= exp2(b_gk_last4)[:, None]
            b_dh4 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh4)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_dh0 = dh0 + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_dh0, tl.trans(b_dh1.to(p_dh0.dtype.element_ty)), mask=m_v[:, None] & m_k1[None, :])
        else:
            p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            if STATE_V_FIRST:
                p_dh0 = dh0 + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_dh0, tl.trans(b_dh2.to(p_dh0.dtype.element_ty)), mask=m_v[:, None] & m_k2[None, :])
            else:
                p_dh0 = dh0 + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh0, b_dh2.to(p_dh0.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
        if K > 128:
            if STATE_V_FIRST:
                p_dh0 = dh0 + o_v[:, None] * K + o_k3[None, :]
                tl.store(p_dh0, tl.trans(b_dh3.to(p_dh0.dtype.element_ty)), mask=m_v[:, None] & m_k3[None, :])
            else:
                p_dh0 = dh0 + o_k3[:, None] * V + o_v[None, :]
                tl.store(p_dh0, b_dh3.to(p_dh0.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
        if K > 192:
            if STATE_V_FIRST:
                p_dh0 = dh0 + o_v[:, None] * K + o_k4[None, :]
                tl.store(p_dh0, tl.trans(b_dh4.to(p_dh0.dtype.element_ty)), mask=m_v[:, None] & m_k4[None, :])
            else:
                p_dh0 = dh0 + o_k4[:, None] * V + o_v[None, :]
                tl.store(p_dh0, b_dh4.to(p_dh0.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, T, H, K, V, HV = *k.shape, u.shape[-1], u.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    state_shape_h = (B, NT, HV, V, K) if state_v_first else (B, NT, HV, K, V)
    state_shape_ht = (N, HV, V, K) if state_v_first else (N, HV, K, V)
    h = k.new_empty(*state_shape_h)
    final_state = k.new_zeros(*state_shape_ht, dtype=torch.float32) if output_final_state else None
    v_new = torch.empty_like(u) if save_new_value else None

    if NT > 0:
        _chunk_gated_delta_rule_fwd_kernel_h_blockdim64[lambda meta: (triton.cdiv(V, meta["BV"]) * N * HV,)](
            k=k,
            v=u,
            w=w,
            v_new=v_new,
            g=g,
            gk=gk,
            h=h,
            h0=initial_state,
            ht=final_state,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            STATE_V_FIRST=state_v_first,
        )
    return h, v_new, final_state


def chunk_gated_delta_rule_bwd_dhu(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    B, T, H, K, V, HV = *q.shape, do.shape[-1], do.shape[2]
    BT = chunk_size
    assert K <= 256, "current kernel does not support head dimension larger than 256."
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    dh = q.new_empty(B, NT, HV, V, K) if state_v_first else q.new_empty(B, NT, HV, K, V)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv2 = torch.empty_like(dv)

    if NT > 0:
        _chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64[lambda meta: (triton.cdiv(V, meta["BV"]) * N * HV,)](
            q=q,
            k=k,
            w=w,
            g=g,
            gk=gk,
            dht=dht,
            dh0=dh0,
            do=do,
            dh=dh,
            dv=dv,
            dv2=dv2,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            scale=scale,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            STATE_V_FIRST=state_v_first,
        )
    elif dh0 is not None:
        if dht is not None:
            dh0.copy_(dht.to(torch.float32))
        else:
            dh0.zero_()
    return dh, dh0, dv2


# ---------------------------------------------------------------------------
# Portable pure-Triton chunk_gla_fwd_o_gk (log2 space)
# ---------------------------------------------------------------------------


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({"BK": BK, "BV": BV}, num_warps=nw, num_stages=ns)
        for BK in ([32, 64] if _check_shared_mem_arch("ampere") else [32])
        for BV in ([32, 64] if _check_shared_mem_arch("ampere") else [32])
        for nw in [2, 4, 8]
        for ns in [2, 3]
    ],
    key=["K", "V", "BT", "STATE_V_FIRST"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gla_fwd_kernel_o(
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]

    q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    v += (bos * HV + i_h).to(tl.int64) * V
    g += (bos * HV + i_h).to(tl.int64) * K
    o += (bos * HV + i_h).to(tl.int64) * V
    A += (bos * HV + i_h).to(tl.int64) * BT
    h += (i_tg * HV + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_g = tl.load(g + o_t[:, None] * (HV * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
        b_qg = (b_q * exp2(b_g)).to(b_q.dtype)
        if STATE_V_FIRST:
            b_h = tl.trans(tl.load(h + o_v[:, None] * K + o_k[None, :], mask=m_v[:, None] & m_k[None, :], other=0.0))
        else:
            b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
        b_o = tl.dot(b_qg, b_h.to(b_qg.dtype), b_o)

    o_r = tl.arange(0, BT)
    b_A = tl.load(A + o_t[:, None] * (HV * BT) + o_r[None, :], mask=m_t[:, None] & (o_r[None, :] < BT), other=0.0)
    b_A = tl.where(o_t[:, None] >= (i_t * BT + o_r[None, :]), b_A, 0.0)
    b_v = tl.load(v + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v)
    tl.store(o + o_t[:, None] * (HV * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_tv)


def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    B, T, H, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = torch.zeros_like(v)
    if NT > 0:
        _chunk_gla_fwd_kernel_o[lambda meta: (triton.cdiv(V, meta["BV"]), NT, B * HV)](
            q=q,
            v=v,
            g=g,
            h=h,
            o=o,
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            STATE_V_FIRST=state_v_first,
        )
    return o
