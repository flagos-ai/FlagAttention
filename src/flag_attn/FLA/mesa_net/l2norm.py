# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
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

"""Self-contained pure-Triton L2 normalization forward and backward kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.utils import input_guard

_L2NORM_CONFIGS = [
    triton.Config({"BT": bt}, num_warps=w)
    for bt in (16, 32, 64, 128)
    for w in (1, 2, 4, 8)
]

_L2NORM_ROW_CONFIGS = [
    triton.Config({}, num_warps=w)
    for w in (1, 2, 4, 8)
]


@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_l2norm_row_kernel") or _L2NORM_ROW_CONFIGS,
    key=["D"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit
def l2norm_fwd_kernel_row(x, y, rstd, eps, D, BD: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    x += i_t * D
    y += i_t * D

    o_d = tl.arange(0, BD)
    mask = o_d < D

    b_x = tl.load(x + o_d, mask=mask, other=0.0).to(tl.float32)
    b_rstd = 1.0 / tl.sqrt(tl.sum(b_x * b_x) + eps)
    b_y = b_x * b_rstd
    tl.store(y + o_d, b_y.to(y.dtype.element_ty), mask=mask)
    tl.store(rstd + i_t, b_rstd.to(rstd.dtype.element_ty))


@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_l2norm_bwd_row_kernel") or _L2NORM_ROW_CONFIGS,
    key=["D"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit
def l2norm_bwd_kernel_row(y, rstd, dy, dx, eps, D, BD: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    y += i_t * D
    dx += i_t * D
    dy += i_t * D

    o_d = tl.arange(0, BD)
    mask = o_d < D
    b_y = tl.load(y + o_d, mask=mask, other=0.0).to(tl.float32)
    b_rstd = tl.load(rstd + i_t).to(tl.float32)
    b_dy = tl.load(dy + o_d, mask=mask, other=0.0).to(tl.float32)
    b_dx = b_dy * b_rstd - tl.sum(b_dy * b_y) * b_y * b_rstd
    tl.store(dx + o_d, b_dx.to(dx.dtype.element_ty), mask=mask)


@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_l2norm_fwd_kernel") or _L2NORM_CONFIGS,
    key=["D"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def l2norm_fwd_kernel(x, y, rstd, eps, T, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_x = m_t[:, None] & (o_d[None, :] < D)
    p_x = x + o_t[:, None] * D + o_d[None, :]
    p_y = y + o_t[:, None] * D + o_d[None, :]
    p_rstd = rstd + o_t

    b_x = tl.load(p_x, mask=m_x, other=0.0).to(tl.float32)
    b_rstd = 1.0 / tl.sqrt(tl.sum(b_x * b_x, 1) + eps)
    b_y = b_x * b_rstd[:, None]

    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_x)
    tl.store(p_rstd, b_rstd.to(p_rstd.dtype.element_ty), mask=m_t)


@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_l2norm_bwd_kernel") or _L2NORM_CONFIGS,
    key=["D"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def l2norm_bwd_kernel(y, rstd, dy, dx, eps, T, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_x = m_t[:, None] & (o_d[None, :] < D)
    p_y = y + o_t[:, None] * D + o_d[None, :]
    p_rstd = rstd + o_t
    p_dy = dy + o_t[:, None] * D + o_d[None, :]
    p_dx = dx + o_t[:, None] * D + o_d[None, :]

    b_y = tl.load(p_y, mask=m_x, other=0.0).to(tl.float32)
    b_rstd = tl.load(p_rstd, mask=m_t, other=0.0).to(tl.float32)
    b_dy = tl.load(p_dy, mask=m_x, other=0.0).to(tl.float32)
    b_dx = b_dy * b_rstd[:, None] - tl.sum(b_dy * b_y, 1)[:, None] * b_y * b_rstd[:, None]
    tl.store(p_dx, b_dx.to(p_dx.dtype.element_ty), mask=m_x)


@input_guard
def l2norm_fwd(
    x: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token L2 normalization and return (normalized, rstd)."""
    x_shape_og = x.shape
    x_2d = x.view(-1, x_shape_og[-1])
    y = torch.empty_like(x_2d) if output_dtype is None else torch.empty_like(x_2d, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x_2d.shape[0], x_2d.shape[-1]

    max_fused_size = 65536 // x_2d.element_size()
    BD = min(max_fused_size, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    rstd = torch.empty((T,), dtype=torch.float32, device=x_2d.device)
    if D <= 512:
        l2norm_fwd_kernel[lambda meta: (triton.cdiv(T, meta["BT"]),)](
            x=x_2d,
            y=y,
            rstd=rstd,
            eps=eps,
            T=T,
            D=D,
            BD=BD,
        )
    else:
        l2norm_fwd_kernel_row[(T,)](x=x_2d, y=y, rstd=rstd, eps=eps, D=D, BD=BD)
    return y.view(x_shape_og), rstd.view(x_shape_og[:-1])


@input_guard
def l2norm_bwd(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute L2 normalization backward gradient dx from normalized output y and rstd."""
    y_shape_og = y.shape
    y_2d = y.view(-1, dy.shape[-1])
    dy_2d = dy.view(-1, dy.shape[-1])
    assert dy_2d.shape == y_2d.shape

    dx = torch.empty_like(y_2d)
    T, D = y_2d.shape[0], y_2d.shape[-1]

    max_fused_size = 65536 // y_2d.element_size()
    BD = min(max_fused_size, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")

    if D <= 512:
        l2norm_bwd_kernel[lambda meta: (triton.cdiv(T, meta["BT"]),)](
            y=y_2d,
            rstd=rstd.view(-1),
            dy=dy_2d,
            dx=dx,
            eps=eps,
            T=T,
            D=D,
            BD=BD,
        )
    else:
        l2norm_bwd_kernel_row[(T,)](y=y_2d, rstd=rstd.view(-1), dy=dy_2d, dx=dx, eps=eps, D=D, BD=BD)
    return dx.view(y_shape_og)
