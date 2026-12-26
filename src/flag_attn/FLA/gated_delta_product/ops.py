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

"""Shared helpers, input validation, and Triton utilities for Gated DeltaProduct."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.utils import is_nvidia_blackwell_device

# 1 / ln(2), used to convert natural-log decay gates to base-2 for exp2.
RCP_LN2 = tl.constexpr(1.4426950408889634)

# Default chunk size for fused 4x16 KKT + solve_tril and recurrence kernels.
DEFAULT_CHUNK_SIZE = 64

# Supported floating-point dtypes.
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def is_blackwell() -> bool:
    """Return True if the active CUDA device is NVIDIA Blackwell (sm_100/120)."""
    return is_nvidia_blackwell_device()


def is_ascend() -> bool:
    """Return True if the active runtime backend is Ascend NPU."""
    try:
        from flag_attn.runtime import device as _fa_device

        return _fa_device.vendor_name == "ascend"
    except Exception:
        return False


@triton.jit
def exp2_f32(x):
    return tl.math.exp2(x.to(tl.float32))


@triton.jit
def load_g_dp_cumsum(
    g_ptr,
    bos,
    i_h,
    c0,
    T_dp,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
):
    """Compute base-2 DP chunk-local cumsum directly from token-level ``g`` [B, T, H].

    Eliminates allocating/rearranging ``g_interleaved`` by evaluating
    ``g_dp[s] = g[bos + s // n_h, i_h]`` only at ``s % n_h == 0`` on the fly.
    """
    o_r = tl.arange(0, BT)
    o_s = c0 + o_r
    m_s = o_s < T_dp
    t_idx = o_s // num_householder
    j_idx = o_s - t_idx * num_householder
    m_g = m_s & (j_idx == 0)
    b_g_raw = tl.load(g_ptr + (bos + t_idx) * H + i_h, mask=m_g, other=0.0).to(tl.float32) * RCP_LN2
    return tl.cumsum(b_g_raw, axis=0)


@triton.jit
def load_q_or_do_dp(
    x_ptr,
    bos,
    i_h,
    c0,
    T_dp,
    o_d,
    m_d,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    """Load token-level ``q`` or ``do`` into DP step space (nonzero only at ``j == n_h - 1``)."""
    o_s = c0 + tl.arange(0, BT)
    m_s = o_s < T_dp
    t_idx = o_s // num_householder
    j_idx = o_s - t_idx * num_householder
    m_row = m_s & (j_idx == (num_householder - 1))
    ptrs = x_ptr + ((bos + t_idx) * H + i_h)[:, None] * D + o_d[None, :]
    return tl.load(ptrs, mask=m_row[:, None] & m_d[None, :], other=0.0)


@triton.jit
def _l2norm_fwd_kernel(
    x_ptr,
    y_ptr,
    rstd_ptr,
    D: tl.constexpr,
    eps: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    o_d = tl.arange(0, BD)
    m_d = o_d < D
    x = tl.load(x_ptr + row * D + o_d, mask=m_d, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * D + o_d, (x * rstd).to(y_ptr.dtype.element_ty), mask=m_d)


@triton.jit
def _l2norm_bwd_kernel(
    x_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    o_d = tl.arange(0, BD)
    m_d = o_d < D
    x = tl.load(x_ptr + row * D + o_d, mask=m_d, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    dy = tl.load(dy_ptr + row * D + o_d, mask=m_d, other=0.0).to(tl.float32)
    y = x * rstd
    dot = tl.sum(dy * y, axis=0)
    dx = (dy - y * dot) * rstd
    tl.store(dx_ptr + row * D + o_d, dx.to(dx_ptr.dtype.element_ty), mask=m_d)


def l2norm_fwd(x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-normalize along the last dimension; returns ``(y, rstd)``."""
    x_c = x.contiguous()
    shape = x_c.shape
    D = shape[-1]
    n_rows = x_c.numel() // D
    y = torch.empty_like(x_c)
    rstd = torch.empty(shape[:-1], dtype=torch.float32, device=x_c.device)
    BD = max(16, triton.next_power_of_2(D))
    _l2norm_fwd_kernel[(n_rows,)](
        x_c,
        y,
        rstd,
        D=D,
        eps=eps,
        BD=BD,
        num_warps=4 if BD <= 256 else 8,
    )
    return y, rstd


def l2norm_bwd(x: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Backward for :func:`l2norm_fwd`."""
    x_c = x.contiguous()
    dy_c = dy.contiguous()
    rstd_c = rstd.contiguous()
    D = x_c.shape[-1]
    n_rows = x_c.numel() // D
    dx = torch.empty_like(x_c)
    BD = max(16, triton.next_power_of_2(D))
    _l2norm_bwd_kernel[(n_rows,)](
        x_c,
        rstd_c,
        dy_c,
        dx,
        D=D,
        BD=BD,
        num_warps=4 if BD <= 256 else 8,
    )
    return dx


def check_gated_delta_product_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    num_householder: int,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    *,
    allow_fp32: bool = True,
) -> tuple[int, int, int, int, int, int]:
    """Validate inputs and return ``(B, T, H, K, V, N)``."""
    if not isinstance(num_householder, int) or num_householder < 1:
        raise ValueError(f"num_householder must be a positive integer, got {num_householder!r}.")
    if q.ndim != 4:
        raise ValueError(f"q must be 4D [B, T, H, K], got shape {tuple(q.shape)}.")
    if k.ndim != 4:
        raise ValueError(f"k must be 4D [B, T * num_householder, H, K], got shape {tuple(k.shape)}.")
    if v.ndim != 4:
        raise ValueError(f"v must be 4D [B, T * num_householder, H, V], got shape {tuple(v.shape)}.")
    if beta.ndim != 3:
        raise ValueError(f"beta must be 3D [B, T * num_householder, H], got shape {tuple(beta.shape)}.")

    allowed = SUPPORTED_DTYPES if allow_fp32 else (torch.bfloat16, torch.float16)
    if q.dtype not in allowed:
        raise ValueError(f"Unsupported dtype {q.dtype}; expected one of {allowed}.")

    B, T, H, K = q.shape
    V = v.shape[-1]
    T_dp = T * num_householder

    if K > 256:
        raise ValueError(f"Current gated_delta_product kernels support K <= 256, got K={K}.")
    if k.shape != (B, T_dp, H, K):
        raise ValueError(f"Expected k shape {(B, T_dp, H, K)}, got {tuple(k.shape)}.")
    if v.shape != (B, T_dp, H, V):
        raise ValueError(f"Expected v shape {(B, T_dp, H, V)}, got {tuple(v.shape)}.")
    if beta.shape != (B, T_dp, H):
        raise ValueError(f"Expected beta shape {(B, T_dp, H)}, got {tuple(beta.shape)}.")

    for name, tensor in (("k", k), ("v", v), ("beta", beta)):
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q ({q.device}), got {tensor.device}.")
        if tensor.dtype != q.dtype:
            raise ValueError(f"{name} must have the same dtype as q ({q.dtype}), got {tensor.dtype}.")

    if g is not None:
        if g.ndim != 3 or g.shape != (B, T, H):
            raise ValueError(f"Expected g shape {(B, T, H)}, got {tuple(g.shape)}.")
        if g.device != q.device:
            raise ValueError(f"g must be on the same device as q ({q.device}), got {g.device}.")
        if g.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported g dtype {g.dtype}; expected one of {SUPPORTED_DTYPES}.")

    if cu_seqlens is not None:
        if not isinstance(cu_seqlens, torch.Tensor):
            raise TypeError("cu_seqlens must be a torch.Tensor.")
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError(f"cu_seqlens must be 1D with at least 2 elements, got shape {tuple(cu_seqlens.shape)}.")
        if cu_seqlens.dtype != torch.long:
            raise ValueError(f"cu_seqlens must have dtype torch.long, got {cu_seqlens.dtype}.")
        if cu_seqlens.device != q.device:
            raise ValueError(f"cu_seqlens must be on the same device as q ({q.device}), got {cu_seqlens.device}.")
        if B != 1:
            raise ValueError(f"Batch size must be 1 when using cu_seqlens, got {B}.")
        N = cu_seqlens.numel() - 1
    else:
        N = B

    if initial_state is not None:
        expected_state_shape = (N, H, K, V)
        if initial_state.shape != expected_state_shape:
            raise ValueError(
                f"Expected initial_state shape {expected_state_shape}, got {tuple(initial_state.shape)}."
            )
        if initial_state.device != q.device:
            raise ValueError(
                f"initial_state must be on the same device as q ({q.device}), got {initial_state.device}."
            )
        if initial_state.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported initial_state dtype {initial_state.dtype}.")

    return B, T, H, K, V, N
