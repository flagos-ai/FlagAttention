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
#
# Portions adapted from flash-linear-attention (MIT) and CyclicFlowAttention
# (Copyright (c) 2026 Yixiao Chen).

"""Shared validation, math, and clock-scan utilities for CyFA."""

from __future__ import annotations

import weakref
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_attn.FLA.utils import get_device_capability

CyFAState = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

RCP_LN2: float = 1.4426950408889634
TWO_PI: float = 6.283185307179586


def autocast_custom_fwd(fn):
    """Wrap autograd forward for AMP when CUDA custom_fwd is available."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "custom_fwd"):
        try:
            return torch.amp.custom_fwd(device_type="cuda")(fn)
        except Exception:
            pass
    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "custom_fwd"):
        return torch.cuda.amp.custom_fwd(fn)
    return fn


def autocast_custom_bwd(fn):
    """Wrap autograd backward for AMP when CUDA custom_bwd is available."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "custom_bwd"):
        try:
            return torch.amp.custom_bwd(device_type="cuda")(fn)
        except Exception:
            pass
    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "custom_bwd"):
        return torch.cuda.amp.custom_bwd(fn)
    return fn


def assert_inference_only(*tensors: torch.Tensor | None) -> None:
    """Raise if gradients are enabled and any provided tensor requires grad."""
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise NotImplementedError("`fused_recurrent_cyfa` is inference-only; use `chunk_cyfa` for training.")


def is_hopper_or_blackwell(device_index: int | None = None) -> bool:
    """Return True on NVIDIA SM90 (Hopper) or SM100/SM120 (Blackwell)."""
    cap = get_device_capability(device_index)
    return cap is not None and cap[0] in (9, 10, 12)


def is_blackwell_sm100(device_index: int | None = None) -> bool:
    """Return True on NVIDIA SM100 (Blackwell datacenter)."""
    cap = get_device_capability(device_index)
    return cap is not None and cap[0] == 10


def is_hopper_sm90(device_index: int | None = None) -> bool:
    """Return True on NVIDIA SM90 (Hopper)."""
    cap = get_device_capability(device_index)
    return cap is not None and cap[0] == 9


def is_nvidia_device(tensor: torch.Tensor) -> bool:
    """Return True when running on an NVIDIA CUDA device (not HIP/Ascend/CPU)."""
    return tensor.is_cuda and getattr(torch.version, "hip", None) is None


_READOUT_TABLE_CACHE: dict[
    tuple[int, int, str, torch.dtype],
    tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor],
] = {}


def _tensor_version(x: torch.Tensor) -> int:
    try:
        return int(x._version)
    except RuntimeError:
        return -1


def get_cached_readout_table(readout: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Return weakref-cached Fourier readout table [H, C, M] pre-cast to target_dtype."""
    num_slots = validate_num_slots(readout.shape[-1] + 1)
    cache_key = (id(readout), int(num_slots), str(readout.device), target_dtype)
    readout_version = _tensor_version(readout)
    cache_entry = _READOUT_TABLE_CACHE.get(cache_key)
    if cache_entry is None or cache_entry[0]() is not readout or cache_entry[1] != readout_version:
        _READOUT_TABLE_CACHE.pop(cache_key, None)
        del cache_entry
        readout_table = build_readout_table(readout).to(target_dtype).contiguous()

        def _remove(ref):
            entry = _READOUT_TABLE_CACHE.get(cache_key)
            if entry is not None and entry[0] is ref:
                del _READOUT_TABLE_CACHE[cache_key]

        _READOUT_TABLE_CACHE[cache_key] = (weakref.ref(readout, _remove), readout_version, readout_table)
        return readout_table
    return cache_entry[2]


@triton.jit(do_not_specialize=["T"])
def _cyfa_scalar_scans_fwd_kernel(
    g,
    delta,
    g_out,
    clock,
    clock_total,
    cu_seqlens,
    T,
    H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BT: tl.constexpr,
    HAS_TOTAL: tl.constexpr,
):
    """Fused local log2-cumsum of g and global cumsum of delta in one launch."""
    i_nh = tl.program_id(0).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_n * T, (i_n + 1) * T
    length = eos - bos
    total = tl.full((), 0, tl.float32)
    rcp_ln2: tl.constexpr = 1.4426950408889634
    for i_t in range(tl.cdiv(length, BT)):
        offsets = i_t * BT + tl.arange(0, BT)
        mask = offsets < length
        indices = (bos + offsets) * H + i_h
        g_vals = tl.load(g + indices, mask=mask, other=0.0).to(tl.float32)
        tl.store(g_out + indices, tl.cumsum(g_vals, 0) * rcp_ln2, mask=mask)
        d_vals = tl.load(delta + indices, mask=mask, other=0.0).to(tl.float32)
        prefix = tl.cumsum(d_vals, 0) + total
        total += tl.sum(d_vals, 0)
        tl.store(clock + indices, prefix, mask=mask)
    if HAS_TOTAL:
        tl.store(clock_total + i_nh, total)


def cyfa_scalar_scans_fwd(
    g: torch.Tensor,
    delta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    clock_total: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local log2 cumsum of g (chunk_size) and global clock cumsum of delta in one launch."""
    B, T, H = delta.shape
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    g_out = torch.empty(g.shape, device=g.device, dtype=torch.float32)
    clock = torch.empty(delta.shape, device=delta.device, dtype=torch.float32)
    if N == 0 or T == 0:
        if clock_total is not None:
            clock_total.zero_()
        return g_out, clock
    _cyfa_scalar_scans_fwd_kernel[(N * H,)](
        g,
        delta,
        g_out,
        clock,
        clock_total,
        cu_seqlens,
        T=T,
        H=H,
        IS_VARLEN=cu_seqlens is not None,
        BT=chunk_size,
        HAS_TOTAL=clock_total is not None,
        num_warps=2,
        num_stages=1,
    )
    return g_out, clock


@triton.jit(do_not_specialize=["T"])
def _cyfa_clock_cumsum_kernel(
    delta,
    clock,
    clock_total,
    cu_seqlens,
    T,
    H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BT: tl.constexpr,
    HAS_TOTAL: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_n * T, (i_n + 1) * T
    length = eos - bos
    total = tl.full((), 0, tl.float32)
    for i_t in range(tl.cdiv(length, BT)):
        offsets = i_t * BT + tl.arange(0, BT)
        indices = (bos + offsets) * H + i_h
        values = tl.load(delta + indices, mask=offsets < length, other=0.0).to(tl.float32)
        prefix = tl.cumsum(values, 0) + total
        total += tl.sum(values, 0)
        tl.store(clock + indices, prefix, mask=offsets < length)
    if HAS_TOTAL:
        tl.store(clock_total + i_nh, total)


def cyfa_clock_cumsum(
    delta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    clock_total: torch.Tensor | None = None,
) -> torch.Tensor:
    """Accumulate clock increments using a fixed scan geometry for dense/packed parity."""
    B, T, H = delta.shape
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    clock = torch.empty_like(delta, dtype=torch.float32)
    _cyfa_clock_cumsum_kernel[(N * H,)](
        delta,
        clock,
        clock_total,
        cu_seqlens,
        T=T,
        H=H,
        IS_VARLEN=cu_seqlens is not None,
        HAS_TOTAL=clock_total is not None,
        BT=256,
        num_warps=4,
        num_stages=1,
    )
    return clock


@triton.jit
def cyfa_cos(x):
    """Portable FP32 cosine across Triton backends."""
    return tl.cos(x.to(tl.float32))


@triton.jit
def cyfa_sin(x):
    """Portable FP32 sine across Triton backends."""
    return tl.sin(x.to(tl.float32))


@triton.jit
def modal_omega(o_m, M: tl.constexpr):
    pair = (o_m // 2).to(tl.float32)
    return pair * (6.283185307179586 / (M - 1))


@triton.jit
def modal_phase(lam, o_m, M: tl.constexpr):
    """Reduce cyclic phase in integer slot coordinates before converting to radians."""
    period: tl.constexpr = M - 1
    lam = lam.to(tl.float32)
    pair_i = (o_m // 2).to(tl.int32)
    whole = tl.floor(lam)
    fraction = lam - whole
    whole_mod = whole.to(tl.int32) % period
    whole_mod = tl.where(whole_mod < 0, whole_mod + period, whole_mod)
    coordinate = ((whole_mod * pair_i) % period).to(tl.float32)
    coordinate += fraction * pair_i.to(tl.float32)
    coordinate = tl.where(coordinate > period * 0.5, coordinate - period, coordinate)
    return coordinate * (6.283185307179586 / period)


def validate_num_slots(num_slots: int) -> int:
    num_slots = int(num_slots)
    if num_slots <= 0 or num_slots % 2:
        raise ValueError("`num_slots` must be a positive even integer.")
    return num_slots


def validate_cyfa_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    delta: torch.Tensor,
    beta: torch.Tensor,
    readout: torch.Tensor,
    *,
    require_accelerator: bool = False,
) -> int:
    if require_accelerator and q.device.type == "cpu":
        raise ValueError("CyclicFlowAttention optimized operators require accelerator tensors.")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("`q`, `k`, and `v` must have shape [B, T, H, D].")
    if q.shape[:3] != k.shape[:3] or q.shape[:3] != v.shape[:3]:
        raise ValueError("`q`, `k`, and `v` must share [B, T, H].")
    if g.shape != q.shape[:3] or delta.shape != q.shape[:3] or beta.shape != q.shape[:3]:
        raise ValueError("`g`, `delta`, and `beta` must have shape [B, T, H].")
    if readout.ndim != 3 or readout.shape[0] != q.shape[2] or readout.shape[1] != readout.shape[2]:
        raise ValueError("`readout` must have shape [H, C, C].")
    return validate_num_slots(readout.shape[-1] + 1)


def prepare_cu_seqlens(
    cu_seqlens: torch.LongTensor | None,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.LongTensor | None:
    if cu_seqlens is None:
        return None
    if batch_size != 1:
        raise ValueError("Packed variable-length inputs must have batch size 1.")
    cu_seqlens = cu_seqlens.to(device=device, dtype=torch.long).contiguous()
    if int(cu_seqlens[-1].item()) != seq_len:
        raise ValueError("Packed sequence length does not match `cu_seqlens`.")
    return cu_seqlens


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _readout_basis(num_slots: int, device: torch.device) -> torch.Tensor:
    period = num_slots - 1
    idx = torch.arange(num_slots, device=device)
    rows = torch.arange(period, device=device, dtype=torch.float32)[:, None]
    omega = (idx // 2) * (TWO_PI / period)
    basis = torch.where(
        idx.remainder(2)[None, :] == 1,
        torch.sin(rows * omega),
        torch.cos(rows * omega),
    )
    basis[:, 0] *= period**-0.5
    basis[:, 1] = 0.0
    basis[:, 2:] *= (2.0 / period) ** 0.5
    return basis


def build_readout_table(readout: torch.Tensor) -> torch.Tensor:
    """Project learned readout matrix [H, C, C] onto the fixed real Fourier basis [C, M]."""
    num_slots = validate_num_slots(readout.shape[-1] + 1)
    basis = _readout_basis(num_slots, readout.device)
    return torch.matmul(readout.float(), basis).contiguous()


def add_segment_initial(
    x: torch.Tensor,
    initial: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> torch.Tensor:
    if cu_seqlens is None:
        return x + initial[:, None, :]
    out = x.clone()
    boundaries = cu_seqlens.detach().cpu().tolist()
    for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        out[:, start:end] += initial[i][None, None, :]
    return out


def validate_initial_state(
    initial_state: CyFAState | None,
    *,
    batch: int,
    n_heads: int,
    num_slots: int,
    d_k: int,
    d_v: int,
    device: torch.device,
) -> CyFAState | None:
    if initial_state is None:
        return None
    if len(initial_state) != 3:
        raise ValueError("`initial_state` must contain (k, v, lambda).")
    k0, v0, lambda0 = initial_state
    if k0.shape != (batch, n_heads, d_k, num_slots):
        raise ValueError("K initial state must have shape [B, H, Dk, M].")
    if v0.shape != (batch, n_heads, num_slots, d_v):
        raise ValueError("V initial state must have shape [B, H, M, Dv].")
    if lambda0.shape != (batch, n_heads):
        raise ValueError("Lambda initial state must have shape [B, H].")
    return (
        k0.to(device=device, dtype=torch.float32).contiguous(),
        v0.to(device=device, dtype=torch.float32).contiguous(),
        lambda0.to(device=device, dtype=torch.float32).contiguous(),
    )
