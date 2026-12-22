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

"""Shared Triton helpers for portable pure-Triton MesaNet kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.utils import is_nvidia_blackwell_device, is_nvidia_hopper_device
from flag_attn.utils import has_triton_tle, input_guard

RCP_LN2 = 1.4426950408889634


def is_nvidia_vendor() -> bool:
    """Return whether the active FlagAttention backend vendor is NVIDIA."""
    return runtime.device.vendor_name == "nvidia"


def nvidia_maxnreg_kwargs() -> dict[str, int]:
    """Return the NVIDIA register cap hint without affecting other vendors."""
    return {"maxnreg": 255} if is_nvidia_vendor() else {}


def ampere_maxnreg_kwargs() -> dict[str, int]:
    """Return Ampere-only register cap kwargs matching upstream FLA autotuning."""
    if is_nvidia_vendor() and not is_nvidia_hopper_device() and not is_nvidia_blackwell_device():
        return {"maxnreg": 255}
    return {}


def prune_hopper_flagtree_bk64_configs(configs, named_args, **kwargs):
    """Avoid FlagTree SM90 single-warpgroup (num_warps=4) WGMMA miscompile on BK <= 64."""
    if (
        is_nvidia_vendor()
        and is_nvidia_hopper_device()
        and has_triton_tle()
        and named_args.get("BK", 0) <= 64
    ):
        pruned = [cfg for cfg in configs if cfg.num_warps != 4]
        return pruned or configs
    return configs


@triton.jit
def unflatten_program_id(X: tl.constexpr, Y: tl.constexpr = None):
    """Recover int64 x-fastest 2D/3D indices from a 1D launch grid."""
    pid = tl.program_id(0).to(tl.int64)
    if Y is None:
        return pid % X, pid // X
    return pid % X, (pid // X) % Y, pid // (X * Y)


if is_nvidia_vendor() and is_nvidia_blackwell_device():

    @triton.jit
    def safe_dot(a, b, allow_tf32: tl.constexpr = None):
        """Compute tl.dot with the SM100/SM120 TritonGPUHoistTMEMAlloc workaround."""
        if allow_tf32 is None:
            res = tl.dot(a, b)
        else:
            res = tl.dot(a, b, allow_tf32=allow_tf32)
        return tl.inline_asm_elementwise(
            asm="mov.f32 $0, $1;",
            constraints="=r,r",
            args=[res],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

else:

    @triton.jit
    def safe_dot(a, b, allow_tf32: tl.constexpr = None):
        """Compute standard tl.dot on non-Blackwell devices."""
        if allow_tf32 is None:
            return tl.dot(a, b)
        return tl.dot(a, b, allow_tf32=allow_tf32)


@triton.heuristics(
    {
        "HAS_SCALE": lambda args: args["scale"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _mesa_chunk_local_cumsum_scalar_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    offs = (bos + o_t) * H + i_h
    b_s = tl.load(s + offs, mask=m_t, other=0.0).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0)
    if REVERSE:
        b_z = tl.sum(b_s, axis=0)
        b_o = -b_o + b_z + b_s
    if HAS_SCALE:
        b_o *= scale
    tl.store(o + offs, b_o.to(o.dtype.element_ty), mask=m_t)


@input_guard
def mesa_chunk_local_cumsum(
    g: torch.Tensor,
    chunk_size: int = 64,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float32,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    """Pointer-based chunk-local scalar cumsum for 3D `[B, T, H]` gates (Triton 3.9+ safe)."""
    B, T, H = g.shape
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    out = torch.empty_like(g, dtype=output_dtype or g.dtype)
    grid = (NT, B * H)
    _mesa_chunk_local_cumsum_scalar_kernel[grid](
        s=g,
        o=out,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        BT=BT,
        REVERSE=reverse,
        num_warps=2,
    )
    return out
