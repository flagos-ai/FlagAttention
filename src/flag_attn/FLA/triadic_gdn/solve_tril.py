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

"""Unit lower-triangular matrix inversion ``(I + A)^{-1}`` in pure Triton."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices


@triton.jit
def _invert_unit_lower_16x16(N):
    """Exact inverse ``(I - N)^{-1}`` for strictly lower-triangular ``16x16`` FP32 tile ``N``.

    Uses Neumann doubling: ``(I - N)^{-1} = (I + N)(I + N^2)(I + N^4)(I + N^8)`` since ``N^16 == 0``.
    """
    N2 = tl.dot(N, N, input_precision="ieee")
    P2 = N + N2 + tl.dot(N, N2, input_precision="ieee")
    N4 = tl.dot(N2, N2, input_precision="ieee")
    P4 = P2 + N4 + tl.dot(P2, N4, input_precision="ieee")
    N8 = tl.dot(N4, N4, input_precision="ieee")
    P8 = P4 + N8 + tl.dot(P4, N8, input_precision="ieee")
    o = tl.arange(0, 16)
    return tl.where(o[:, None] == o[None, :], 1.0, tl.where(o[:, None] > o[None, :], P8, 0.0))


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def solve_tril_16_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_i = tl.arange(0, 16)
    o_t = i_t * 16 + o_i
    m_t = o_t < T
    p_A = (bos + o_t[:, None]) * (H * 16) + i_h * 16 + o_i[None, :]
    b_A = tl.load(A + p_A, mask=m_t[:, None], other=0.0).to(tl.float32)
    N = tl.where(o_i[:, None] > o_i[None, :], -b_A, 0.0)
    M = _invert_unit_lower_16x16(N)
    tl.store(Ai + p_A, M.to(Ai.dtype.element_ty), mask=m_t[:, None])


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def solve_tril_32_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_i = tl.arange(0, 16)
    m_tril = o_i[:, None] > o_i[None, :]
    A_base = A + (bos * H + i_h) * 32
    Ai_base = Ai + (bos * H + i_h) * 32

    t0 = i_t * 32 + o_i
    t1 = i_t * 32 + 16 + o_i
    m0 = t0 < T
    m1 = t1 < T

    A11 = tl.load(A_base + t0[:, None] * (H * 32) + o_i[None, :], mask=m0[:, None], other=0.0).to(tl.float32)
    A22 = tl.load(A_base + t1[:, None] * (H * 32) + (16 + o_i)[None, :], mask=m1[:, None], other=0.0).to(tl.float32)
    A21 = tl.load(A_base + t1[:, None] * (H * 32) + o_i[None, :], mask=m1[:, None], other=0.0).to(tl.float32)

    M11 = _invert_unit_lower_16x16(tl.where(m_tril, -A11, 0.0))
    M22 = _invert_unit_lower_16x16(tl.where(m_tril, -A22, 0.0))
    M21 = -tl.dot(tl.dot(M22, A21, input_precision="ieee"), M11, input_precision="ieee")

    zeros_16 = tl.zeros([16, 16], dtype=tl.float32).to(Ai.dtype.element_ty)
    tl.store(Ai_base + t0[:, None] * (H * 32) + o_i[None, :], M11.to(Ai.dtype.element_ty), mask=m0[:, None])
    tl.store(Ai_base + t0[:, None] * (H * 32) + (16 + o_i)[None, :], zeros_16, mask=m0[:, None])
    tl.store(Ai_base + t1[:, None] * (H * 32) + o_i[None, :], M21.to(Ai.dtype.element_ty), mask=m1[:, None])
    tl.store(Ai_base + t1[:, None] * (H * 32) + (16 + o_i)[None, :], M22.to(Ai.dtype.element_ty), mask=m1[:, None])


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def solve_tril_64_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_i = tl.arange(0, 16)
    m_tril = o_i[:, None] > o_i[None, :]
    A_base = A + (bos * H + i_h) * 64
    Ai_base = Ai + (bos * H + i_h) * 64

    t0 = i_t * 64 + o_i
    t1 = i_t * 64 + 16 + o_i
    t2 = i_t * 64 + 32 + o_i
    t3 = i_t * 64 + 48 + o_i
    m0 = t0 < T
    m1 = t1 < T
    m2 = t2 < T
    m3 = t3 < T

    A11 = tl.load(A_base + t0[:, None] * (H * 64) + o_i[None, :], mask=m0[:, None], other=0.0).to(tl.float32)
    A22 = tl.load(A_base + t1[:, None] * (H * 64) + (16 + o_i)[None, :], mask=m1[:, None], other=0.0).to(tl.float32)
    A33 = tl.load(A_base + t2[:, None] * (H * 64) + (32 + o_i)[None, :], mask=m2[:, None], other=0.0).to(tl.float32)
    A44 = tl.load(A_base + t3[:, None] * (H * 64) + (48 + o_i)[None, :], mask=m3[:, None], other=0.0).to(tl.float32)

    M11 = _invert_unit_lower_16x16(tl.where(m_tril, -A11, 0.0))
    M22 = _invert_unit_lower_16x16(tl.where(m_tril, -A22, 0.0))
    M33 = _invert_unit_lower_16x16(tl.where(m_tril, -A33, 0.0))
    M44 = _invert_unit_lower_16x16(tl.where(m_tril, -A44, 0.0))

    A21 = tl.load(A_base + t1[:, None] * (H * 64) + o_i[None, :], mask=m1[:, None], other=0.0).to(tl.float32)
    A31 = tl.load(A_base + t2[:, None] * (H * 64) + o_i[None, :], mask=m2[:, None], other=0.0).to(tl.float32)
    A32 = tl.load(A_base + t2[:, None] * (H * 64) + (16 + o_i)[None, :], mask=m2[:, None], other=0.0).to(tl.float32)
    A41 = tl.load(A_base + t3[:, None] * (H * 64) + o_i[None, :], mask=m3[:, None], other=0.0).to(tl.float32)
    A42 = tl.load(A_base + t3[:, None] * (H * 64) + (16 + o_i)[None, :], mask=m3[:, None], other=0.0).to(tl.float32)
    A43 = tl.load(A_base + t3[:, None] * (H * 64) + (32 + o_i)[None, :], mask=m3[:, None], other=0.0).to(tl.float32)

    M21 = -tl.dot(tl.dot(M22, A21, input_precision="ieee"), M11, input_precision="ieee")
    M32 = -tl.dot(tl.dot(M33, A32, input_precision="ieee"), M22, input_precision="ieee")
    M43 = -tl.dot(tl.dot(M44, A43, input_precision="ieee"), M33, input_precision="ieee")

    M31 = -tl.dot(
        M33,
        tl.dot(A31, M11, input_precision="ieee") + tl.dot(A32, M21, input_precision="ieee"),
        input_precision="ieee",
    )
    M42 = -tl.dot(
        M44,
        tl.dot(A42, M22, input_precision="ieee") + tl.dot(A43, M32, input_precision="ieee"),
        input_precision="ieee",
    )
    M41 = -tl.dot(
        M44,
        tl.dot(A41, M11, input_precision="ieee")
        + tl.dot(A42, M21, input_precision="ieee")
        + tl.dot(A43, M31, input_precision="ieee"),
        input_precision="ieee",
    )

    zeros_16 = tl.zeros([16, 16], dtype=tl.float32).to(Ai.dtype.element_ty)
    tl.store(Ai_base + t0[:, None] * (H * 64) + o_i[None, :], M11.to(Ai.dtype.element_ty), mask=m0[:, None])
    tl.store(Ai_base + t0[:, None] * (H * 64) + (16 + o_i)[None, :], zeros_16, mask=m0[:, None])
    tl.store(Ai_base + t0[:, None] * (H * 64) + (32 + o_i)[None, :], zeros_16, mask=m0[:, None])
    tl.store(Ai_base + t0[:, None] * (H * 64) + (48 + o_i)[None, :], zeros_16, mask=m0[:, None])

    tl.store(Ai_base + t1[:, None] * (H * 64) + o_i[None, :], M21.to(Ai.dtype.element_ty), mask=m1[:, None])
    tl.store(Ai_base + t1[:, None] * (H * 64) + (16 + o_i)[None, :], M22.to(Ai.dtype.element_ty), mask=m1[:, None])
    tl.store(Ai_base + t1[:, None] * (H * 64) + (32 + o_i)[None, :], zeros_16, mask=m1[:, None])
    tl.store(Ai_base + t1[:, None] * (H * 64) + (48 + o_i)[None, :], zeros_16, mask=m1[:, None])

    tl.store(Ai_base + t2[:, None] * (H * 64) + o_i[None, :], M31.to(Ai.dtype.element_ty), mask=m2[:, None])
    tl.store(Ai_base + t2[:, None] * (H * 64) + (16 + o_i)[None, :], M32.to(Ai.dtype.element_ty), mask=m2[:, None])
    tl.store(Ai_base + t2[:, None] * (H * 64) + (32 + o_i)[None, :], M33.to(Ai.dtype.element_ty), mask=m2[:, None])
    tl.store(Ai_base + t2[:, None] * (H * 64) + (48 + o_i)[None, :], zeros_16, mask=m2[:, None])

    tl.store(Ai_base + t3[:, None] * (H * 64) + o_i[None, :], M41.to(Ai.dtype.element_ty), mask=m3[:, None])
    tl.store(Ai_base + t3[:, None] * (H * 64) + (16 + o_i)[None, :], M42.to(Ai.dtype.element_ty), mask=m3[:, None])
    tl.store(Ai_base + t3[:, None] * (H * 64) + (32 + o_i)[None, :], M43.to(Ai.dtype.element_ty), mask=m3[:, None])
    tl.store(Ai_base + t3[:, None] * (H * 64) + (48 + o_i)[None, :], M44.to(Ai.dtype.element_ty), mask=m3[:, None])


def solve_tril(
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute ``(I + tril(A, -1))^{-1}`` for strictly lower-triangular chunk blocks."""
    B, T, H, BT = A.shape
    if BT not in (16, 32, 64):
        raise ValueError(f"Unsupported chunk size BT={BT}; expected 16, 32, or 64.")
    out_dtype = A.dtype if output_dtype is None else output_dtype
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    Ai = torch.empty_like(A, dtype=out_dtype)
    if NT == 0:
        return Ai

    if BT == 16:
        solve_tril_16_kernel[(NT, B * H)](
            A=A, Ai=Ai, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, T=T, H=H, num_warps=2, num_stages=1
        )
    elif BT == 32:
        solve_tril_32_kernel[(NT, B * H)](
            A=A, Ai=Ai, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, T=T, H=H, num_warps=4, num_stages=1
        )
    else:
        solve_tril_64_kernel[(NT, B * H)](
            A=A, Ai=Ai, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, T=T, H=H, num_warps=4, num_stages=1
        )
    return Ai
