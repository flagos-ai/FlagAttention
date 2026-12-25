# Copyright 2024 SageAttention Team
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

import logging
import os

import torch
import triton
import triton.language as tl

try:
    from triton.backends.mthreads.compiler import MUSAOptions
except ImportError:
    MUSAOptions = None

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None


try:
    import triton.experimental.tle.language as tle
    from triton.experimental.tle import get_supported_primitives
except ImportError:
    tle = None


def _has_overlap():
    if tle is None:
        return False
    required = ("alloc", "alloc_barrier", "copy", "store_tensor", "barrier_wait", "wgmma", "wgmma_wait")
    try:
        supported = get_supported_primitives()
    except (AttributeError, TypeError, NotImplementedError):
        return False
    return all(f"gpu.{name}" in supported and hasattr(tle.gpu, name) for name in required)


_LOGGER = logging.getLogger(__name__)
_TME_BLOCK_M = 64
_BLOCK_N = 64
# MP31 crossover measured with quantization and forward together. Shorter
# dot products need more scores to amortize descriptor setup.
_MIN_TME_SCORES = {64: 96 << 20, 128: 64 << 20}
_HAS_OVERLAP = _has_overlap()
_VECTOR_OPTIONS = {"fp32_vector_width": 4, "mp31_vector_arithmetic": True, "local_max_vector_width": 4}
if not all(hasattr(MUSAOptions, name) for name in _VECTOR_OPTIONS):
    _VECTOR_OPTIONS = {}


def _exp2_options():
    if hasattr(MUSAOptions, "exp2_vector_width") and hasattr(MUSAOptions, "exp2_native"):
        return {"exp2_vector_width": 2, "exp2_native": True}
    return {}


_EXP2_OPTIONS = _exp2_options()


@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    Q_scale,
    K_scale,
    Out,
    mask,
    Lse,
    stride_qz,
    stride_qh,
    stride_qn,
    stride_qd,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_oz,
    stride_oh,
    stride_on,
    stride_maskz,
    stride_maskh,
    stride_maskm,
    stride_maskn,
    qo_len,
    kv_len,
    H: tl.constexpr,
    num_kv_groups: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_SCALE_BLOCK: tl.constexpr,
    K_SCALE_BLOCK: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    HAS_MASK: tl.constexpr,
    MASK_IS_BOOL: tl.constexpr,
    USE_INT8_DOT: tl.constexpr,
    EVEN_Q: tl.constexpr,
    EVEN_KV: tl.constexpr,
    CAUSAL: tl.constexpr,
    USE_TME: tl.constexpr,
    OVERLAP: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_h = tl.program_id(1).to(tl.int64)
    off_z = tl.program_id(2).to(tl.int64)

    q_scale_offset = (off_z * H + off_h) * tl.cdiv(qo_len, Q_SCALE_BLOCK)
    k_scale_offset = (off_z * (H // num_kv_groups) + off_h // num_kv_groups) * tl.cdiv(kv_len, K_SCALE_BLOCK)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)

    Q_ptrs = Q + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qn + offs_k[None, :] * stride_qd
    # Programs may be smaller than the 128-row Q quantization group; adjacent
    # programs then share the same scale without changing quantization semantics.
    if BLOCK_M == Q_SCALE_BLOCK:
        q_scale_idx = start_m
    else:
        q_scale_idx = (start_m * BLOCK_M) // Q_SCALE_BLOCK
    Q_scale_ptr = Q_scale + q_scale_offset + q_scale_idx
    bh = (off_z * (H // num_kv_groups) + off_h // num_kv_groups).to(tl.int32)
    if USE_TME:
        K_ptrs = K
        V_ptrs = V
    else:
        K_ptrs = (
            K
            + off_z * stride_kz
            + (off_h // num_kv_groups) * stride_kh
            + offs_n[None, :] * stride_kn
            + offs_k[:, None] * stride_kk
        )
        V_ptrs = (
            V
            + off_z * stride_vz
            + (off_h // num_kv_groups) * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_k[None, :] * stride_vd
        )
    K_scale_ptr = K_scale + k_scale_offset
    O_ptrs = Out + off_z * stride_oz + off_h * stride_oh + offs_m[:, None] * stride_on + offs_k[None, :]

    if HAS_MASK:
        mask_ptrs = (
            mask
            + off_z * stride_maskz
            + off_h * stride_maskh
            + offs_m[:, None].to(tl.int64) * stride_maskm
            + offs_n[None, :] * stride_maskn
        )
    else:
        mask_ptrs = mask

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if EVEN_Q:
        q = tl.load(Q_ptrs)
    else:
        q = tl.load(Q_ptrs, mask=offs_m[:, None] < qo_len, other=0)
    q_scale = tl.load(Q_scale_ptr)
    end = kv_len
    if CAUSAL:
        end = tl.minimum(kv_len, (tl.program_id(0) + 1) * BLOCK_M)
    if OVERLAP:
        vs = tle.gpu.alloc((BLOCK_N, HEAD_DIM), dtype=tl.float16)
        vb = tle.gpu.alloc_barrier(expect_bytes=BLOCK_N * HEAD_DIM * 2)
    for start_n in range(0, end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k_valid = offs_n[None, :] < (kv_len - start_n)
        if USE_TME:
            k = K_ptrs.load([bh * HEAD_DIM, start_n])
        elif EVEN_KV:
            k = tl.load(K_ptrs)
        else:
            k = tl.load(K_ptrs, mask=k_valid, other=0)
        if OVERLAP:
            # Issue V before QK and wait only when PV needs it.
            tle.gpu.copy(V_ptrs, vs, (BLOCK_N, HEAD_DIM), (bh * kv_len + start_n, 0), barrier=vb)
        k_scale = tl.load(K_scale_ptr)

        if USE_INT8_DOT:
            qk = tl.dot(q, k).to(tl.float32)
        else:
            qk = tl.dot(q.to(tl.float16), k.to(tl.float16), out_dtype=tl.float32)
        qk *= q_scale * k_scale

        if HAS_MASK:
            mask_valid = (offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n)
            if MASK_IS_BOOL:
                mask_block = tl.load(
                    mask_ptrs + start_n.to(tl.int64) * stride_maskn,
                    mask=mask_valid,
                    other=False,
                )
                qk = tl.where(mask_block, qk, -float("inf"))
            else:
                mask_block = tl.load(
                    mask_ptrs + start_n.to(tl.int64) * stride_maskn,
                    mask=mask_valid,
                    other=0.0,
                )
                qk += mask_block
        if not EVEN_KV:
            qk = tl.where(k_valid, qk, -float("inf"))
        if CAUSAL:
            # Only tiles intersecting the diagonal need a per-element mask.
            if start_n + BLOCK_N > tl.program_id(0) * BLOCK_M:
                qk = tl.where(offs_m[:, None] >= start_n + offs_n[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        # Avoid -inf - (-inf) before the first visible key.
        ref = m_ij
        if HAS_MASK:
            ref = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        qk -= ref[:, None]
        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)

        alpha = tl.math.exp2(m_i - ref)
        l_i = l_i * alpha + l_ij
        acc *= alpha[:, None]

        # Accumulate in FP32 to avoid overflow for large V.
        if OVERLAP:
            ps = tle.gpu.alloc((BLOCK_M, BLOCK_N), dtype=tl.float16)
            tle.gpu.store_tensor(p.to(tl.float16), ps)
            tle.gpu.barrier_wait(vb, phaseIdx=start_n // BLOCK_N)
            acc = tle.gpu.wgmma(ps, vs, acc)
            acc = tle.gpu.wgmma_wait(0, acc)
            # All warps must finish reading V before the next TME copy.
            tl.debug_barrier()
        else:
            if USE_TME:
                v = V_ptrs.load([bh * kv_len + start_n, 0])
            elif EVEN_KV:
                v = tl.load(V_ptrs)
            else:
                v = tl.load(V_ptrs, mask=offs_n[:, None] < (kv_len - start_n), other=0.0)
            acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float32)
        m_i = m_ij

        K_scale_ptr += 1
        if not USE_TME:
            K_ptrs += BLOCK_N * stride_kn
            V_ptrs += BLOCK_N * stride_vn

    denom = tl.where(l_i > 0, l_i, 1.0) if HAS_MASK else l_i
    acc /= denom[:, None]
    if EVEN_Q:
        tl.store(O_ptrs, acc.to(Out.type.element_ty))
    else:
        tl.store(O_ptrs, acc.to(Out.type.element_ty), mask=offs_m[:, None] < qo_len)

    if RETURN_LSE:
        lse_ptrs = Lse + (off_z * qo_len * H + off_h * qo_len) + offs_m
        if EVEN_Q:
            tl.store(lse_ptrs, tl.log2(l_i) + m_i)
        else:
            tl.store(lse_ptrs, tl.log2(l_i) + m_i, mask=offs_m < qo_len)


def _shape_and_strides(q, k, v, o, tensor_layout):
    if tensor_layout == "HND":
        b, h_qo, qo_len, head_dim = q.shape
        _, h_kv, kv_len, _ = k.shape
        q_strides = (q.stride(0), q.stride(1), q.stride(2))
        k_strides = (k.stride(0), k.stride(1), k.stride(2), k.stride(3))
        v_strides = (v.stride(0), v.stride(1), v.stride(2))
        o_strides = (o.stride(0), o.stride(1), o.stride(2))
    elif tensor_layout == "NHD":
        b, qo_len, h_qo, head_dim = q.shape
        _, kv_len, h_kv, _ = k.shape
        q_strides = (q.stride(0), q.stride(2), q.stride(1))
        k_strides = (k.stride(0), k.stride(2), k.stride(1), k.stride(3))
        v_strides = (v.stride(0), v.stride(2), v.stride(1))
        o_strides = (o.stride(0), o.stride(2), o.stride(1))
    else:
        raise NotImplementedError(f"Unknown tensor layout: {tensor_layout}")

    return (
        b,
        h_qo,
        h_kv,
        qo_len,
        kv_len,
        head_dim,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
    )


def _validate_forward_inputs(q, k, v, q_scale, k_scale, tensor_layout, attn_mask):
    if q.dtype != torch.int8 or k.dtype != torch.int8:
        raise NotImplementedError("MUSA SageAttention expects q and k to have dtype torch.int8")
    if v.dtype != torch.float16:
        raise NotImplementedError("MUSA SageAttention currently expects v to have dtype torch.float16")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise NotImplementedError("MUSA SageAttention scales must have dtype torch.float32")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k and v must be rank-4 tensors")
    if tensor_layout not in {"HND", "NHD"}:
        raise NotImplementedError(f"Unknown tensor layout: {tensor_layout}")
    if attn_mask is not None and (
        attn_mask.ndim != 4 or attn_mask.dtype not in (torch.bool, torch.float16, torch.bfloat16, torch.float32)
    ):
        raise NotImplementedError("attn_mask must be a rank-4 bool or floating-point tensor")
    if not q_scale.is_contiguous() or not k_scale.is_contiguous():
        raise NotImplementedError("q_scale and k_scale must be contiguous")


def _tme_fallback_reason(k, v, tensor_layout, num_scores):
    """Return the first obstacle to using the MP31 descriptor path."""
    if TensorDescriptor is None:
        return "TensorDescriptor is unavailable"
    if num_scores < _MIN_TME_SCORES[k.shape[-1]]:
        return "attention grid too small to amortize descriptor setup"
    if torch.musa.get_device_capability(k.device) != (3, 1):
        return "TME kernels require MP31"

    # Check physical packing, including NHD views of head-major storage.
    if tensor_layout == "NHD":
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
    b, h_kv, kv_len, head_dim = k.shape
    # V is flattened across heads. A partial tile could read the next
    # head and propagate NaNs through zero attention weights.
    if kv_len % _BLOCK_N:
        return "partial KV tile"
    if b * h_kv * max(kv_len, head_dim) >= 2**31:
        return "flattened descriptor coordinates exceed int32"
    if not k.transpose(-1, -2).is_contiguous():
        return "K must be packed in BHDN order"
    if not v.is_contiguous():
        return "V must be packed in BHND order"
    if (k.data_ptr() | v.data_ptr()) % 16:
        return "K and V addresses must be 16-byte aligned"
    return None


def _select_launch_config(head_dim, qo_len, kv_len, k_stride_n, has_mask, return_lse, use_tme):
    """Select query tile height and pipeline depth for the chosen load path."""
    if use_tme:
        return _TME_BLOCK_M, 1
    aligned = not has_mask and not return_lse and kv_len % _BLOCK_N == 0
    if aligned and k_stride_n == 1 and qo_len % 128 == 0:
        return 64, 1
    if head_dim == 64:
        return 128, 1
    return 64, 2 if aligned and qo_len % 64 == 0 else 1


def forward(
    q,
    k,
    v,
    q_scale,
    k_scale,
    tensor_layout="HND",
    attn_mask=None,
    output_dtype=torch.float16,
    return_lse=False,
    maxnreg=None,
    is_causal=False,
):
    if is_causal and attn_mask is not None:
        raise ValueError("is_causal cannot be combined with attn_mask")
    if maxnreg is not None:
        if not isinstance(maxnreg, int) or isinstance(maxnreg, bool) or maxnreg <= 0:
            raise ValueError("maxnreg must be positive")
        if not hasattr(MUSAOptions, "maxnreg"):
            raise NotImplementedError("This MUSA compiler does not support maxnreg")
    _validate_forward_inputs(q, k, v, q_scale, k_scale, tensor_layout, attn_mask)

    if q.device.type != "musa" or any(
        t is not None and t.device != q.device for t in (k, v, q_scale, k_scale, attn_mask)
    ):
        raise ValueError("Attention inputs must be on the same MUSA device")
    o = torch.empty(q.shape, dtype=output_dtype, device=q.device)
    (
        b,
        h_qo,
        h_kv,
        qo_len,
        kv_len,
        head_dim,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
    ) = _shape_and_strides(q, k, v, o, tensor_layout)

    if is_causal and qo_len != kv_len:
        raise ValueError("Causal attention requires equal Q and K lengths")
    if min(b, h_qo, h_kv) < 1:
        raise ValueError("Batch and head counts must be positive")
    if head_dim not in (64, 128):
        raise NotImplementedError(f"MUSA SageAttention supports head_dim 64 or 128, got {head_dim}")
    if h_qo % h_kv != 0:
        raise ValueError("The number of query heads must be divisible by KV heads")
    if qo_len <= 0 or kv_len <= 0:
        raise ValueError("Query and KV sequence lengths must be positive")

    if tensor_layout == "HND":
        expected_k_shape = (b, h_kv, kv_len, head_dim)
        expected_v_shape = expected_k_shape
    else:
        expected_k_shape = (b, kv_len, h_kv, head_dim)
        expected_v_shape = expected_k_shape
    if tuple(k.shape) != expected_k_shape:
        raise ValueError(f"k must have shape {expected_k_shape}, got {tuple(k.shape)}")
    if tuple(v.shape) != expected_v_shape:
        raise ValueError(f"v must have shape {expected_v_shape}, got {tuple(v.shape)}")

    expected_q_blocks = triton.cdiv(qo_len, 128)
    expected_k_blocks = triton.cdiv(kv_len, 64)
    if q_scale.shape != (b, h_qo, expected_q_blocks):
        raise ValueError(f"q_scale must have shape {(b, h_qo, expected_q_blocks)}, got {tuple(q_scale.shape)}")
    if k_scale.shape != (b, h_kv, expected_k_blocks):
        raise ValueError(f"k_scale must have shape {(b, h_kv, expected_k_blocks)}, got {tuple(k_scale.shape)}")

    if attn_mask is not None:
        expected_mask = (b, h_qo, qo_len, kv_len)
        if tuple(attn_mask.shape) != expected_mask:
            raise ValueError(f"attn_mask must have shape {expected_mask}, got {tuple(attn_mask.shape)}")
        mask_strides = attn_mask.stride()
    else:
        mask_strides = (0, 0, 0, 0)

    if return_lse:
        lse = torch.empty((b, h_qo, qo_len), dtype=torch.float32, device=q.device)
    else:
        lse = torch.empty((0,), dtype=torch.float32, device="cpu")

    # A partially filled query tile still performs the full matrix products.
    tiled_q_len = ((qo_len + _TME_BLOCK_M - 1) // _TME_BLOCK_M) * _TME_BLOCK_M
    reason = _tme_fallback_reason(k, v, tensor_layout, b * h_qo * tiled_q_len * kv_len)
    use_tme = reason is None
    if not use_tme:
        _LOGGER.debug("SageAttention using pointer loads: %s", reason)
    block_m, num_stages = _select_launch_config(
        head_dim, qo_len, kv_len, k_strides[2], attn_mask is not None, return_lse, use_tme
    )
    # D=64 benefits from predicated loads on MP31 even for aligned inputs.
    use_aligned_io = head_dim == 128
    grid = (triton.cdiv(qo_len, block_m), h_qo, b)
    # Let the compiler choose vector widths for boolean mask loads.
    mask_is_bool = attn_mask is not None and attn_mask.dtype == torch.bool
    with torch.musa.device(q.device):
        k_arg, v_arg = k, v
        if use_tme:
            k_arg = TensorDescriptor(k, [b * h_kv * head_dim, kv_len], [kv_len, 1], [head_dim, _BLOCK_N])
            v_arg = TensorDescriptor(v, [b * h_kv * kv_len, head_dim], [head_dim, 1], [_BLOCK_N, head_dim])
        _attn_fwd[grid](
            q,
            k_arg,
            v_arg,
            q_scale,
            k_scale,
            o,
            attn_mask,
            lse,
            *q_strides,
            q.stride(3),
            *k_strides,
            *v_strides,
            v.stride(3),
            *o_strides,
            *mask_strides,
            qo_len,
            kv_len,
            H=h_qo,
            num_kv_groups=h_qo // h_kv,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=_BLOCK_N,
            Q_SCALE_BLOCK=128,
            K_SCALE_BLOCK=64,
            RETURN_LSE=return_lse,
            HAS_MASK=attn_mask is not None,
            MASK_IS_BOOL=mask_is_bool,
            USE_INT8_DOT=os.environ.get("FLAG_ATTN_MTHREADS_INT8_DOT", "1") != "0",
            CAUSAL=is_causal,
            USE_TME=use_tme,
            OVERLAP=use_tme and is_causal and _HAS_OVERLAP,
            EVEN_Q=use_aligned_io and qo_len % block_m == 0,
            EVEN_KV=use_aligned_io and kv_len % _BLOCK_N == 0,
            num_warps=8,
            num_stages=num_stages,
            **({"maxnreg": maxnreg} if maxnreg is not None else {}),
            **_EXP2_OPTIONS,
            **(_VECTOR_OPTIONS if use_tme and not mask_is_bool else {}),
        )
    return o, lse
