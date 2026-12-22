# Copyright 2026 FlagOS Contributors
# Copyright 2023 BAAI
# SPDX-License-Identifier: Apache-2.0

"""Ascend backend for ACP-enabled Forgetting Attention (forward only).

The attention kernel uses the portable reference's online softmax order and
reads grouped K/V heads directly. ACP carries the first retained key block
between query tiles. Device FP32 prefix sums can round in different directions
at adjacent block ends, even when every log gate is nonpositive.
"""

import math
import struct

import torch
import triton
import triton.language as tl

from flag_attn.forgetting.launch import record_launch

# ACP uses the public preparation's 128-query groups. Wide heads split the
# computation into 64-row tiles while sharing the group's pruning decision.
_ACP_BLOCK_M = 128
_NUM_WARPS = 4
_NUM_STAGES = 1
# The midpoint between the largest finite FP32 value and 2**128 rounds to Inf.
_FP32_OVERFLOW = float.fromhex("0x1.ffffffp+127")
_INDEX_LIMIT = (1 << 31) - 1


def _launch_kernel(kernel, grid, args, kwargs):
    """Submit a kernel through FlagTree's supported Ascend launch interface."""
    compiled = kernel[grid](*args, **dict(kwargs, enable_auto_blockify=False))
    if hasattr(compiled, "result"):
        compiled = compiled.result()
    return compiled


def _check_index_range(tensors, batch, heads, keys):
    """Reject inputs whose realised or materialised size can wrap INT32.

    The shape terms bound the logical kernel index spaces that no single
    tensor's ``numel`` implies: the score/anchor plane ``B*H*N`` (query heads,
    so K/V's narrower head count does not bound it) and the padded
    query/start row ``N + ACP_BLOCK_M``. A tensor's ``numel`` bounds both its
    dense span and any copy made by ``.contiguous()``, so this also rejects a
    zero-stride view whose materialisation would exceed INT32 before the copy.
    Relative offsets of non-dense views are checked after the copy by
    :func:`_check_relative_offsets`.
    """
    if max(batch * heads * keys, keys + _ACP_BLOCK_M) > _INDEX_LIMIT:
        raise ValueError("Ascend forgetting attention shape exceeds the 32-bit index range")
    for tensor in tensors:
        if tensor.numel() > _INDEX_LIMIT:
            raise ValueError(
                "Ascend forgetting attention input would materialise more than the 32-bit index range"
            )


def _check_relative_offsets(tensors):
    """Bound the index arithmetic relative to each tensor's base pointer.

    Triton passes ``tensor.data_ptr()``, which already includes
    ``storage_offset``; kernel indices are relative to that base, so the
    storage offset must not be added here. A contiguous tensor's span is its
    ``numel - 1``; avoiding a stride loop keeps the hot launch path cheap.
    """
    for tensor in tensors:
        if tensor.is_contiguous():
            span = max(tensor.numel() - 1, 0)
        else:
            span = 0
            for size, stride in zip(tensor.shape, tensor.stride()):
                if size:
                    span += (size - 1) * stride
        if span > _INDEX_LIMIT:
            raise ValueError("Ascend forgetting attention view exceeds the 32-bit index range")


@triton.jit
def _decode_qk_kernel(Q, K, SCORES, N, num_groups,
                      sqb, sqh, sqd, skb, skh, skn, skd,
                      HEADS, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
                      BLOCK_K: tl.constexpr):
    """Compute independent decode scores in tiles that fit Ascend's vector buffer."""
    h, b = tl.program_id(1), tl.program_id(2)
    n = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
    d = tl.arange(0, BLOCK_D)
    q = tl.load(Q + b * sqb + h * sqh + d[:, None] * sqd, mask=(d < HEAD_DIM)[:, None], other=0.0)
    k = tl.load(K + b * skb + (h // num_groups) * skh + d[:, None] * skd + n[None, :] * skn,
                mask=(d < HEAD_DIM)[:, None] & (n < N)[None, :], other=0.0)
    scores = tl.sum((q * k).to(tl.float32), axis=0)
    tl.store(SCORES + (b * HEADS + h) * N + n, scores, mask=n < N)


@triton.jit
def _fwd_kernel(
    Q, K, V, LOG_LAMBDA, SEQ_START, START_INDEX, SCORES, sm_scale, O,
    stride_qz: tl.constexpr, stride_qh: tl.constexpr, stride_qm: tl.constexpr, stride_qk: tl.constexpr,
    stride_kz: tl.constexpr, stride_kh: tl.constexpr, stride_kn: tl.constexpr, stride_kk: tl.constexpr,
    stride_vz: tl.constexpr, stride_vh: tl.constexpr, stride_vn: tl.constexpr, stride_vk: tl.constexpr,
    stride_lz: tl.constexpr, stride_lh: tl.constexpr, stride_ln: tl.constexpr,
    stride_sz: tl.constexpr, stride_sh: tl.constexpr, stride_sm: tl.constexpr,
    stride_oz: tl.constexpr, stride_oh: tl.constexpr, stride_om: tl.constexpr, stride_ok: tl.constexpr,
    M: tl.constexpr, N: tl.constexpr, P_SEQ: tl.constexpr, num_groups: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
    GROUPS_PER_PROGRAM: tl.constexpr,
    ACP_BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_SEQ_START: tl.constexpr,
    IS_ADAPTIVE: tl.constexpr, DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr, SINGLE_KEY: tl.constexpr, PRECOMPUTED: tl.constexpr,
):
    input_dtype = Q.dtype.element_ty
    start_m_base = tl.program_id(0) * GROUPS_PER_PROGRAM
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)

    log2e: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * log2e

    off_hk = off_h // num_groups
    Q += off_z * stride_qz + off_h * stride_qh
    K += off_z * stride_kz + off_hk * stride_kh
    V += off_z * stride_vz + off_hk * stride_vh
    LOG_LAMBDA += off_z * stride_lz + off_h * stride_lh
    O += off_z * stride_oz + off_h * stride_oh

    for tile_offset in range(GROUPS_PER_PROGRAM):
        start_m = start_m_base + tile_offset
        if start_m * BLOCK_M < M:
            offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n_base = tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_DMODEL)
            mask_d = tl.full((BLOCK_DMODEL,), True, tl.int1)
            if HEAD_DIM != BLOCK_DMODEL:
                mask_d = offs_k < HEAD_DIM
            mask_m = tl.full((BLOCK_M,), True, tl.int1)
            if not DIVISIBLE_M:
                mask_m = offs_m < M

            if BLOCK_M == 1 and not PRECOMPUTED:
                # Load the query as a column for the decode reduction.
                q = tl.load(Q + offs_k[:, None] * stride_qk, mask=mask_d[:, None], other=0.0)
            elif BLOCK_M > 1:
                q = tl.load(Q + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk,
                            mask=mask_m[:, None] & mask_d[None, :], other=0.0)
            log_lambda_out = tl.load(LOG_LAMBDA + (P_SEQ + offs_m) * stride_ln,
                                     mask=mask_m, other=0.0)

            m_i = tl.full([BLOCK_M], value=-float("inf"), dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

            group_end = tl.cdiv((start_m + 1) * BLOCK_M, ACP_BLOCK_M) * ACP_BLOCK_M
            hi = tl.minimum(N, P_SEQ + group_end)
            # Skip the causal mask on blocks ending at or before the first query.
            diagonal_start = ((P_SEQ + start_m * BLOCK_M + 1) // BLOCK_N) * BLOCK_N

            if HAS_SEQ_START:
                seq_start = tl.load(SEQ_START + off_z)
                lo = tl.minimum(tl.maximum(seq_start, 0), hi)
            else:
                lo = 0
                seq_start = 0

            if IS_ADAPTIVE:
                start_index = tl.load(
                    START_INDEX + off_z * stride_sz + off_h * stride_sh
                    + ((start_m * BLOCK_M) // ACP_BLOCK_M) * stride_sm
                )
                lo = tl.maximum(start_index, lo)
            lo = (lo // BLOCK_N) * BLOCK_N

            # A static one-iteration loop avoids a loop-carried accumulator in decode.
            if SINGLE_KEY:
                lo, hi = 0, 1
            for start_n in range(lo, hi, BLOCK_N):
                start_n = tl.multiple_of(start_n, BLOCK_N)
                offs_n = start_n + offs_n_base
                # Addresses are recomputed rather than advanced: Ascend's MLIR
                # bytecode bridge cannot serialise loop-carried pointer tensors.
                k_ptrs = K + (offs_k[:, None] * stride_kk + offs_n[None, :] * stride_kn)
                v_ptrs = V + (offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk)
                log_lambda_in_ptrs = LOG_LAMBDA + (offs_n * stride_ln)

                mask_n = tl.full((BLOCK_N,), True, tl.int1)
                if not DIVISIBLE_N:
                    mask_n = offs_n < N
                if not PRECOMPUTED:
                    k = tl.load(k_ptrs, mask=mask_d[:, None] & mask_n[None, :], other=0.0)
                v = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
                log_lambda_in = tl.load(log_lambda_in_ptrs, mask=mask_n, other=0.0)

                if PRECOMPUTED:
                    s = tl.load(SCORES + (off_z * tl.num_programs(1) + off_h) * N + offs_n,
                                mask=mask_n, other=0.0)[None, :] * qk_scale
                elif BLOCK_M > 1:
                    s = tl.dot(q, k, input_precision="ieee") * qk_scale
                else:
                    s = tl.sum((q * k).to(tl.float32), axis=0, keep_dims=True) * qk_scale
                s += (log_lambda_out[:, None] - log_lambda_in[None, :]) * log2e

                if not DIVISIBLE_N:
                    s = tl.where(mask_n[None, :], s, float("-inf"))
                if start_n >= diagonal_start:
                    s = tl.where((P_SEQ + offs_m[:, None]) >= offs_n[None, :], s, float("-inf"))
                if HAS_SEQ_START:
                    s = tl.where(offs_n[None, :] >= seq_start, s, float("-inf"))

                m_i_new = tl.maximum(m_i, tl.max(s, 1))
                alpha = tl.math.exp2(m_i - m_i_new)
                p = tl.math.exp2(s - m_i_new[:, None])
                p_sum = tl.sum(p, 1)

                acc *= alpha[:, None]
                if BLOCK_M > 1:
                    acc += tl.dot(p.to(input_dtype), v, input_precision="ieee")
                else:
                    acc += tl.sum(p.T * v, axis=0, keep_dims=True)

                l_i = l_i * alpha + p_sum
                m_i = m_i_new

            if HAS_SEQ_START:
                is_empty_line = (offs_m + P_SEQ) < seq_start
                acc = tl.where(is_empty_line[:, None], 0.0, acc * (1.0 / l_i[:, None]))
            else:
                acc = acc * (1.0 / l_i[:, None])

            o_ptrs = O + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok
            tl.store(o_ptrs, acc.to(input_dtype), mask=mask_m[:, None] & mask_d[None, :])


@triton.jit
def _start_index_kernel(
    LOG_LAMBDA, THRESHOLD, START_INDEX, thr_scalar,
    stride_lz, stride_lh, stride_ln,
    stride_sz, stride_sh, stride_sm,
    stride_tz, stride_th,
    M, N, P_SEQ,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SCALAR_THRESHOLD: tl.constexpr,
):
    """Scan consecutive eligible blocks in key order, carrying the start per head."""
    off_h = tl.program_id(0)
    off_z = tl.program_id(1)

    LOG_LAMBDA += off_z * stride_lz + off_h * stride_lh
    START_INDEX += off_z * stride_sz + off_h * stride_sh

    if SCALAR_THRESHOLD:
        threshold = thr_scalar
    else:
        THRESHOLD += off_z * stride_tz + off_h * stride_th
        threshold = tl.load(THRESHOLD)

    carry = 0
    for start_m in range(0, M, BLOCK_M):
        start_m = tl.multiple_of(start_m, BLOCK_M)
        log_lambda_out = tl.load(LOG_LAMBDA + (P_SEQ + start_m) * stride_ln)
        start_index = carry
        offset_n = tl.minimum(start_index + BLOCK_N - 1, N - 1)
        decay = log_lambda_out - tl.load(LOG_LAMBDA + offset_n * stride_ln)
        # The block containing the anchor includes its self key. An FP32
        # prefix-sum rounding reversal must never prune that block.
        while (decay < threshold) and (offset_n < P_SEQ + start_m):
            start_index += BLOCK_N
            offset_n = tl.minimum(start_index + BLOCK_N - 1, N - 1)
            decay = log_lambda_out - tl.load(LOG_LAMBDA + offset_n * stride_ln)
        carry = start_index

        tl.store(
            START_INDEX + (start_m // BLOCK_M) * stride_sm,
            start_index.to(START_INDEX.dtype.element_ty),
        )


def _head_first_strides(tensor, head_first):
    """The kernel's ``(batch, head, seq, dim)`` strides for a caller tensor.

    ``head_first=True`` already supplies that layout; otherwise the same
    descriptor comes from permuting the caller's strides, so no view is made.
    """
    s = tensor.stride()
    return s if head_first else (s[0], s[2], s[1], s[3])


def _auto_threshold(q, k, sm_scale, N, num_groups, head_first):
    """Evaluate the Generic formula in the input dtype before casting to FP32."""
    width = triton.next_power_of_2(q.shape[-1])
    norm_q, norm_k = q, k
    if width != q.shape[-1]:
        padding = (0, width - q.shape[-1])
        norm_q, norm_k = torch.nn.functional.pad(q, padding), torch.nn.functional.pad(k, padding)
    if not head_first:
        norm_q, norm_k = norm_q.transpose(1, 2), norm_k.transpose(1, 2)
    max_q_norm = torch.linalg.vector_norm(norm_q, dim=-1).max(dim=-1).values
    max_k_norm = torch.linalg.vector_norm(norm_k, dim=-1).max(dim=-1).values
    if num_groups != 1:
        max_k_norm = max_k_norm.repeat_interleave(num_groups, dim=1)
    upper = max_q_norm * max_k_norm * sm_scale
    return _validate_auto_threshold((-(2 * upper + math.log(N)) - 10).float())


def _validate_auto_threshold(threshold):
    # Generic's strict decay comparison keeps all blocks when Auto yields -inf.
    lowest, highest = map(torch.Tensor.item, torch.aminmax(threshold.cpu()))
    if not lowest <= highest <= 0:
        raise ValueError("automatic adaptive_threshold must be nonpositive and not NaN for the ACP path")
    return threshold


def _reject_captured_threshold(threshold):
    checks_on_host = torch.is_tensor(threshold) or (isinstance(threshold, str) and threshold == "auto")
    if checks_on_host and torch.npu.is_current_stream_capturing():
        raise RuntimeError("Ascend graph capture does not support Auto or tensor ACP thresholds")


def _validate_scalar_threshold(value):
    if not -_FP32_OVERFLOW < value <= 0:
        raise ValueError(
            "adaptive_threshold must be finite and nonpositive in FP32 for the ACP path, "
            f"but got {value!r}"
        )
    # A Python int can sit exactly below the double-precision boundary yet still
    # round to -inf when the kernel receives its FP32 argument. Validate the
    # value that will actually be launched, not only the source literal.
    threshold = float(torch.tensor(float(value), dtype=torch.float32, device="cpu").item())
    if not -math.inf < threshold <= 0:
        raise ValueError(
            "adaptive_threshold must be finite and nonpositive in FP32 for the ACP path, "
            f"but got {value!r}"
        )
    return threshold


def _validate_threshold_range(lowest, highest):
    if not -math.inf < lowest <= highest <= 0:
        raise ValueError(
            "adaptive_threshold must contain only finite nonpositive values "
            "for the ACP path"
        )


def _prepare_seq_start(seq_start, device, batch):
    if not torch.is_tensor(seq_start) or seq_start.shape != (batch,):
        raise ValueError(f"seq_start must have shape ({batch},)")
    if seq_start.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("seq_start must contain integer offsets")
    return seq_start.to(device=device, dtype=torch.int64).contiguous()


def _validate_scale(scale):
    if not isinstance(scale, (int, float)) or not -_FP32_OVERFLOW < scale < _FP32_OVERFLOW:
        raise ValueError(f"sm_scale must be a finite FP32 scalar, got {scale!r}")
    # Triton passes the scalar as FP32. The bound above is the exact rounding
    # midpoint, but check the value the kernel receives as well so a changed
    # bound or platform conversion cannot smuggle in an infinity.
    fp32_scale = struct.unpack("f", struct.pack("f", float(scale)))[0]
    if not math.isfinite(fp32_scale):
        raise ValueError(f"sm_scale must be finite after FP32 conversion, got {scale!r}")
    return float(scale)


def _threshold_on_host(value):
    if value.device.type == "cpu" or value.is_contiguous():
        return value.cpu()
    for dim, stride in enumerate(value.stride()):
        if stride == 0:
            value = value.narrow(dim, 0, 1)
    if value.ndim == 2 and value.stride(0) == 1:
        value = value.T
    if value.is_contiguous():
        return value.cpu()

    # Gather only the view's logical elements before a single D2H transfer.
    # On Ascend, contiguous() can lower this layout to CANN StridedSlice.
    storage_size = value.untyped_storage().nbytes() // value.element_size()
    storage = value.as_strided((storage_size,), (1,), storage_offset=0)
    start = value.storage_offset()
    width = value.size(-1)
    column_stride = value.stride(-1)
    if value.numel() <= 128:
        # Build small index tensors directly to avoid several CPU tensor operations.
        rows = value.size(0) if value.ndim == 2 else 1
        row_stride = value.stride(0) if value.ndim == 2 else 0
        offsets = torch.tensor(
            [
                start + row * row_stride + col * column_stride
                for row in range(rows)
                for col in range(width)
            ],
            dtype=torch.int64,
            device="cpu",
        )
    else:
        offsets = torch.arange(width, device="cpu") * column_stride
        if value.ndim == 2:
            rows = torch.arange(value.size(0), device="cpu") * value.stride(0)
            offsets = rows[:, None] + offsets[None, :]
        offsets = offsets.reshape(-1) + start
    return storage.index_select(0, offsets.to(value.device)).cpu()


def _prepare_threshold_tensor(value, device, B, H):
    on_host = not torch.is_tensor(value) or value.device.type == "cpu"
    value = torch.as_tensor(value, dtype=torch.float32, device="cpu" if on_host else device)
    try:
        broadcast = value.broadcast_to((B, H))
    except RuntimeError:
        raise RuntimeError(
            "adaptive_threshold must be broadcastable to (batch, heads)="
            f"({B}, {H}), but got {tuple(value.shape)}"
        ) from None

    # Broadcasting only repeats entries, so check the source values.
    host_value = _threshold_on_host(value)
    if host_value.numel():
        # aminmax propagates NaNs. A finite lower bound and a nonpositive
        # upper bound enforce the FP32 contract in one reduction.
        _validate_threshold_range(*map(torch.Tensor.item, torch.aminmax(host_value)))
    return value.to(device).broadcast_to((B, H)) if on_host else broadcast


def _resolve_threshold(adaptive_threshold, q, k, sm_scale, B, H, N, num_groups,
                       head_first):
    """Resolve a scalar launch argument or a per-head threshold tensor."""
    if adaptive_threshold is None:
        return None, False
    if isinstance(adaptive_threshold, str):
        if adaptive_threshold != "auto":
            raise ValueError(
                'adaptive_threshold must be "auto", a float, None or a tensor, '
                f"but got {adaptive_threshold!r}"
            )
        return _auto_threshold(q, k, sm_scale, N, num_groups, head_first), False
    elif isinstance(adaptive_threshold, (int, float)):
        return _validate_scalar_threshold(adaptive_threshold), True
    elif torch.is_tensor(adaptive_threshold):
        value = adaptive_threshold
    else:
        raise ValueError(
            'adaptive_threshold must be "auto", a number, None or a tensor, '
            f"but got {type(adaptive_threshold).__name__}"
        )
    return _prepare_threshold_tensor(value, q.device, B, H), False


def get_fwd_config(B, H, M, N, D, causal):
    """Use a UB-safe reference compute tile; ACP keeps 128-query groups."""
    assert causal, "Only causal attention is supported"
    return 32, 64, 1, 4


def parallel_forgetting_attn(
    q, k, v, log_fgate, *, head_first=False, seq_start=None,
    sm_scale=None, adaptive_threshold=None,
):
    """ACP-enabled Forgetting Attention forward pass on Ascend.

    Pass q/k/v in the same fp16 or bf16 dtype and ``log_fgate`` in fp32. The
    operator is causal and forward only, with ``0 < M <= N`` and
    ``16 <= D <= 128``. Query heads may be grouped over key/value heads.

    Explicit ACP thresholds must be finite and nonpositive in FP32. An Auto
    threshold of ``-inf`` keeps all blocks for that head, as in Generic.
    Callers must supply nonpositive ``log_fgate`` values. The scan drops
    consecutive stale blocks before the first query in the tile. Graph capture
    does not support Auto or tensor thresholds, which require host validation.
    """
    if q.device.type != "npu":
        raise NotImplementedError(
            f"the Ascend implementation requires NPU tensors, got {q.device}"
        )
    if k.device != q.device or v.device != q.device or log_fgate.device != q.device:
        raise ValueError("q, k, v and log_fgate must be on the same NPU device")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q, k and v must have the same fp16 or bf16 dtype")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.dim() != 4:
            raise ValueError(f"{name} must be 4-D, got {tuple(tensor.shape)}")
    if log_fgate.dtype != torch.float32:
        raise ValueError(f"log_fgate must be float32, got {log_fgate.dtype}")

    # Triton launches on the current device's stream.
    with torch.npu.device(q.device.index):
        _reject_captured_threshold(adaptive_threshold)
        forward = _ForwardOnly.apply if torch.is_grad_enabled() else _forward
        return forward(q, k, v, log_fgate, head_first, seq_start, sm_scale, adaptive_threshold)


class _ForwardOnly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, log_fgate, head_first, seq_start, sm_scale, adaptive_threshold):
        return _forward(q, k, v, log_fgate, head_first, seq_start, sm_scale, adaptive_threshold)

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise NotImplementedError("Ascend forgetting attention is forward-only")


def _forward(q, k, v, log_fgate, head_first, seq_start, sm_scale, adaptive_threshold):
    if head_first:
        B, H, M, D = q.shape
        Hkv, N = k.shape[1:3]
    else:
        B, M, H, D = q.shape
        N, Hkv = k.shape[1:3]
    if B <= 0:
        raise ValueError(f"batch size must be positive, got B={B}")
    if k.shape[0] != B or v.shape != k.shape:
        raise ValueError(
            "q/k/v disagree on the batch size or the key/value shape: "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if k.shape[-1] != D:
        raise ValueError(
            f"q/k/v must share the head dimension, got q={D}, k={k.shape[-1]}"
        )
    if not (0 < M <= N):
        raise ValueError(f"require 0 < M <= N, got M={M}, N={N}")
    if H <= 0 or Hkv <= 0 or H % Hkv:
        raise ValueError(
            "query heads must be a positive multiple of key/value heads, got "
            f"q heads={H}, k/v heads={Hkv}"
        )
    expected_gate = (B, H, N) if head_first else (B, N, H)
    if tuple(log_fgate.shape) != expected_gate:
        raise ValueError(f"log_fgate must be {expected_gate}, got {tuple(log_fgate.shape)}")
    if not (16 <= D <= 128):
        raise ValueError(
            f"head dimension must be in [16, 128]: the dot needs at least 16 "
            f"lanes and BLOCK_DMODEL is capped at 128, got {D}"
        )
    _check_index_range((q, k, v, log_fgate), B, H, N)

    block_d = 1 << (D - 1).bit_length()

    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    # The launched descriptors are the post-copy tensors; the pre-copy guard
    # above only bounded their realised size.
    _check_relative_offsets((q, k, v))
    sq, sk, sv = (_head_first_strides(t, head_first) for t in (q, k, v))
    gh = log_fgate if head_first else log_fgate.transpose(1, 2)

    scale = 1.0 / math.sqrt(D) if sm_scale is None else _validate_scale(sm_scale)

    num_groups = H // Hkv
    threshold, scalar_threshold = _resolve_threshold(
        adaptive_threshold, q, k, scale, B, H, N, num_groups, head_first
    )

    has_seq_start = seq_start is not None
    if has_seq_start:
        seq_start = _prepare_seq_start(seq_start, q.device, B)
        gate_mask = torch.arange(N, device=q.device)[None, None, :] < seq_start[:, None, None]
        gh = gh.masked_fill(gate_mask, 0.0)
    # For one key the prefix is the gate itself. Keep the ordinary attention
    # arithmetic so that signed zeros, non-finites and score overflow propagate.
    log_lambda = gh if N == 1 else torch.cumsum(gh, dim=-1, dtype=torch.float32)
    # For N == 1 this is the caller's (possibly strided) gate view, so bound its
    # relative offsets like every other launched tensor.
    _check_relative_offsets((log_lambda,))

    block_n = 64 if M > 1 else 16
    acp_block_m = _ACP_BLOCK_M if M > 1 else 1
    block_m = 128
    if M == 1:
        block_m = 1

    # A lone query group's ACP start is zero if its anchor is in the first
    # key block, even when attention iterates over later key blocks.
    anchor_in_first_block = M <= acp_block_m and N - M < block_n
    use_adaptive = threshold is not None and not anchor_in_first_block
    num_tiles = triton.cdiv(M, block_m)
    start_index = None
    start_index_strides = (1, 1, 1)
    if use_adaptive:
        start_index = torch.empty((B, H, triton.cdiv(M, acp_block_m)), device=q.device, dtype=torch.int32)
        start_index_strides = start_index.stride()
        thr_tensor = None if scalar_threshold else threshold
        if thr_tensor is not None:
            _check_relative_offsets((thr_tensor,))
        thr_strides = (1, 1) if scalar_threshold else threshold.stride()
        start_args = (
            log_lambda, thr_tensor, start_index, threshold if scalar_threshold else 0.0,
            *log_lambda.stride(), *start_index_strides, *thr_strides,
            M, N, N - M,
        )
        _launch_kernel(_start_index_kernel, (H, B), start_args, {
            "BLOCK_M": acp_block_m, "BLOCK_N": block_n,
            "SCALAR_THRESHOLD": scalar_threshold, "num_warps": 1,
        })

    out = torch.empty_like(q)
    _check_relative_offsets((out,))
    so = _head_first_strides(out, head_first)

    # A full 128-by-128 decode product exceeds the 192 KiB vector buffer.
    # Compute independent QK scores in smaller key tiles. Softmax still uses
    # the same 128 keys per block and its original accumulation order.
    precompute = M == 1 and N > 1 and block_d == 128 and block_n == 128
    scores = None
    if precompute:
        scores = torch.empty((B, H, N), device=q.device, dtype=torch.float32)
        decode_args = (
            q, k, scores, N, num_groups, sq[0], sq[1], sq[3], *sk,
            H, D, block_d, 16,
        )
        _launch_kernel(_decode_qk_kernel, (triton.cdiv(N, 16), H, B), decode_args,
                       {"num_warps": _NUM_WARPS, "num_stages": _NUM_STAGES})
    groups_per_program = 16 if M >= 2048 else 1
    grid = (triton.cdiv(num_tiles, groups_per_program), H, B)
    launch = {
        "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_DMODEL": block_d, "HEAD_DIM": D,
        "GROUPS_PER_PROGRAM": groups_per_program,
        "ACP_BLOCK_M": acp_block_m,
        "HAS_SEQ_START": has_seq_start, "IS_ADAPTIVE": use_adaptive,
        "DIVISIBLE_M": M % block_m == 0, "DIVISIBLE_N": N % block_n == 0,
        "SINGLE_KEY": N == 1, "PRECOMPUTED": precompute,
        "num_warps": _NUM_WARPS, "num_stages": _NUM_STAGES,
    }
    call_args = (
        q, k, v, log_lambda, seq_start, start_index, scores, scale, out,
        *sq, *sk, *sv, *log_lambda.stride(),
        *start_index_strides, *so,
        M, N, N - M, num_groups,
    )
    compiled = _launch_kernel(_fwd_kernel, grid, call_args, launch)
    record_launch(_fwd_kernel, compiled, grid, launch)

    return out
