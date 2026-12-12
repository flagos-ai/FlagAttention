# Copyright 2026 FlagOS Contributors
# Copyright 2023 BAAI
# SPDX-License-Identifier: Apache-2.0

"""Ascend reference for measuring and checking Forgetting Attention.

The forward arithmetic follows the bundled forgetting-transformer reference
in flag_attn.forgetting.naive. Callers apply feature padding and GQA expansion
as needed.
"""

import math
import struct

import torch
import triton
import triton.language as tl

from flag_attn.forgetting.naive import maybe_contiguous

# The reference keeps its own copies of the argument-validation helpers instead
# of importing them from the optimized module. Importing them made the expected
# output follow changes in the implementation under test, which defeats the
# purpose of a reference. The bodies intentionally mirror the optimized
# contract (including the FP32 threshold round-trip) without importing it.
_FP32_OVERFLOW = float.fromhex("0x1.ffffffp+127")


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
    # Keep the reference contract FP32-exact: the bounds check uses the
    # rounding midpoint, and this check rejects any value that still converts
    # to an infinity. It is intentionally mirrored, not imported.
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


@triton.jit
def _find_start_indices(
    PREFIX, THRESHOLD, STARTS, stride_b, stride_h, stride_n,
    stride_tb, stride_th, M, N, NUM_TILES,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    h, b = tl.program_id(0), tl.program_id(1)
    PREFIX += b * stride_b + h * stride_h
    STARTS += (b * tl.num_programs(0) + h) * NUM_TILES
    threshold = tl.load(THRESHOLD + b * stride_tb + h * stride_th)
    start = 0
    for tile in range(NUM_TILES):
        anchor = N - M + tile * BLOCK_M
        anchor_prefix = tl.load(PREFIX + anchor * stride_n)
        end = tl.minimum(start + BLOCK_N, N) - 1
        decay = anchor_prefix - tl.load(PREFIX + end * stride_n)
        # FP32 rounding can reverse adjacent prefixes. Keep both the inherited
        # start and the block containing the anchor's own key.
        while (end < anchor) and (decay < threshold):
            start += BLOCK_N
            end = tl.minimum(start + BLOCK_N, N) - 1
            decay = anchor_prefix - tl.load(PREFIX + end * stride_n)
        tl.store(STARTS + tile, start)


@triton.jit
def _wide_decode_scores(
    Q, K, SCORES, N, stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    D: tl.constexpr, KEYS_PER_TILE: tl.constexpr,
):
    tile, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    dims = tl.arange(0, D)
    keys = tile * KEYS_PER_TILE + tl.arange(0, KEYS_PER_TILE)
    q = tl.load(Q + b * stride_qb + h * stride_qh + dims * stride_qd)
    k_ptr = K + b * stride_kb + h * stride_kh + dims[:, None] * stride_kd + keys[None, :] * stride_kn
    k = tl.load(k_ptr, mask=(keys < N)[None, :], other=0.0)
    scores = tl.sum((q[:, None] * k).to(tl.float32), axis=0)
    tl.store(SCORES + (b * tl.num_programs(1) + h) * N + keys, scores, mask=keys < N)


@triton.jit
def _attention(
    Q, K, V, PREFIX, SEQ_START, STARTS, SCORES, O, scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_pb, stride_ph, stride_pn,
    stride_ob, stride_oh, stride_om, stride_od,
    M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    HAS_PADDING: tl.constexpr, ACP: tl.constexpr, PRECOMPUTED: tl.constexpr,
    DIVISIBLE_M: tl.constexpr, DIVISIBLE_N: tl.constexpr,
):
    tile, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    Q += b * stride_qb + h * stride_qh
    K += b * stride_kb + h * stride_kh
    V += b * stride_vb + h * stride_vh
    PREFIX += b * stride_pb + h * stride_ph
    O += b * stride_ob + h * stride_oh
    rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    query_keys = N - M + rows
    dims = tl.arange(0, D)
    q_ptr = Q + rows[:, None] * stride_qm + dims[None, :] * stride_qd
    if DIVISIBLE_M:
        if not PRECOMPUTED:
            q = tl.load(q_ptr)
        query_prefix = tl.load(PREFIX + query_keys * stride_pn)
    else:
        if not PRECOMPUTED:
            q = tl.load(q_ptr, mask=(rows < M)[:, None], other=0.0)
        query_prefix = tl.load(PREFIX + query_keys * stride_pn, mask=rows < M, other=0.0)

    stop = tl.minimum(N, N - M + (tile + 1) * BLOCK_M)
    padding = 0
    start = 0
    if HAS_PADDING:
        padding = tl.load(SEQ_START + b)
        start = tl.minimum(tl.maximum(padding, 0), stop)
    if ACP:
        start_ptr = STARTS + (b * tl.num_programs(1) + h) * tl.num_programs(0) + tile
        start = tl.maximum(start, tl.load(start_ptr))
    start = (start // BLOCK_N) * BLOCK_N

    log2e: tl.constexpr = 1.4426950408889634
    score_scale = scale * log2e
    maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for first_key in range(start, stop, BLOCK_N):
        keys = tl.multiple_of(first_key, BLOCK_N) + tl.arange(0, BLOCK_N)
        # Recompute addresses because the Ascend compiler cannot carry pointer
        # tensors around this loop.
        k_ptr = K + dims[:, None] * stride_kd + keys[None, :] * stride_kn
        v_ptr = V + keys[:, None] * stride_vn + dims[None, :] * stride_vd
        if DIVISIBLE_N:
            if not PRECOMPUTED:
                k = tl.load(k_ptr)
            v = tl.load(v_ptr)
            key_prefix = tl.load(PREFIX + keys * stride_pn)
        else:
            if not PRECOMPUTED:
                k = tl.load(k_ptr, mask=(keys < N)[None, :], other=0.0)
            v = tl.load(v_ptr, mask=(keys < N)[:, None], other=0.0)
            key_prefix = tl.load(PREFIX + keys * stride_pn, mask=keys < N, other=0.0)

        if PRECOMPUTED:
            score_ptr = SCORES + (b * tl.num_programs(1) + h) * N + keys
            qk = tl.load(score_ptr, mask=keys < N, other=0.0)
            scores = qk[None, :] * score_scale
        elif BLOCK_M > 1:
            scores = tl.dot(q, k, input_precision="ieee") * score_scale
        else:
            scores = tl.sum((q.T * k).to(tl.float32), axis=0, keep_dims=True) * score_scale
        scores += (query_prefix[:, None] - key_prefix[None, :]) * log2e
        if not DIVISIBLE_N:
            scores = tl.where(keys[None, :] < N, scores, -float("inf"))
        scores = tl.where(keys[None, :] <= query_keys[:, None], scores, -float("inf"))
        if HAS_PADDING:
            scores = tl.where(keys[None, :] >= padding, scores, -float("inf"))

        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        alpha = tl.math.exp2(maximum - new_maximum)
        p = tl.math.exp2(scores - new_maximum[:, None])
        p_sum = tl.sum(p, axis=1)
        acc *= alpha[:, None]
        if BLOCK_M > 1:
            acc += tl.dot(p.to(q.dtype), v, input_precision="ieee")
        else:
            acc += tl.sum(p.T * v, axis=0, keep_dims=True)
        normalizer = normalizer * alpha + p_sum
        maximum = new_maximum

    out = acc * (1.0 / normalizer[:, None])
    if HAS_PADDING:
        out = tl.where(query_keys[:, None] < padding, 0.0, out)
    o_ptr = O + rows[:, None] * stride_om + dims[None, :] * stride_od
    if DIVISIBLE_M:
        tl.store(o_ptr, out)
    else:
        tl.store(o_ptr, out, mask=(rows < M)[:, None])


class _NaiveAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, log_fgate, seq_start, scale, threshold):
        b, h, m, d = q.shape
        n = k.shape[2]
        device = q.device
        with torch.npu.device(device.index):
            _reject_captured_threshold(threshold)
            scale = 1.0 / math.sqrt(d) if scale is None else _validate_scale(scale)
            if isinstance(threshold, str):
                if threshold != "auto":
                    raise ValueError("expected adaptive_threshold='auto'")
                q_norm = torch.linalg.vector_norm(q, dim=-1).amax(dim=-1)
                k_norm = torch.linalg.vector_norm(k, dim=-1).amax(dim=-1)
                auto = -(2 * (q_norm * k_norm * scale) + math.log(n)) - 10
                threshold = _validate_auto_threshold(auto.float())
            elif isinstance(threshold, (int, float)):
                threshold = _validate_scalar_threshold(threshold)
                scalar = torch.full((), threshold, device=device, dtype=torch.float32)
                threshold = scalar.broadcast_to((b, h))
            elif threshold is not None:
                threshold = _prepare_threshold_tensor(threshold, device, b, h)
            if seq_start is not None:
                seq_start = _prepare_seq_start(seq_start, device, b)
                mask = torch.arange(n, device=device)[None, None, :] < seq_start[:, None, None]
                log_fgate = log_fgate.masked_fill(mask, 0.0)
            prefix = torch.cumsum(log_fgate, dim=-1, dtype=torch.float32)
            q, k, v = (maybe_contiguous(tensor) for tensor in (q, k, v))

            block_m = 1 if m == 1 else 64
            block_n = min(128, max(16, triton.next_power_of_2(n))) if m == 1 else 128
            tiles = triton.cdiv(m, block_m)
            starts = None
            if threshold is not None:
                starts = torch.empty((b, h, tiles), device=device, dtype=torch.int32)
                _find_start_indices[(h, b)](
                    prefix, threshold, starts, *prefix.stride(), *threshold.stride(), m, n, tiles,
                    BLOCK_M=block_m, BLOCK_N=block_n, num_warps=1,
                )
            # A 128-by-128 decode tile exceeds the 192 KiB vector buffer when
            # both reductions share a kernel. Tile QK separately and keep ACP
            # and online softmax on the original key blocks.
            scores = None
            if m == 1 and d == 128 and block_n == 128:
                keys_per_tile = 16
                scores = torch.empty((b, h, n), device=device, dtype=torch.float32)
                _wide_decode_scores[(triton.cdiv(n, keys_per_tile), h, b)](
                    q, k, scores, n, q.stride(0), q.stride(1), q.stride(3), *k.stride(),
                    D=d, KEYS_PER_TILE=keys_per_tile, num_warps=4, num_stages=1,
                )
            out = torch.empty_like(q)
            _attention[(tiles, h, b)](
                q, k, v, prefix, seq_start, starts, scores, out, scale,
                *q.stride(), *k.stride(), *v.stride(), *prefix.stride(), *out.stride(),
                m, n, BLOCK_M=block_m, BLOCK_N=block_n, D=d,
                HAS_PADDING=seq_start is not None, ACP=starts is not None, PRECOMPUTED=scores is not None,
                DIVISIBLE_M=m % block_m == 0, DIVISIBLE_N=n % block_n == 0,
                num_warps=4, num_stages=1,
            )
            return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise NotImplementedError("Ascend forgetting attention reference is forward-only")


def forgetting_attention(
    q, k, v, log_fgate, *, head_first=False, seq_start=None,
    sm_scale=None, adaptive_threshold=None,
):
    """Run the Ascend baseline with matched Q/K/V heads and a padded head dimension.

    ACP expects nonpositive log gates and finite nonpositive explicit thresholds.
    An Auto threshold of ``-inf`` keeps all blocks for that head. The baseline
    accepts FP16/BF16 Q/K/V and FP32 gates. When the caller pads the head
    dimension, pass ``sm_scale`` explicitly: the default is derived from the
    padded width, not the original head dimension.
    """
    if q.device.type != "npu" or any(t.device != q.device for t in (k, v, log_fgate)):
        raise ValueError("the Ascend reference requires inputs on the same NPU")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q, k and v must have the same fp16 or bf16 dtype")
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("q, k and v must be 4-D with matched key and value shapes")
    if not head_first:
        q, k, v, log_fgate = (t.transpose(1, 2) for t in (q, k, v, log_fgate))
    b, h, m, d = q.shape
    n = k.shape[2]
    if b <= 0:
        raise ValueError(f"batch size must be positive, got B={b}")
    if h <= 0:
        raise ValueError(f"head count must be positive, got H={h}")
    if d not in (16, 32, 64, 128) or not (0 < m <= n) or k.shape != (b, h, n, d):
        raise ValueError("expected matched heads, 0 < M <= N and D in {16, 32, 64, 128}")
    if log_fgate.dtype != torch.float32 or log_fgate.shape != (b, h, n):
        raise ValueError("log_fgate must be FP32 with one value per key and query head")
    out = _NaiveAttention.apply(q, k, v, log_fgate, seq_start, sm_scale, adaptive_threshold)
    return out if head_first else out.transpose(1, 2)
