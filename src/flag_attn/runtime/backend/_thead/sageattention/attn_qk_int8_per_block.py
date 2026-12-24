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

# Copyright (c) 2024 by SageAttention team.
# Modified by FlagOS Contributors for the T-Head PPU backend.

import torch
import triton
import triton.language as tl

from .quant_per_block import _to_hnd


@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    QS,
    KS,
    O,
    Mask,
    Lse,
    qb,
    qh,
    qn,
    qd,
    kb,
    kh,
    kn,
    kd,
    vb,
    vh,
    vn,
    vd,
    ob,
    oh,
    on,
    mb,
    mh,
    mm,
    mn,
    nq,
    nk,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    FULL: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    kvh = h // G
    rows = tile * M + tl.arange(0, M)
    cols = tl.arange(0, N)
    d = tl.arange(0, D)
    q = tl.load(Q + b * qb + h * qh + rows[:, None] * qn + d[None, :] * qd, rows[:, None] < nq, 0)
    qs = tl.load(QS + (b * H + h) * tl.cdiv(nq, 128) + tile * M // 128)
    if FULL:
        kn = D
        vn = D
    kptr = K + b * kb + kvh * kh + d[:, None] * kd + cols[None, :] * kn
    vptr = V + b * vb + kvh * vh + cols[:, None] * vn + d[None, :] * vd
    ksptr = KS + (b * (H // G) + kvh) * tl.cdiv(nk, 64)
    m = tl.full((M,), -float("inf"), tl.float32)
    CENTER: tl.constexpr = FULL and not CAUSAL and Mask is None and N == 64
    # The trailing unit axis keeps the four FP32 partials in a blocked layout.
    # A rank-2 accumulator inherits the MMA layout and spills on ZW810E.
    COMPACT: tl.constexpr = CENTER and D == 128
    if COMPACT:
        sums = tl.zeros((M, 4, 1), tl.float32)
    else:
        sums = tl.zeros((M, 8), tl.float32)
    acc = tl.zeros((M, D), tl.float32)
    end = nk
    if CAUSAL:
        end = tl.minimum((tile + 1) * M, nk)
    for j in range(0, end, N):
        valid = j + cols < nk
        k = tl.load(kptr + j * kn) if FULL else tl.load(kptr + j * kn, valid[None, :], 0)
        ks = tl.load(ksptr + j // 64)
        raw = tl.dot(q, k)
        scale = qs * ks
        if CENTER:
            # QK MMA returns INT32. Center each fragment before FP32 conversion
            # so large, nearly equal logits do not cancel in the fused operation.
            # Per-block quantization uses a positive absolute-max scale.
            peak = tl.max(raw, 1)
            top = peak.to(tl.float32) * scale
            new_m = tl.maximum(m, top)
            alpha = tl.exp2(m - new_m)
            # Fold 1/64 into the row offset to bound the FP16 PV dot.
            delta = (raw - peak[:, None]).to(tl.float32)
            p = tl.exp2(delta * scale + ((top - new_m) - 6.0)[:, None])
        else:
            score = raw.to(tl.float32) * scale
            if Mask is not None:
                mask = tl.load(
                    Mask + b * mb + h * mh + rows[:, None] * mm + (j.to(tl.int64) + cols[None, :]) * mn,
                    (rows[:, None] < nq) & valid[None, :],
                    0,
                )
                if mask.dtype == tl.int1:
                    score = tl.where(mask, score, -float("inf"))
                else:
                    score += mask.to(tl.float32)
            if CAUSAL:
                score = tl.where(rows[:, None] >= j + cols[None, :], score, -float("inf"))
            if not FULL:
                score = tl.where(valid[None, :], score, -float("inf"))
            new_m = tl.maximum(m, tl.max(score, 1))
            # Avoid -inf minus -inf until this row has a visible key.
            ref = new_m if Mask is None else tl.where(new_m == -float("inf"), 0.0, new_m)
            alpha = tl.exp2(m - ref)
            p = tl.exp2(score - ref[:, None])
        if COMPACT:
            partial = tl.sum(tl.reshape(p, (M, N // 4, 4)), 1)
            sums = sums * alpha[:, None, None] + partial[:, :, None]
        else:
            sums = sums * alpha[:, None] + tl.sum(tl.reshape(p, (M, N // 8, 8)), 1)
        v = tl.load(vptr + j * vn) if FULL else tl.load(vptr + j * vn, valid[:, None], 0.0)
        v = v.to(tl.float16)
        weights = p if CENTER else p * (1.0 / N)
        pv = tl.dot(weights.to(tl.float16), v, out_dtype=tl.float16)
        acc = acc * alpha[:, None] + pv.to(tl.float32)
        m = new_m
    if COMPACT:
        denom = tl.sum(tl.reshape(sums, (M, 4)), 1)
    else:
        denom = tl.sum(sums, 1)
    factor: tl.constexpr = 1.0 if CENTER else N
    out = acc * (factor / tl.where(denom > 0.0, denom, 1.0))[:, None]
    tl.store(O + b * ob + h * oh + rows[:, None] * on + d[None, :], out, rows[:, None] < nq)
    if RETURN_LSE:
        tl.store(Lse + (b * H + h) * nq + rows, m + tl.log2(denom * N if CENTER else denom), rows < nq)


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
    is_causal=True,
):
    """Block attention using nonnegative scales from per_block_int8.

    Additive masks and LSE use base 2. Empty rows return zero and -inf.
    """
    if maxnreg is not None and maxnreg <= 0:
        raise ValueError("maxnreg must be positive")
    if is_causal and attn_mask is not None:
        raise ValueError("is_causal cannot be combined with attn_mask")
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or min(*q.shape, *k.shape) < 1:
        raise ValueError("Expected nonempty 4D inputs with matching K/V shapes")
    if q.device.type != "cuda" or any(
        x.device != q.device for x in (k, v, q_scale, k_scale, attn_mask) if x is not None
    ):
        raise ValueError("Attention inputs must share a device")
    if q.dtype != torch.int8 or k.dtype != torch.int8 or v.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Expected INT8 Q/K and FP16 or BF16 V")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Unsupported output dtype")
    Q, K, V = (_to_hnd(x, tensor_layout) for x in (q, k, v))
    b, h, nq, d = Q.shape
    bk, hk, nk, dk = K.shape
    if is_causal and nq != nk:
        raise ValueError("Q and K lengths must be equal for causal attention")
    if b != bk or h % hk or d != dk or d not in (64, 128):
        raise ValueError("Invalid batch, head grouping or head dimension")
    for s, heads, n, block in ((q_scale, h, nq, 128), (k_scale, hk, nk, 64)):
        if s.shape != (b, heads, triton.cdiv(n, block)) or not s.is_contiguous() or s.dtype != torch.float32:
            raise ValueError("Invalid FP32 block scale layout")
    mask_strides = (0, 0, 0, 0)
    if attn_mask is not None:
        if attn_mask.dtype != torch.bool and not attn_mask.is_floating_point():
            raise ValueError("Expected boolean or floating attention mask")
        attn_mask = attn_mask.expand(b, h, nq, nk)
        mask_strides = attn_mask.stride()
    o = torch.empty(q.shape, device=q.device, dtype=output_dtype)
    lse = (
        torch.empty((b, h, nq), device=q.device, dtype=torch.float32)
        if return_lse
        else torch.empty(0, device="cpu", dtype=torch.float32)
    )
    opts = {} if maxnreg is None else {"maxnreg": maxnreg}
    full = nk * d < 2**31 and nk % 64 == 0 and K.stride(2) == V.stride(2) == d and K.stride(3) == V.stride(3) == 1
    # Each program consumes half a Q scale block and whole K scale blocks.
    M = 64
    with torch.cuda.device(q.device):
        _attn_fwd[(triton.cdiv(nq, M), h, b)](
            Q,
            K,
            V,
            q_scale,
            k_scale,
            o,
            attn_mask,
            lse,
            *Q.stride(),
            *K.stride(),
            *V.stride(),
            *_to_hnd(o, tensor_layout).stride()[:3],
            *mask_strides,
            nq,
            nk,
            h,
            h // hk,
            d,
            is_causal,
            return_lse,
            full,
            M,
            64,
            num_warps=4,
            num_stages=3,
            **opts,
        )
    return o, lse
