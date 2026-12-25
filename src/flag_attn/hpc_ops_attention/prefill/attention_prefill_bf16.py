# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HY3 BF16 prefill entry points and portable Triton fallback."""

from operator import index

import torch
import triton
import triton.language as tl

from flag_attn.runtime import torch_device_fn
from flag_attn.runtime.backend import resolve_operator


def attention_with_kvcache_prefill_bf16(
    q: torch.Tensor,
    kcache: torch.Tensor,
    vcache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block_ids: torch.Tensor,
    seqlens_kvcache: torch.Tensor,
    max_seqlens_q: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Right-aligned causal prefill over a paged KV cache.

    q is packed [tokens, q_heads, 128]. Both caches have logical shape
    [pages, page_size, kv_heads, 128], with page_size 32 or 64. Pass HND
    storage as a transposed view. Each KV length includes the current query.
    The int32 page table maps logical to physical pages for each request.
    Supply a contiguous BF16 output matching q, or omit it to allocate one.
    Pass max_seqlens_q as a Python int during CUDA graph capture.
    """
    return _run(q, kcache, vcache, cu_seqlens_q, seqlens_kvcache, max_seqlens_q, block_ids, output)


def attention_prefill_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seqlens_q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlens_q: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal prefill over packed BF16 Q/K/V, with no page table.

    All three tensors share the same int32 cumulative token offsets. K and V
    have shape [tokens, kv_heads, 128]. Q and the optional contiguous output
    have shape [tokens, q_heads, 128]. Pass max_seqlens_q as an int for graph capture.
    """
    return _run(q, k, v, cu_seqlens_q, seqlens_q, max_seqlens_q, None, output)


def _run(q, k, v, cu, lengths, max_q, pages, output):
    if q.device.type == "cpu":
        raise ValueError("q must be an accelerator tensor")
    paged = pages is not None
    metadata = (cu, lengths, pages) if paged else (cu, lengths)
    if any(t.device != q.device for t in (k, v, *metadata)):
        raise ValueError("all inputs must be on the same device")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise TypeError("q, k and v must be bfloat16")
    if any(t.dtype != torch.int32 for t in metadata):
        raise TypeError("sequence metadata and page indices must be int32")
    if q.ndim != 3 or k.ndim != (4 if paged else 3) or k.shape != v.shape:
        raise ValueError("expected packed q and matching k/v shapes")
    tokens, heads, dim = q.shape
    if dim != 128 or k.shape[-1] != 128:
        raise ValueError("HY3 BF16 prefill requires head_dim=128")
    if heads == 0 or k.shape[-2] == 0 or heads % k.shape[-2]:
        raise ValueError("q heads must be a positive multiple of kv heads")
    batch = lengths.numel()
    if lengths.ndim != 1 or cu.shape != (batch + 1,):
        raise ValueError("expected lengths [batch] and cumulative offsets [batch + 1]")
    if paged:
        if k.shape[1] not in (32, 64) or pages.ndim != 2 or pages.shape[0] != batch:
            raise ValueError("expected a 32/64-token cache and page table [batch, max_pages]")
        if tokens and (not k.shape[0] or not pages.shape[1]):
            raise ValueError("nonempty queries require cache pages")
    elif k.shape[0] != tokens:
        raise ValueError("packed q, k and v must have the same token count")
    max_q = index(max_q)
    if max_q < 0 or max_q * batch < tokens:
        raise ValueError("max_seqlens_q is too small for this batch")
    if output is None:
        output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    elif output.shape != q.shape or output.device != q.device or output.dtype != q.dtype or not output.is_contiguous():
        raise ValueError("output must be contiguous and match q in shape, device and dtype")
    if not tokens:
        return output
    launch = resolve_operator("hy3_attention_prefill_bf16", __name__, "_triton_prefill")
    with torch_device_fn.device(q.device):
        launch(q, k, v, cu.contiguous(), lengths.contiguous(), min(max_q, tokens), pages, output)
    return output


@triton.jit
def _causal_prefill(
    Q,
    K,
    V,
    Cu,
    Lengths,
    Pages,
    Out,
    sq,
    sk,
    sv,
    sp,
    heads,
    group,
    tokens,
    num_pages,
    width,
    PAGED: tl.constexpr,
    BN: tl.constexpr,
):
    b, h = tl.program_id(1), tl.program_id(2)
    start = tl.load(Cu + b)
    end = tl.load(Cu + b + 1)
    nq = end - start
    nk = tl.load(Lengths + b)
    row = tl.program_id(0) * 64
    if (row >= nq) | (start < 0) | (end > tokens):
        return
    r = row + tl.arange(0, 64)
    d = tl.arange(0, 128)
    c = tl.arange(0, BN)
    token = (start + r).to(tl.int64)
    q = tl.load(Q + token[:, None] * sq[0] + h * sq[1] + d[None, :] * sq[2], r[:, None] < nq, 0.0)
    kh = h // group
    maximum = tl.full((64,), -float("inf"), tl.float32)
    denom = tl.zeros((64,), tl.float32)
    acc = tl.zeros((64, 128), tl.float32)
    stop = nk - nq + tl.minimum(nq, row + 64)
    blocks = tl.cdiv(tl.maximum(stop, 0), BN)
    if PAGED:
        blocks = tl.minimum(blocks, width)
    for block in range(blocks):
        if PAGED:
            page = tl.load(Pages + b * sp[0] + block * sp[1]).to(tl.int64)
            pos = c
        else:
            page = 0
            pos = start + block * BN + c
        valid = block * BN + c < nk
        if PAGED:
            valid = valid & (page >= 0) & (page < num_pages)
        k_ptr = K + page * sk[0] + pos[:, None].to(tl.int64) * sk[1] + kh * sk[2] + d[None, :] * sk[3]
        v_ptr = V + page * sv[0] + pos[:, None].to(tl.int64) * sv[1] + kh * sv[2] + d[None, :] * sv[3]
        k = tl.load(k_ptr, valid[:, None], 0.0)
        v = tl.load(v_ptr, valid[:, None], 0.0)
        scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 11.313708498984761)
        scores = tl.where(block * BN + c[None, :] <= nk - nq + r[:, None], scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        safe = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2(maximum - safe)
        p = tl.exp2(scores - safe[:, None])
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        maximum = new_max
    ptr = Out + (token[:, None] * heads + h) * 128 + d[None, :]
    tl.store(ptr, acc / tl.where(denom > 0, denom, 1.0)[:, None], r[:, None] < nq)


def _triton_prefill(q, k, v, cu, lengths, max_q, pages, output):
    paged = pages is not None
    heads = q.size(1)
    grid = (triton.cdiv(max_q, 64), lengths.numel(), heads)
    _causal_prefill[grid](
        q,
        k,
        v,
        cu,
        lengths,
        pages,
        output,
        q.stride(),
        k.stride() if paged else (0, *k.stride()),
        v.stride() if paged else (0, *v.stride()),
        pages.stride() if paged else (0, 0),
        heads,
        heads // k.size(-2),
        q.size(0),
        k.size(0) if paged else 0,
        pages.size(1) if paged else 0,
        PAGED=paged,
        BN=k.size(1) if paged else 64,
        num_warps=4,
        num_stages=2,
    )
