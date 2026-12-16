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

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_attn.inkling_fa4.inkling_fa4_rel_attention import (
    _combine_split_kv_kernel,
    _fa4_rel_attn_paged_kernel,
    _validate_inputs,
)
from flag_attn.runtime import get_tuned_config
from flag_attn.runtime.backend._hygon.device_info import get_sm_count
from flag_attn.runtime.backend._hygon.heuristics_config_utils import HEURISTICS_CONFIGS
from flag_attn.runtime.backend._hygon.utils import current_platform, round_up


@lru_cache(maxsize=1)
def _get_tuned_kernel_config() -> dict[str, int]:
    try:
        configs = get_tuned_config("_fa4_rel_attn_paged_kernel")
    except (ImportError, OSError, TypeError, ValueError):
        configs = []
    if not configs:
        return {"BLOCK_Q": 32, "BLOCK_K": 32, "num_warps": 4, "num_stages": 2}

    config = configs[0]
    return {
        **config.kwargs,
        "num_warps": config.num_warps or 4,
        "num_stages": config.num_stages or 2,
    }


def get_preset(
    max_seqlen_q: int,
    *,
    head_dim_q: int,
    head_dim_v: int,
    q_heads_per_kv_head: int,
) -> dict[str, int]:
    tuned = _get_tuned_kernel_config()
    scheduler_rows = max_seqlen_q * q_heads_per_kv_head
    wide = max(head_dim_q, head_dim_v) > 128
    block_q = 16 if scheduler_rows <= 16 or wide else tuned["BLOCK_Q"]
    return {
        "BLOCK_Q": block_q,
        "BLOCK_K": tuned["BLOCK_K"],
        "num_warps": tuned["num_warps"],
        "num_stages": tuned["num_stages"],
    }


def _auto_splits(max_seqlen_q, max_seqlen_k, block_k, base_programs, sm_count, policy):
    if max_seqlen_q > policy["auto_split_max_seqlen_q"] or block_k <= 0:
        return 1
    num_k_blocks = round_up(max_seqlen_k, block_k) // block_k
    if num_k_blocks < policy["auto_split_min_k_blocks"]:
        return 1
    split_limit = min(
        policy["auto_split_max_splits"],
        num_k_blocks // policy["auto_split_min_blocks_per_split"],
    )
    if split_limit < 2 or not 0 < base_programs < sm_count:
        return 1
    desired = (sm_count + base_programs - 1) // base_programs
    target = 1 << (desired - 1).bit_length()
    split_limit = 1 << (split_limit.bit_length() - 1)
    return min(target, split_limit)


# This launcher ABI and PyTorch's static TensorGuards are version-specific.
# Keep at most one descriptor per scalar key, with no tensor or workspace reuse.
_knobs = getattr(triton, "knobs", None)
_flagtree_hcu = triton.__version__ == "3.6.0" and hasattr(_knobs, "hcu")
_runtime = getattr(_knobs, "runtime", None)
_tensor_guards = None
if (
    _runtime is not None
    and (_flagtree_hcu or triton.__version__ == "3.7.0")
    and torch.__version__.startswith("2.13.")
):
    _guards = getattr(getattr(torch._C, "_dynamo", None), "guards", None)
    _tensor_guards = getattr(_guards, "TensorGuards", None)
_plans = {}


def _can_reuse_launcher():
    try:
        return (
            not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and not _runtime.interpret
            and not _runtime.debug
            and not _runtime.override_arch
            and not _runtime.jit_cache_hook
            and not _runtime.jit_post_compile_hook
            and not _knobs.compilation.instrumentation_mode
            and not _fa4_rel_attn_paged_kernel.pre_run_hooks
            and not _dense_paged_kernel.pre_run_hooks
            and not _reduce_paged.pre_run_hooks
            and not getattr(_runtime.launch_enter_hook, "calls", True)
            and not getattr(_runtime.launch_exit_hook, "calls", True)
        )
    except AttributeError:
        return False


def _launcher(compiled, grid):
    """Bind HCU's no-scratch launcher, keeping the compiled module live."""
    runner = compiled.run
    if _flagtree_hcu:
        # FlagTree's HIPLauncher supplies its own scratch pointer.
        if (
            type(runner).__name__ != "HIPLauncher"
            or runner.profile_scratch_size
            or runner.launch_cooperative_grid
        ):
            return None
        suffix = (compiled.function, compiled.packed_metadata, None, None, None)
        return runner, grid, suffix, compiled
    if (
        type(runner).__name__ != "HCULauncher"
        or runner.global_scratch_size
        or runner.profile_scratch_size
        or runner.launch_cooperative_grid
    ):
        return None
    # Stream is supplied between prefix and suffix on every invocation.
    # Both scratch buffers, metadata callback and launch hooks are unused.
    prefix = (runner.launch_cooperative_grid, *grid)
    suffix = (compiled.function, None, None, compiled.packed_metadata, None, None, None)
    return runner.launch, prefix, suffix, compiled


def _cache_plan(key, tensors, compiled, grid, params, reduction, shape):
    # Both launches have already run. A different launcher ABI only disables reuse.
    try:
        launch = _launcher(compiled, grid)
        if launch is None:
            return
        if reduction is not None:
            reduction = _launcher(*reduction)
            if reduction is None:
                return
        guard = _tensor_guards(*tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None)
        plan = (guard.check, *launch, params, reduction, shape)
    except (AttributeError, TypeError):
        return
    if key not in _plans and len(_plans) >= 128:
        _plans.clear()
    _plans[key] = plan


def inkling_fa4_rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    causal: bool,
    window_size: tuple[int, int],
    rel_extent: int,
    rel_logits: torch.Tensor,
    num_splits: int = 1,
    out: torch.Tensor | None = None,
    backend: str = "triton",
) -> torch.Tensor:
    """Run inference with paged KV and packed relative logits.

    A request for one split allows automatic KV partitioning. Larger explicit
    split counts are preserved.
    """
    key_for_compile = None
    if (
        _tensor_guards is not None
        and out is not None
        and causal is True
        and backend in ("triton", "auto")
        and type(num_splits) is int
        and num_splits == 1
        and type(block_table) is torch.Tensor
        and block_table.is_cuda
        and block_table.ndim == 2
        and block_table.size(1) <= 64
        and type(max_seqlen_q) is int
        and max_seqlen_q > 0
        and type(window_size) is tuple
        and len(window_size) == 2
        and type(window_size[0]) is int
        and type(window_size[1]) is int
        and type(rel_extent) is int
        and type(softmax_scale) is float
        and _can_reuse_launcher()
    ):
        tensors = (
            q,
            key_cache,
            value_cache,
            rel_logits,
            out,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
        )
        device = torch.cuda.current_device()
        key = (device, max_seqlen_q, window_size, rel_extent)
        plan = _plans.get(key)
        # Validate type, dispatch keys, device, dtype, shape and strides first.
        # Pointers and alignment can change even for identical tensor metadata.
        if plan is not None and plan[0](*tensors):
            _, kernel, prefix, suffix, _, params, reduce, shape = plan
            qa, ka, va, ra, oa, ba, la, ca = (t.data_ptr() for t in tensors)
            if not (qa | ka | va | ra | oa | ba | la | ca) & 15:
                stream = triton.runtime.driver.active.get_current_stream(device)
                if reduce is None:
                    kernel(
                        *prefix,
                        stream,
                        *suffix,
                        qa,
                        ka,
                        va,
                        ra,
                        oa,
                        ba,
                        la,
                        ca,
                        softmax_scale,
                        *params,
                    )
                else:
                    temp = torch.empty(shape, device=q.device, dtype=torch.float32)
                    addr = temp.data_ptr()
                    kernel(
                        *prefix,
                        stream,
                        *suffix,
                        qa,
                        ka,
                        va,
                        ra,
                        addr,
                        ba,
                        la,
                        ca,
                        softmax_scale,
                        *params,
                    )
                    merge, head, tail, _ = reduce
                    merge(*head, stream, *tail, addr, oa, shape[1])
                return out
        if all(
            type(t) is torch.Tensor
            and t.layout == torch.strided
            and t.is_cuda
            and t.device.index == device
            and t.is_contiguous()
            and not t.data_ptr() % 16
            and t.numel() < 2**29
            for t in tensors
        ):
            key_for_compile = key
    return _forward(
        q,
        key_cache,
        value_cache,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        rel_extent=rel_extent,
        rel_logits=rel_logits,
        num_splits=num_splits,
        out=out,
        backend=backend,
        plan_key=key_for_compile,
    )


@torch.no_grad()
def _forward(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    causal: bool,
    window_size: tuple[int, int],
    rel_extent: int,
    rel_logits: torch.Tensor,
    num_splits: int = 1,
    out: torch.Tensor | None = None,
    backend: str = "triton",
    plan_key,
) -> torch.Tensor:
    if backend not in ("triton", "auto"):
        raise ValueError(f"Hygon Inkling FA4 supports backend='triton' or 'auto', got {backend!r}")

    if not q.is_cuda or not current_platform.is_hygon():
        raise RuntimeError("Hygon Inkling FA4 requires an active Hygon Triton target")

    _validate_inputs(
        q=q,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        window_size=window_size,
        rel_extent=rel_extent,
        rel_logits=rel_logits,
        num_splits=num_splits,
        out=out,
    )

    # Match FA4 interface window canonicalization. The vLLM wrapper only turns
    # exactly (-1, -1) into (None, None); mixed -1 values remain real local
    # window widths when their sum is non-negative.
    window_left, window_right = (None, None) if window_size == (-1, -1) else window_size
    if causal:
        window_right = 0
    if window_left is not None and window_right is not None and window_left + window_right < 0:
        window_left = None
        window_right = None
    if window_left is None and window_right == 0:
        resolved_causal = True
        is_local = False
        window_right = None
    elif window_left is not None or window_right is not None:
        resolved_causal = False
        is_local = True
    else:
        resolved_causal = causal
        is_local = False

    rel_logits = rel_logits.contiguous()
    batch_size = cache_seqlens.shape[0]
    num_heads = q.shape[1]
    num_kv_heads = key_cache.shape[2]
    head_dim_q = q.shape[2]
    head_dim_v = value_cache.shape[3]
    block_size = key_cache.shape[1]
    if out is None:
        out = torch.empty(
            (q.shape[0], num_heads, head_dim_v),
            dtype=q.dtype,
            device=q.device,
        )

    if batch_size == 0 or q.shape[0] == 0:
        return out.zero_()
    if max_seqlen_q == 0:
        raise ValueError("max_seqlen_q must be positive for non-empty q")

    q_heads_per_kv_head = num_heads // num_kv_heads
    # Use the page-table capacity as a synchronization-free upper bound for KV
    # work.  Reading cache_seqlens.max().item() here would serialize every
    # serving invocation with the CPU.
    max_seqlen_k_bound = block_table.shape[1] * block_size
    cfg = get_preset(
        max_seqlen_q,
        head_dim_q=head_dim_q,
        head_dim_v=head_dim_v,
        q_heads_per_kv_head=q_heads_per_kv_head,
    )
    block_q = cfg["BLOCK_Q"]
    pack_gqa = q_heads_per_kv_head > 1
    scheduler_heads = num_kv_heads if pack_gqa else num_heads
    rows_per_q_token = q_heads_per_kv_head if pack_gqa else 1
    max_scheduler_rows = max_seqlen_q * rows_per_q_token
    max_q_blocks = triton.cdiv(max_scheduler_rows, block_q)
    sm_count = get_sm_count()
    config = HEURISTICS_CONFIGS["inkling_fa4_rel_attention"]
    policy = config["default"] | config["by_sm_count"].get(sm_count, {})
    if num_splits == 1:
        split_k_bound = max_seqlen_k_bound
        if is_local:
            local_span = (
                max_seqlen_q
                + (0 if window_left is None else window_left)
                + (0 if window_right is None else window_right)
            )
            split_k_bound = min(split_k_bound, local_span)
        num_splits = _auto_splits(
            max_seqlen_q,
            split_k_bound,
            cfg["BLOCK_K"],
            max_q_blocks * batch_size * scheduler_heads,
            sm_count,
            policy,
        )
    if (
        plan_key is not None
        and num_splits == 1
        and (resolved_causal or (is_local and window_right == 0 and window_left >= 0))
        and q.dtype == torch.bfloat16
        and block_size == 16
        and head_dim_q == head_dim_v == 128
        and max_seqlen_k_bound <= 1024
        and q_heads_per_kv_head in (1, 2, 4, 8)
        and q.numel() < 2**27
        and max_seqlen_q <= 1024
        and rel_extent <= 65536
        and batch_size * num_kv_heads < 65536
        and (not is_local or window_left <= 65536)
        and getattr(torch.cuda.get_device_properties(q.device), "gcnArchName", "").startswith(
            "gfx936"
        )
    ):
        large_grid = max_scheduler_rows >= policy["large_grid_rows"]
        if large_grid:
            # FlagTree needs a smaller tile and a single wave to reduce LDS pressure.
            tile = "flagtree_large_tile" if _flagtree_hcu else "dense_large_tile"
            m, n, warps = policy[tile]
            parts = 1
        else:
            m, n, warps = policy["dense_tile"]
            parts = (
                1 if max_seqlen_k_bound <= policy["single_split_max_k"] else policy["dense_splits"]
            )
            if _flagtree_hcu and max_seqlen_k_bound >= policy["extra_split_min_k"]:
                programs = batch_size * num_kv_heads * triton.cdiv(max_scheduler_rows, m)
                if programs * parts < sm_count:
                    parts = policy["dense_max_splits"]
        size = q.shape[0] * num_heads
        # 128 FP32 accumulators, max, sum and padding for 16-byte alignment.
        shape = (size, parts, 132)
        temp = torch.empty(shape, dtype=torch.float32, device=q.device) if parts > 1 else out
        grid = (batch_size * num_kv_heads, triton.cdiv(max_scheduler_rows, m), parts)
        params = (
            num_heads,
            num_kv_heads,
            block_table.shape[1],
            rel_extent,
            -1 if resolved_causal else window_left,
            m,
            n,
            parts,
        )
        compiled = _dense_paged_kernel[grid](
            q,
            key_cache,
            value_cache,
            rel_logits,
            temp,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            softmax_scale,
            *params,
            num_warps=warps,
            num_stages=1,
        )
        reduction = None
        if parts > 1:
            combine_grid = (size, 1, 1)
            merge = _reduce_paged[combine_grid](temp, out, parts, num_warps=1)
            reduction = (merge, combine_grid)
        tensors = (
            q,
            key_cache,
            value_cache,
            rel_logits,
            out,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
        )
        _cache_plan(plan_key, tensors, compiled, grid, params, reduction, shape)
        return out

    split_kv = num_splits > 1
    if split_kv:
        partial_out = torch.empty((num_splits, *out.shape), dtype=torch.float32, device=q.device)
        partial_max = torch.empty(
            (num_splits, q.shape[0], num_heads),
            dtype=torch.float32,
            device=q.device,
        )
        partial_sum = torch.empty_like(partial_max)
    else:
        # Unused placeholders keep a single compiled kernel signature.
        partial_out = out
        partial_max = out
        partial_sum = out
    grid = (max_q_blocks, batch_size * scheduler_heads, num_splits)
    _fa4_rel_attn_paged_kernel[grid](
        q,
        key_cache,
        value_cache,
        rel_logits,
        out,
        partial_out,
        partial_max,
        partial_sum,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        value_cache.stride(3),
        rel_logits.stride(0),
        rel_logits.stride(1),
        rel_logits.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        partial_out.stride(0),
        partial_out.stride(1) if split_kv else 0,
        partial_out.stride(2) if split_kv else 0,
        partial_out.stride(3) if split_kv else 0,
        partial_max.stride(0) if split_kv else 0,
        partial_max.stride(1) if split_kv else 0,
        partial_max.stride(2) if split_kv else 0,
        block_table.stride(0),
        block_table.stride(1),
        softmax_scale,
        NUM_HEADS=num_heads,
        NUM_KV_HEADS=num_kv_heads,
        SCHEDULER_HEADS=scheduler_heads,
        Q_HEADS_PER_KV_HEAD=q_heads_per_kv_head,
        PACK_GQA=pack_gqa,
        NUM_SPLITS=num_splits,
        SPLIT_KV=split_kv,
        HEAD_DIM_Q=head_dim_q,
        HEAD_DIM_V=head_dim_v,
        BLOCK_D_Q=max(16, triton.next_power_of_2(head_dim_q)),
        BLOCK_D_V=max(16, triton.next_power_of_2(head_dim_v)),
        REL_EXTENT=rel_extent,
        BLOCK_SIZE=block_size,
        BLOCK_Q=block_q,
        BLOCK_K=cfg["BLOCK_K"],
        CAUSAL=resolved_causal,
        LOCAL=is_local,
        WINDOW_LEFT=0 if window_left is None else window_left,
        WINDOW_RIGHT=0 if window_right is None else window_right,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    if split_kv:
        combine_grid = (q.shape[0] * num_heads,)
        _combine_split_kv_kernel[combine_grid](
            partial_out,
            partial_max,
            partial_sum,
            out,
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_out.stride(3),
            partial_max.stride(0),
            partial_max.stride(1),
            partial_max.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            NUM_HEADS=num_heads,
            NUM_SPLITS=num_splits,
            SPLITS_PAD=triton.next_power_of_2(num_splits),
            HEAD_DIM_V=head_dim_v,
            BLOCK_D_V=max(16, triton.next_power_of_2(head_dim_v)),
            num_warps=4,
        )
    return out


@triton.jit
def _dense_paged_kernel(
    Q,
    K,
    V,
    R,
    Out,
    Table,
    Lengths,
    Cu,
    scale,
    H: tl.constexpr,
    HK: tl.constexpr,
    PAGES: tl.constexpr,
    EXTENT: tl.constexpr,
    LEFT: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    S: tl.constexpr,
):
    # Pack heads that share KV and schedule the last causal tile first.
    G: tl.constexpr = H // HK
    seq = tl.program_id(0) // HK
    head = tl.program_id(0) % HK
    begin = tl.load(Cu + seq)
    qlen = tl.load(Cu + seq + 1) - begin
    klen = tl.load(Lengths + seq)
    tile = tl.cdiv(qlen * G, M) - 1 - tl.program_id(1)
    if tile < 0:
        return
    row = tile * M + tl.arange(0, M)
    valid = row < qlen * G
    pos = row // G + klen - qlen
    qh = (begin + row // G) * H + head * G + row % G
    d = tl.arange(0, 128)
    q = tl.load(Q + qh[:, None] * 128 + d[None, :], valid[:, None], 0.0)
    acc = tl.full((M, 128), 0.0, tl.float32)
    mx = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0.0, tl.float32)
    stop = tl.minimum(klen, klen - qlen + tl.cdiv((tile + 1) * M, G))
    start = 0
    if LEFT >= 0:
        start = tl.maximum(0, klen - qlen + tile * M // G - LEFT) // N
    split = tl.program_id(2)
    for block in range(start + split, tl.cdiv(tl.maximum(stop, 0), N), S):
        col = block * N + tl.arange(0, N)
        live = col < klen
        page = tl.load(Table + seq * PAGES + col // 16, live, 0)
        kv = ((page * 16 + col % 16) * HK + head) * 128
        ptr = kv[:, None] + d[None, :]
        k = tl.load(K + ptr, live[:, None], 0.0)
        v = tl.load(V + ptr, live[:, None], 0.0)
        dist = pos[:, None] - col[None, :]
        mask = valid[:, None] & (dist >= 0)
        if LEFT >= 0:
            mask = mask & (dist <= LEFT)
        bias = tl.load(R + qh[:, None] * EXTENT + dist, mask & (dist < EXTENT), 0.0)
        scores = tl.dot(q, tl.trans(k)) * scale + bias.to(tl.float32)
        scores = tl.where(mask, scores * 1.4426950408889634, -float("inf"))
        new_max = tl.maximum(mx, tl.max(scores, 1))
        safe = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2(mx - safe)
        p = tl.exp2(scores - safe[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        mx = new_max
    if S == 1:
        out = acc / tl.where(denom > 0.0, denom, 1.0)[:, None]
        tl.store(Out + qh[:, None] * 128 + d[None, :], out, valid[:, None])
    else:
        ptr_out = Out + (qh * S + split) * 132
        tl.store(ptr_out[:, None] + d[None, :], acc, valid[:, None])
        tl.store(ptr_out + 128, mx, valid)
        tl.store(ptr_out + 129, denom, valid)


@triton.jit
def _reduce_paged(Temp, Out, S: tl.constexpr):
    row = tl.program_id(0)
    s = tl.arange(0, S)
    d = tl.arange(0, 128)
    ptr = Temp + (row * S + s) * 132
    mx = tl.load(ptr + 128)
    # An empty split carries -inf and zero weight, including all-empty rows.
    denom = tl.load(ptr + 129)
    a = tl.load(ptr[:, None] + d[None, :])
    high = tl.max(mx, 0)
    w = tl.exp2(mx - tl.where(high == -float("inf"), 0.0, high))
    total = tl.sum(w * denom, 0)
    res = tl.sum(a * w[:, None], 0) / tl.where(total > 0.0, total, 1.0)
    tl.store(Out + row * 128 + d, res)
