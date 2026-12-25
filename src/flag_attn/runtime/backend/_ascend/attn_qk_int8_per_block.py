# Copyright 2024 SageAttention Team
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

import torch
import triton
import triton.language as tl

from .ops.quantization import KEY_SCALE_BLOCK, QUERY_SCALE_BLOCK
from .sage import device_properties, normalize_output


@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    Q_scale,
    K_scale,
    Out,
    Mask,
    Lse,
    stride_qz,
    stride_qh,
    stride_qn,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_oz,
    stride_oh,
    stride_on,
    stride_maskz,
    stride_maskh,
    stride_maskm,
    stride_maskn,
    qo_len,
    kv_len,
    num_tiles,
    H: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_SCALE_BLOCK: tl.constexpr,
    BLOCKS_PER_GROUP: tl.constexpr,
    FULL_KV: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    MASK_IS_BOOL: tl.constexpr,
):
    q_tiles = tl.cdiv(qo_len, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    # Reuse the launch workspace across query tiles, including very long sequences.
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        bh = (tile // q_tiles).to(tl.int64)
        batch = bh // H
        head = bh % H
        kv_head = head // GROUPS
        start_m = (tile % q_tiles) * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q_base = Q + batch * stride_qz + head * stride_qh
        k_base = K + batch * stride_kz + kv_head * stride_kh
        v_base = V + batch * stride_vz + kv_head * stride_vh
        q = tl.load(
            q_base + offs_m[:, None] * stride_qn + offs_d[None, :],
            mask=offs_m[:, None] < qo_len,
            other=0,
        )
        q_scale = tl.load(Q_scale + bh * tl.cdiv(qo_len, Q_SCALE_BLOCK) + start_m // Q_SCALE_BLOCK)
        k_scales = K_scale + (bh // GROUPS) * tl.cdiv(kv_len, BLOCK_N)
        m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

        # Run full groups first. Only the remaining keys need single-block steps.
        split = kv_len - kv_len % (BLOCKS_PER_GROUP * BLOCK_N) if HAS_TAIL else kv_len
        for phase in tl.static_range(2 if HAS_TAIL else 1):
            lo = 0 if phase == 0 else split
            hi = split if phase == 0 else kv_len
            group_size = BLOCKS_PER_GROUP if phase == 0 else 1
            for start_n in range(lo, hi, BLOCK_N * group_size):
                scores = ()
                values = ()
                for j in tl.static_range(BLOCKS_PER_GROUP if phase == 0 else 1):
                    start = start_n + j * BLOCK_N
                    cols = start + offs_n
                    k_ptrs = k_base + cols[None, :] * stride_kn + offs_d[:, None]
                    v_ptrs = v_base + cols[:, None] * stride_vn + offs_d[None, :]
                    k_scale = tl.load(k_scales + start // BLOCK_N)
                    if FULL_KV or (HAS_TAIL and phase == 0):
                        k = tl.load(k_ptrs)
                        v = tl.load(v_ptrs)
                    else:
                        k = tl.load(k_ptrs, mask=cols[None, :] < kv_len, other=0)
                        v = tl.load(v_ptrs, mask=cols[:, None] < kv_len, other=0)
                    qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)
                    if Mask is not None:
                        mask_base = Mask + batch * stride_maskz + head * stride_maskh
                        mask = tl.load(
                            mask_base + offs_m[:, None] * stride_maskm + cols[None, :] * stride_maskn,
                            mask=(offs_m[:, None] < qo_len) & (cols[None, :] < kv_len),
                            other=0,
                        )
                        if MASK_IS_BOOL:
                            qk = tl.where(mask != 0, qk, -float("inf"))
                        else:
                            qk += mask
                    if not FULL_KV and (not HAS_TAIL or phase == 1):
                        qk = tl.where(cols[None, :] < kv_len, qk, -float("inf"))
                    scores += (qk,)
                    values += (v,)

                m_new = m_i
                for j in tl.static_range(len(scores)):
                    m_new = tl.maximum(m_new, tl.max(scores[j], 1))
                # A row may have no visible keys until a later block.
                center = tl.where(m_new == -float("inf"), 0.0, m_new) if Mask is not None else m_new
                alpha = tl.math.exp2(m_i - center)

                # Accumulate all PV products on Cube before updating the running output.
                pv = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
                p_sum = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
                for j in tl.static_range(len(scores)):
                    p = tl.math.exp2(scores[j] - center[:, None])
                    p_sum += p
                    pv = tl.dot(p.to(values[j].dtype), values[j], acc=pv)
                l_i = l_i * alpha + tl.sum(p_sum, 1)
                acc = acc * alpha[:, None] + pv
                m_i = m_new

        out = Out + batch * stride_oz + head * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :]
        denom = tl.where(l_i == 0.0, 1.0, l_i) if Mask is not None else l_i
        result = normalize_output(acc, denom, V.type.element_ty == tl.float16 and Out.type.element_ty == tl.float16)
        tl.store(out, result.to(Out.type.element_ty), mask=offs_m[:, None] < qo_len)
        if Lse is not None:
            tl.store(Lse + bh * qo_len + offs_m, tl.log2(l_i) + m_i, mask=offs_m < qo_len)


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
):
    if maxnreg is not None:
        if maxnreg <= 0:
            raise ValueError("maxnreg must be positive")
        raise NotImplementedError("maxnreg is not supported by the Ascend backend")

    out = torch.empty(q.shape, dtype=output_dtype, device=q.device)
    if tensor_layout == "NHD":
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out_hnd = out.transpose(1, 2)
    elif tensor_layout == "HND":
        out_hnd = out
    else:
        raise ValueError(f"tensor_layout {tensor_layout} not supported")

    batch, heads, qo_len, head_dim = q.shape
    kv_heads, kv_len = k.shape[1:3]
    if kv_heads == 0 or heads % kv_heads:
        raise ValueError("The number of query heads must be a multiple of the number of KV heads")
    if attn_mask is not None:
        attn_mask = attn_mask.expand(batch, heads, qo_len, kv_len)
    lse = torch.empty((batch, heads, qo_len), dtype=torch.float32, device=q.device) if return_lse else None
    if (
        attn_mask is None
        and tensor_layout == "HND"
        and head_dim == 128
        and qo_len % 256 == 0
        and kv_len > 0
        and kv_len % 1024 == 0
        and q.dtype == k.dtype == torch.int8
        and v.dtype == torch.float16
        and q_scale.dtype == k_scale.dtype == torch.float32
        and output_dtype in (torch.float16, torch.bfloat16)
        and k.shape == v.shape == (batch, kv_heads, kv_len, head_dim)
        and q_scale.shape == (batch, heads, qo_len // QUERY_SCALE_BLOCK)
        and k_scale.shape == (batch, kv_heads, kv_len // KEY_SCALE_BLOCK)
        and all(x.is_contiguous() and x.device == q.device for x in (q, k, v, q_scale, k_scale))
    ):
        props = device_properties(q.device)
        if props is not None and batch * heads * (qo_len // 256) >= props.cube_core_num:
            from .sage.paired import paired_forward

            with torch.npu.device(q.device):
                paired_forward(q, k, v, q_scale, k_scale, out, lse, props.cube_core_num)
            return out, lse if return_lse else torch.empty(0, dtype=torch.float32, device="cpu")

    # The fallback indexes the last axis and both scale arrays with unit stride.
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    mask_strides = attn_mask.stride() if attn_mask is not None else (0, 0, 0, 0)
    # Leave UB space for the FP16 range check before storing a wide output tile.
    guard_fp16 = v.dtype == output_dtype == torch.float16 and head_dim >= 128
    block_m = 64 if qo_len <= 64 or attn_mask is not None or guard_fp16 else QUERY_SCALE_BLOCK
    # Bound unrolling to four independent 64-key tiles to limit on-chip storage.
    kv_blocks = 4 if attn_mask is None and head_dim <= 128 and kv_len >= 4 * KEY_SCALE_BLOCK else 1
    num_tiles = batch * heads * triton.cdiv(qo_len, block_m)
    cores = triton.runtime.driver.active.utils.get_device_properties(q.device.index)["num_aicore"]
    # Amortize the larger Cube/Vector workspace over enough query tiles and KV groups.
    workspace_slots = 8
    kv_groups = kv_len // (kv_blocks * KEY_SCALE_BLOCK)
    launch_options = {}
    if kv_blocks > 1 and num_tiles >= cores * workspace_slots and kv_groups >= 2 * workspace_slots:
        launch_options = {"set_workspace_multibuffer": workspace_slots, "tile_mix_vector_loop": 4}

    _attn_fwd[(min(num_tiles, cores),)](
        q,
        k,
        v,
        q_scale.contiguous(),
        k_scale.contiguous(),
        out_hnd,
        attn_mask,
        lse,
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        *out_hnd.stride()[:3],
        *mask_strides,
        qo_len,
        kv_len,
        num_tiles,
        H=heads,
        GROUPS=heads // kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=KEY_SCALE_BLOCK,
        Q_SCALE_BLOCK=QUERY_SCALE_BLOCK,
        BLOCKS_PER_GROUP=kv_blocks,
        FULL_KV=kv_len % KEY_SCALE_BLOCK == 0,
        HAS_TAIL=kv_blocks > 1 and kv_len % (kv_blocks * KEY_SCALE_BLOCK) != 0,
        MASK_IS_BOOL=attn_mask is not None and attn_mask.dtype == torch.bool,
        num_warps=4 if head_dim == 64 else 8,
        num_stages=1,
        **launch_options,
    )
    return out, lse if return_lse else torch.empty(0, dtype=torch.float32, device="cpu")
