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

"""Hopper SM90 FlagTree TLE Warp-Specialized TMA + WGMMA forward kernel for PaTH Attention."""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_attn.utils import has_triton_tle, is_sm90_device

RCP_LN2 = 1.44269504


def _allocate_descriptor(size: int, alignment: int, stream: int | None):
    del alignment, stream
    device = triton.runtime.driver.active.get_active_torch_device()
    return torch.empty(size, dtype=torch.uint8, device=device)


@lru_cache(maxsize=1)
def has_hopper_path_tle() -> bool:
    """Return True if Hopper FlagTree TLE warp-specialized TMA + WGMMA APIs are available."""
    return has_triton_tle(
        3,
        6,
        0,
        required_api=(
            "gpu.alloc",
            "gpu.local_ptr",
            "gpu.copy",
            "gpu.wgmma",
            "gpu.wgmma_wait",
            "gpu.alloc_barrier",
            "gpu.alloc_barriers",
            "gpu.barrier_wait",
            "gpu.barrier_arrive",
            "gpu.warp_specialize",
        ),
    )


def can_use_hopper_path_tle(
    q: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    S: int,
) -> bool:
    if cu_seqlens is not None:
        return False
    if q.device.type != "cuda" or not is_sm90_device(q.device):
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or v.dtype != q.dtype:
        return False
    K = q.shape[-1]
    V = v.shape[-1]
    if K != V or K not in (64, 128):
        return False
    if q.shape[1] <= S or q.shape[1] < 2048:
        return False
    return has_hopper_path_tle()


if has_hopper_path_tle():
    import triton.experimental.tle.language as tle

    @triton.jit
    def _path_tle_producer(
        k_local_desc,
        k_large_desc,
        v_desc,
        w1_desc,
        w2_desc,
        hc_desc,
        k_stages,
        v_stages,
        h_smem,
        k_full,
        v_full,
        kv_empty,
        h_full,
        h_empty,
        i_t,
        curr_super_idx,
        BT_VALUE: tl.constexpr,
        S_VALUE: tl.constexpr,
        BN_VALUE: tl.constexpr,
        D_VALUE: tl.constexpr,
        CAPACITY_VALUE: tl.constexpr,
    ):
        SUBS_PER_S: tl.constexpr = S_VALUE // BN_VALUE
        curr_super_start = curr_super_idx * S_VALUE
        num_local = (i_t * BT_VALUE - curr_super_start) // BN_VALUE + 1

        # Phase A + B: local BN-chunks inside current super-chunk (reusing k_stages/v_stages for KV and W1/W2)
        for loc_idx in range(0, num_local):
            offset = i_t * BT_VALUE - loc_idx * BN_VALUE
            step_kv = 2 * loc_idx
            slot_kv = step_kv % CAPACITY_VALUE
            gen_kv = step_kv // CAPACITY_VALUE
            tle.gpu.barrier_wait(kv_empty[slot_kv], phaseIdx=gen_kv)
            tle.gpu.copy(
                k_local_desc,
                k_stages.slot(slot_kv),
                [BN_VALUE, D_VALUE],
                [offset, 0],
                barrier=k_full[slot_kv],
            )
            tle.gpu.copy(
                v_desc,
                v_stages.slot(slot_kv),
                [BN_VALUE, D_VALUE],
                [offset, 0],
                barrier=v_full[slot_kv],
            )
            if offset > 0:
                step_w = 2 * loc_idx + 1
                slot_w = step_w % CAPACITY_VALUE
                gen_w = step_w // CAPACITY_VALUE
                tle.gpu.barrier_wait(kv_empty[slot_w], phaseIdx=gen_w)
                tle.gpu.copy(
                    w1_desc,
                    k_stages.slot(slot_w),
                    [BN_VALUE, D_VALUE],
                    [offset, 0],
                    barrier=k_full[slot_w],
                )
                tle.gpu.copy(
                    w2_desc,
                    v_stages.slot(slot_w),
                    [BN_VALUE, D_VALUE],
                    [offset, 0],
                    barrier=v_full[slot_w],
                )

        # Phase C: all strictly earlier super-chunks (when curr_super_idx > 0, every local offset >= S > 0)
        base_step = 2 * num_local
        for i_s_idx in range(0, curr_super_idx):
            i_s = curr_super_idx - 1 - i_s_idx
            s_start = i_s * S_VALUE
            if i_s > 0:
                tle.gpu.barrier_wait(h_empty, phaseIdx=i_s_idx)
                tle.gpu.copy(
                    hc_desc,
                    h_smem,
                    [D_VALUE, D_VALUE],
                    [i_s * D_VALUE, 0],
                    barrier=h_full,
                )
            for sub in range(0, SUBS_PER_S):
                step = base_step + i_s_idx * SUBS_PER_S + sub
                slot = step % CAPACITY_VALUE
                gen = step // CAPACITY_VALUE
                tle.gpu.barrier_wait(kv_empty[slot], phaseIdx=gen)
                tle.gpu.copy(
                    k_large_desc,
                    k_stages.slot(slot),
                    [BN_VALUE, D_VALUE],
                    [s_start + sub * BN_VALUE, 0],
                    barrier=k_full[slot],
                )
                tle.gpu.copy(
                    v_desc,
                    v_stages.slot(slot),
                    [BN_VALUE, D_VALUE],
                    [s_start + sub * BN_VALUE, 0],
                    barrier=v_full[slot],
                )

    @triton.jit
    def _path_tle_consumer(
        q,
        o,
        o_new,
        g_cumsum,
        L,
        L_new,
        M,
        q_smem,
        k_stages,
        v_stages,
        h_smem,
        k_full,
        v_full,
        kv_empty,
        h_full,
        h_empty,
        i_t,
        bos,
        i_hq,
        T,
        scale,
        curr_super_idx,
        ROW_IN_CTA: tl.constexpr,
        HQ_VALUE: tl.constexpr,
        D_VALUE: tl.constexpr,
        BM_VALUE: tl.constexpr,
        BN_VALUE: tl.constexpr,
        BT_VALUE: tl.constexpr,
        S_VALUE: tl.constexpr,
        CAPACITY_VALUE: tl.constexpr,
        USE_GATE: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        SUBS_PER_S: tl.constexpr = S_VALUE // BN_VALUE
        sm_scale = scale * 1.44269504

        o_q = i_t * BT_VALUE + ROW_IN_CTA + tl.arange(0, BM_VALUE)
        o_d = tl.arange(0, D_VALUE)
        m_q = o_q < T

        q_base = q + (bos * HQ_VALUE + i_hq) * D_VALUE
        o_base = o + (bos * HQ_VALUE + i_hq) * D_VALUE
        o_new_base = o_new + (bos * HQ_VALUE + i_hq) * D_VALUE

        # Keep Q resident in q_smem (0 Q registers in inner loops -> 0 register spills!)
        q_init = tl.load(q_base + o_q[:, None] * (HQ_VALUE * D_VALUE) + o_d[None, :], mask=m_q[:, None], other=0.0)
        if IS_BF16:
            tl.store(tle.gpu.local_ptr(q_smem), q_init.to(tl.bfloat16))
        else:
            tl.store(tle.gpu.local_ptr(q_smem), q_init.to(tl.float16))

        b_o = tl.load(o_base + o_q[:, None] * (HQ_VALUE * D_VALUE) + o_d[None, :], mask=m_q[:, None], other=0.0).to(tl.float32)
        b_l = tl.load(L + bos * HQ_VALUE + i_hq + o_q * HQ_VALUE, mask=m_q, other=0.0).to(tl.float32)
        b_m = tl.load(M + bos * HQ_VALUE + i_hq + o_q * HQ_VALUE, mask=m_q, other=0.0).to(tl.float32)

        if USE_GATE:
            g_base = g_cumsum + bos * HQ_VALUE + i_hq
            b_g_q = tl.load(g_base + o_q * HQ_VALUE, mask=m_q, other=0.0).to(tl.float32)
        else:
            g_base = g_cumsum
            b_g_q = None

        curr_super_start = curr_super_idx * S_VALUE
        num_local = (i_t * BT_VALUE - curr_super_start) // BN_VALUE + 1

        # Phase A + B: TMA + RS-mode WGMMA over local chunks inside current super-chunk
        for loc_idx in range(0, num_local):
            offset = i_t * BT_VALUE - loc_idx * BN_VALUE
            step_kv = 2 * loc_idx
            slot_kv = step_kv % CAPACITY_VALUE
            gen_kv = step_kv // CAPACITY_VALUE
            is_active = (loc_idx > 0) or (ROW_IN_CTA > 0)

            if is_active:
                tle.gpu.barrier_wait(k_full[slot_kv], phaseIdx=gen_kv)
                b_s = tle.gpu.wgmma(q_smem, k_stages.slot(slot_kv), out_dtype=tl.float32, trans_b=True)
                b_s = tle.gpu.wgmma_wait(0, b_s)

                o_k = offset + tl.arange(0, BN_VALUE)
                m_k = o_k < T
                if USE_GATE:
                    b_g_k = tl.load(g_base + o_k * HQ_VALUE, mask=m_k, other=0.0).to(tl.float32)
                    b_s = b_s + b_g_q[:, None] - b_g_k[None, :]
                b_s = tl.where(m_q[:, None] & m_k[None, :], b_s * sm_scale, float("-inf"))
                b_m_new = tl.maximum(b_m, tl.max(b_s, 1))
                alpha = tl.math.exp2(b_m - b_m_new)
                b_p = tl.math.exp2(b_s - b_m_new[:, None])
                b_o *= alpha[:, None]
                b_l = b_l * alpha + tl.sum(b_p, 1)
                b_m = b_m_new

                tle.gpu.barrier_wait(v_full[slot_kv], phaseIdx=gen_kv)
                if IS_BF16:
                    b_o = tle.gpu.wgmma(b_p.to(tl.bfloat16), v_stages.slot(slot_kv), acc=b_o, out_dtype=tl.float32)
                else:
                    b_o = tle.gpu.wgmma(b_p.to(tl.float16), v_stages.slot(slot_kv), acc=b_o, out_dtype=tl.float32)
                b_o = tle.gpu.wgmma_wait(0, b_o)
                tle.gpu.barrier_arrive(kv_empty[slot_kv], phaseIdx=gen_kv)
            else:
                tle.gpu.barrier_wait(k_full[slot_kv], phaseIdx=gen_kv)
                tle.gpu.barrier_wait(v_full[slot_kv], phaseIdx=gen_kv)
                tle.gpu.barrier_arrive(kv_empty[slot_kv], phaseIdx=gen_kv)

            if offset > 0:
                step_w = 2 * loc_idx + 1
                slot_w = step_w % CAPACITY_VALUE
                gen_w = step_w // CAPACITY_VALUE
                if is_active:
                    tle.gpu.barrier_wait(k_full[slot_w], phaseIdx=gen_w)
                    b_s2 = tle.gpu.wgmma(q_smem, k_stages.slot(slot_w), out_dtype=tl.float32, trans_b=True)
                    b_s2 = tle.gpu.wgmma_wait(0, b_s2)
                    tle.gpu.barrier_wait(v_full[slot_w], phaseIdx=gen_w)
                    if IS_BF16:
                        b_dq = tle.gpu.wgmma(b_s2.to(tl.bfloat16), v_stages.slot(slot_w), out_dtype=tl.float32)
                    else:
                        b_dq = tle.gpu.wgmma(b_s2.to(tl.float16), v_stages.slot(slot_w), out_dtype=tl.float32)
                    b_dq = tle.gpu.wgmma_wait(0, b_dq)
                    tle.gpu.barrier_arrive(kv_empty[slot_w], phaseIdx=gen_w)
                    q_cur = tl.load(tle.gpu.local_ptr(q_smem)).to(tl.float32) - b_dq
                    if IS_BF16:
                        tl.store(tle.gpu.local_ptr(q_smem), q_cur.to(tl.bfloat16))
                    else:
                        tl.store(tle.gpu.local_ptr(q_smem), q_cur.to(tl.float16))
                else:
                    tle.gpu.barrier_wait(k_full[slot_w], phaseIdx=gen_w)
                    tle.gpu.barrier_wait(v_full[slot_w], phaseIdx=gen_w)
                    tle.gpu.barrier_arrive(kv_empty[slot_w], phaseIdx=gen_w)

        # Phase C: FA3-pipelined TMA + RS-mode WGMMA over all strictly earlier super-chunks!
        base_step = 2 * num_local
        for i_s_idx in range(0, curr_super_idx):
            i_s = curr_super_idx - 1 - i_s_idx
            s_start = i_s * S_VALUE

            # Prologue: QK[0]
            step0 = base_step + i_s_idx * SUBS_PER_S
            slot0 = step0 % CAPACITY_VALUE
            gen0 = step0 // CAPACITY_VALUE
            tle.gpu.barrier_wait(k_full[slot0], phaseIdx=gen0)
            b_s = tle.gpu.wgmma(q_smem, k_stages.slot(slot0), out_dtype=tl.float32, trans_b=True)
            b_s = tle.gpu.wgmma_wait(0, b_s)

            # Softmax[0]
            if USE_GATE:
                o_k0 = s_start + tl.arange(0, BN_VALUE)
                b_g_k0 = tl.load(g_base + o_k0 * HQ_VALUE).to(tl.float32)
                b_s = b_s + b_g_q[:, None] - b_g_k0[None, :]
            b_s = b_s * sm_scale
            b_m_new = tl.maximum(b_m, tl.max(b_s, 1))
            alpha = tl.math.exp2(b_m - b_m_new)
            b_p = tl.math.exp2(b_s - b_m_new[:, None])
            b_o *= alpha[:, None]
            b_l = b_l * alpha + tl.sum(b_p, 1)
            b_m = b_m_new
            b_p_16 = b_p.to(tl.bfloat16) if IS_BF16 else b_p.to(tl.float16)

            # Steady-state pipeline: overlap QK[sub+1] + Softmax[sub+1] with PV[sub]!
            for sub in range(0, SUBS_PER_S - 1):
                step = step0 + sub
                slot = step % CAPACITY_VALUE
                gen = step // CAPACITY_VALUE
                next_step = step + 1
                next_slot = next_step % CAPACITY_VALUE
                next_gen = next_step // CAPACITY_VALUE

                tle.gpu.barrier_wait(k_full[next_slot], phaseIdx=next_gen)
                b_s_next = tle.gpu.wgmma(q_smem, k_stages.slot(next_slot), out_dtype=tl.float32, trans_b=True)

                tle.gpu.barrier_wait(v_full[slot], phaseIdx=gen)
                b_o = tle.gpu.wgmma(b_p_16, v_stages.slot(slot), acc=b_o, out_dtype=tl.float32)

                # Wait only for QK[sub+1] while PV[sub] executes on Tensor Cores!
                b_s = tle.gpu.wgmma_wait(1, b_s_next)

                if USE_GATE:
                    o_k = s_start + (sub + 1) * BN_VALUE + tl.arange(0, BN_VALUE)
                    b_g_k = tl.load(g_base + o_k * HQ_VALUE).to(tl.float32)
                    b_s = b_s + b_g_q[:, None] - b_g_k[None, :]
                b_s = b_s * sm_scale
                b_m_new = tl.maximum(b_m, tl.max(b_s, 1))
                alpha = tl.math.exp2(b_m - b_m_new)
                b_p = tl.math.exp2(b_s - b_m_new[:, None])
                b_l = b_l * alpha + tl.sum(b_p, 1)
                b_m = b_m_new
                b_p_16 = b_p.to(tl.bfloat16) if IS_BF16 else b_p.to(tl.float16)

                b_o = tle.gpu.wgmma_wait(0, b_o)
                tle.gpu.barrier_arrive(kv_empty[slot], phaseIdx=gen)
                b_o *= alpha[:, None]

            # Epilogue: overlap Q @ H[i_s] with PV[SUBS_PER_S - 1]!
            last_step = step0 + SUBS_PER_S - 1
            last_slot = last_step % CAPACITY_VALUE
            last_gen = last_step // CAPACITY_VALUE
            if i_s > 0:
                tle.gpu.barrier_wait(h_full, phaseIdx=i_s_idx)
                b_qh = tle.gpu.wgmma(q_smem, h_smem, out_dtype=tl.float32)
                tle.gpu.barrier_wait(v_full[last_slot], phaseIdx=last_gen)
                b_o = tle.gpu.wgmma(b_p_16, v_stages.slot(last_slot), acc=b_o, out_dtype=tl.float32)
                b_qh = tle.gpu.wgmma_wait(1, b_qh)
                tle.gpu.barrier_arrive(h_empty, phaseIdx=i_s_idx)
                q_cur = tl.load(tle.gpu.local_ptr(q_smem)).to(tl.float32) - b_qh
                if IS_BF16:
                    tl.store(tle.gpu.local_ptr(q_smem), q_cur.to(tl.bfloat16))
                else:
                    tl.store(tle.gpu.local_ptr(q_smem), q_cur.to(tl.float16))
                b_o = tle.gpu.wgmma_wait(0, b_o)
                tle.gpu.barrier_arrive(kv_empty[last_slot], phaseIdx=last_gen)
            else:
                tle.gpu.barrier_wait(v_full[last_slot], phaseIdx=last_gen)
                b_o = tle.gpu.wgmma(b_p_16, v_stages.slot(last_slot), acc=b_o, out_dtype=tl.float32)
                b_o = tle.gpu.wgmma_wait(0, b_o)
                tle.gpu.barrier_arrive(kv_empty[last_slot], phaseIdx=last_gen)

        b_o = b_o / b_l[:, None]
        tl.store(o_new_base + o_q[:, None] * (HQ_VALUE * D_VALUE) + o_d[None, :], b_o.to(o_new.dtype.element_ty), mask=m_q[:, None])
        b_l = tl.math.log2(b_l) + b_m
        tl.store(L_new + bos * HQ_VALUE + i_hq + o_q * HQ_VALUE, b_l.to(L_new.dtype.element_ty), mask=m_q)

    @triton.jit(do_not_specialize=["T", "NS", "NT"])
    def tle_parallel_path_fwd_kernel(
        q,
        k,
        k_large,
        v,
        o,
        o_new,
        g_cumsum,
        w1,
        w2,
        hc_whole,
        scale,
        L,
        L_new,
        M,
        T,
        NS,
        NT,
        G_VALUE: tl.constexpr,
        HQ_VALUE: tl.constexpr,
        H_VALUE: tl.constexpr,
        D_VALUE: tl.constexpr,
        BM_VALUE: tl.constexpr,
        BN_VALUE: tl.constexpr,
        BT_VALUE: tl.constexpr,
        S_VALUE: tl.constexpr,
        CAPACITY_VALUE: tl.constexpr,
        USE_GATE: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        # LPT + GQA-clustered grid (B * HQ, NT): schedules longest causal CTAs first and shares KV in L2 across G heads
        i_bh = tl.program_id(0).to(tl.int64)
        i_t = NT - 1 - tl.program_id(1)
        i_b, i_hq = i_bh // HQ_VALUE, i_bh % HQ_VALUE
        i_h = i_hq // G_VALUE
        bos = (i_b * T).to(tl.int64)
        curr_super_idx = i_t * BT_VALUE // S_VALUE

        k_local_desc = tl.make_tensor_descriptor(
            k + (bos * H_VALUE + i_h) * D_VALUE,
            shape=[T, D_VALUE],
            strides=[H_VALUE * D_VALUE, 1],
            block_shape=[BN_VALUE, D_VALUE],
        )
        k_large_desc = tl.make_tensor_descriptor(
            k_large + (bos * H_VALUE + i_h) * D_VALUE,
            shape=[T, D_VALUE],
            strides=[H_VALUE * D_VALUE, 1],
            block_shape=[BN_VALUE, D_VALUE],
        )
        v_desc = tl.make_tensor_descriptor(
            v + (bos * H_VALUE + i_h) * D_VALUE,
            shape=[T, D_VALUE],
            strides=[H_VALUE * D_VALUE, 1],
            block_shape=[BN_VALUE, D_VALUE],
        )
        w1_desc = tl.make_tensor_descriptor(
            w1 + (bos * H_VALUE + i_h) * D_VALUE,
            shape=[T, D_VALUE],
            strides=[H_VALUE * D_VALUE, 1],
            block_shape=[BN_VALUE, D_VALUE],
        )
        w2_desc = tl.make_tensor_descriptor(
            w2 + (bos * H_VALUE + i_h) * D_VALUE,
            shape=[T, D_VALUE],
            strides=[H_VALUE * D_VALUE, 1],
            block_shape=[BN_VALUE, D_VALUE],
        )
        hc_desc = tl.make_tensor_descriptor(
            hc_whole + (i_b * H_VALUE + i_h) * NS * D_VALUE * D_VALUE,
            shape=[NS * D_VALUE, D_VALUE],
            strides=[D_VALUE, 1],
            block_shape=[D_VALUE, D_VALUE],
        )

        if IS_BF16:
            k_stages = tle.gpu.alloc((CAPACITY_VALUE, BN_VALUE, D_VALUE), dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
            v_stages = tle.gpu.alloc((CAPACITY_VALUE, BN_VALUE, D_VALUE), dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
            h_smem = tle.gpu.alloc((D_VALUE, D_VALUE), dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
            q0 = tle.gpu.alloc((BM_VALUE, D_VALUE), dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
            q1 = tle.gpu.alloc((BM_VALUE, D_VALUE), dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
        else:
            k_stages = tle.gpu.alloc((CAPACITY_VALUE, BN_VALUE, D_VALUE), dtype=tl.float16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
            v_stages = tle.gpu.alloc((CAPACITY_VALUE, BN_VALUE, D_VALUE), dtype=tl.float16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
            h_smem = tle.gpu.alloc((D_VALUE, D_VALUE), dtype=tl.float16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
            q0 = tle.gpu.alloc((BM_VALUE, D_VALUE), dtype=tl.float16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)
            q1 = tle.gpu.alloc((BM_VALUE, D_VALUE), dtype=tl.float16, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=True)

        BAR_N: tl.constexpr = 4 if CAPACITY_VALUE > 2 else 2
        k_full = tle.gpu.alloc_barriers(num_barriers=BAR_N, expect_bytes=BN_VALUE * D_VALUE * 2)
        v_full = tle.gpu.alloc_barriers(num_barriers=BAR_N, expect_bytes=BN_VALUE * D_VALUE * 2)
        kv_empty = tle.gpu.alloc_barriers(num_barriers=BAR_N, arrive_count=2, init=tle.gpu.READY)
        h_full = tle.gpu.alloc_barrier(expect_bytes=D_VALUE * D_VALUE * 2)
        h_empty = tle.gpu.alloc_barrier(arrive_count=2, init=tle.gpu.READY)

        tle.gpu.warp_specialize(
            [
                (
                    _path_tle_producer,
                    (
                        k_local_desc,
                        k_large_desc,
                        v_desc,
                        w1_desc,
                        w2_desc,
                        hc_desc,
                        k_stages,
                        v_stages,
                        h_smem,
                        k_full,
                        v_full,
                        kv_empty,
                        h_full,
                        h_empty,
                        i_t,
                        curr_super_idx,
                        BT_VALUE,
                        S_VALUE,
                        BN_VALUE,
                        D_VALUE,
                        CAPACITY_VALUE,
                    ),
                ),
                (
                    _path_tle_consumer,
                    (
                        q,
                        o,
                        o_new,
                        g_cumsum,
                        L,
                        L_new,
                        M,
                        q0,
                        k_stages,
                        v_stages,
                        h_smem,
                        k_full,
                        v_full,
                        kv_empty,
                        h_full,
                        h_empty,
                        i_t,
                        bos,
                        i_hq,
                        T,
                        scale,
                        curr_super_idx,
                        0,
                        HQ_VALUE,
                        D_VALUE,
                        BM_VALUE,
                        BN_VALUE,
                        BT_VALUE,
                        S_VALUE,
                        CAPACITY_VALUE,
                        USE_GATE,
                        IS_BF16,
                    ),
                ),
                (
                    _path_tle_consumer,
                    (
                        q,
                        o,
                        o_new,
                        g_cumsum,
                        L,
                        L_new,
                        M,
                        q1,
                        k_stages,
                        v_stages,
                        h_smem,
                        k_full,
                        v_full,
                        kv_empty,
                        h_full,
                        h_empty,
                        i_t,
                        bos,
                        i_hq,
                        T,
                        scale,
                        curr_super_idx,
                        BM_VALUE,
                        HQ_VALUE,
                        D_VALUE,
                        BM_VALUE,
                        BN_VALUE,
                        BT_VALUE,
                        S_VALUE,
                        CAPACITY_VALUE,
                        USE_GATE,
                        IS_BF16,
                    ),
                ),
            ],
            [4, 4],
            [224, 224],
        )


def hopper_tle_parallel_path_fwd_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    k_large: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    hc_whole: torch.Tensor,
    scale: float,
    L: torch.Tensor,
    M: torch.Tensor,
    S: int,
    capacity: int | None = None,
    hc_tma_layout: bool = False,
):
    """Launch Hopper SM90 Warp-Specialized TMA+WGMMA inter-chunk forward kernel."""
    B, T, HQ, D = q.shape
    H = k.shape[-2]
    G = HQ // H
    BT = 128
    BM = 64
    BN = 64
    NS = triton.cdiv(T, S)
    NT = triton.cdiv(T, BT)

    if capacity is None:
        capacity = 3 if D == 128 else 4

    if hc_tma_layout and hc_whole.dtype == v.dtype and hc_whole.is_contiguous():
        hc_tma = hc_whole
    else:
        hc_tma = hc_whole.view(B, NS, H, D, D).transpose(1, 2).contiguous().to(v.dtype)
    w1_tma = w1 if w1.dtype == v.dtype else w1.to(v.dtype)
    w2_tma = w2 if w2.dtype == v.dtype else w2.to(v.dtype)

    triton.set_allocator(_allocate_descriptor)
    o_new = torch.empty_like(o, dtype=v.dtype)
    L_new = torch.empty_like(L)

    tle_parallel_path_fwd_kernel[(B * HQ, NT)](
        q=q,
        k=k,
        k_large=k_large,
        v=v,
        o=o,
        o_new=o_new,
        g_cumsum=g_cumsum if g_cumsum is not None else L,
        w1=w1_tma,
        w2=w2_tma,
        hc_whole=hc_tma,
        scale=scale,
        L=L,
        L_new=L_new,
        M=M,
        T=T,
        NS=NS,
        NT=NT,
        G_VALUE=G,
        HQ_VALUE=HQ,
        H_VALUE=H,
        D_VALUE=D,
        BM_VALUE=BM,
        BN_VALUE=BN,
        BT_VALUE=BT,
        S_VALUE=S,
        CAPACITY_VALUE=capacity,
        USE_GATE=g_cumsum is not None,
        IS_BF16=v.dtype == torch.bfloat16,
        num_warps=4,
        num_stages=1,
    )
    return o_new, L_new
