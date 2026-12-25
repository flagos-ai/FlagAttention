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

_TILE_CONFIGS = [
    triton.Config({"BLOCK_M": block_m, "BLOCK_N": block_n}, num_warps=num_warps, num_stages=1)
    for block_m, block_n in ((64, 64), (128, 64), (128, 32))
    for num_warps in (4, 8)
]


def _prune_tile_configs(configs, named_args, **kwargs):
    if torch.version.hip is not None:
        expected_warps = 4
    else:
        expected_warps = 4 if kwargs["HEAD_DIM"] == 64 else 8
    return [config for config in configs if config.num_warps == expected_warps]

@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q, q_scale, qo_len, kv_len,
                    K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                    start_m, mask_ptrs, stride_maskn,
                    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
                    STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,
                    K_SCALE_BLOCK: tl.constexpr,
                    ):
    lo, hi = 0, kv_len
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_block = None
        skip = False
        if mask_ptrs is not None:
            if mask_ptrs.dtype.element_ty == tl.int1:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=False)
            else:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=-1.0e6)
        if not skip:
            k_mask = offs_n[None, :] < (kv_len - start_n)
            k = tl.load(K_ptrs, mask=k_mask)
            k_scale = tl.load(K_scale_ptr + start_n // K_SCALE_BLOCK)

            qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)

            if mask_block is not None:
                if mask_block.dtype == tl.int1:
                    qk = qk + tl.where(mask_block, 0, -1.0e6)
                else:
                    qk = qk + mask_block
            else:
                qk += tl.where(k_mask, 0, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)

            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij

            acc = acc * alpha[:, None]

            v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n))
            p = p.to(tl.float16)

            acc += tl.dot(p, v, out_dtype=tl.float16)
            m_i = m_ij
        K_ptrs += BLOCK_N * stride_kn
        V_ptrs += BLOCK_N * stride_vn
    return acc, l_i, m_i

@triton.jit
def _attn_fwd_inner_static(acc, l_i, m_i, q, q_scale, qo_len, kv_len,
                           K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                           start_m, mask_ptrs, stride_maskn,
                           BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
                           STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,
                           KV_BLOCKS: tl.constexpr, FULL_KV: tl.constexpr,
                           K_SCALE_BLOCK: tl.constexpr,
                           ):
    for block_id in tl.static_range(0, KV_BLOCKS):
        start_n = block_id * BLOCK_N
        K_block_ptrs = K_ptrs + start_n * stride_kn
        K_scale_block_ptr = K_scale_ptr + (block_id * BLOCK_N) // K_SCALE_BLOCK
        V_block_ptrs = V_ptrs + start_n * stride_vn
        mask_block = None
        skip = False
        if mask_ptrs is not None:
            if mask_ptrs.dtype.element_ty == tl.int1:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=False)
            else:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=-1.0e6)
        if not skip:
            if FULL_KV:
                k = tl.load(K_block_ptrs)
            else:
                k_mask = offs_n[None, :] < (kv_len - start_n)
                k = tl.load(K_block_ptrs, mask=k_mask, other=0)
            k_scale = tl.load(K_scale_block_ptr)

            qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)

            if mask_block is not None:
                if mask_block.dtype == tl.int1:
                    qk = qk + tl.where(mask_block, 0, -1.0e6)
                else:
                    qk = qk + mask_block
            elif not FULL_KV:
                qk += tl.where(k_mask, 0, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)

            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij

            acc = acc * alpha[:, None]

            if FULL_KV:
                v = tl.load(V_block_ptrs)
            else:
                v = tl.load(
                    V_block_ptrs,
                    mask=offs_n[:, None] < (kv_len - start_n),
                    other=0,
                )
            p = p.to(tl.float16)

            acc += tl.dot(p, v, out_dtype=tl.float16)
            m_i = m_ij
    return acc, l_i, m_i

@triton.autotune(
    configs=_TILE_CONFIGS,
    key=["qo_len", "kv_len", "H", "HEAD_DIM", "num_kv_groups", "RETURN_LSE"],
    prune_configs_by={"early_config_prune": _prune_tile_configs},
    cache_results=True,
)
@triton.heuristics({
    "KV_BLOCKS": lambda args: triton.cdiv(args["kv_len"], args["BLOCK_N"]),
    "FULL_KV": lambda args: args["kv_len"] % args["BLOCK_N"] == 0,
})
@triton.jit
def _attn_fwd(Q, K, V, Q_scale, K_scale, Out, mask, Lse,
              stride_qz, stride_qh, stride_qn,
              stride_kz, stride_kh, stride_kn,
              stride_vz, stride_vh, stride_vn,
              stride_oz, stride_oh, stride_on,
              stride_maskz, stride_maskh, stride_maskm, stride_maskn,
              qo_len, kv_len, H: tl.constexpr, num_kv_groups: tl.constexpr,
              HEAD_DIM: tl.constexpr,
              BLOCK_M: tl.constexpr,
              BLOCK_N: tl.constexpr,
              STAGE: tl.constexpr,
              RETURN_LSE: tl.constexpr,
              STATIC_KV: tl.constexpr,
              KV_BLOCKS: tl.constexpr,
              FULL_KV: tl.constexpr,
              Q_SCALE_BLOCK: tl.constexpr,
              K_SCALE_BLOCK: tl.constexpr,
              ):
    start_m = tl.program_id(0)

    off_z = tl.program_id(2).to(tl.int64)
    off_h = tl.program_id(1).to(tl.int64)

    q_scale_offset = (off_z * H + off_h) * tl.cdiv(qo_len, Q_SCALE_BLOCK)
    k_scale_offset = (off_z * (H // num_kv_groups) + off_h // num_kv_groups) * tl.cdiv(kv_len, K_SCALE_BLOCK)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    Q_ptrs = Q + (off_z * stride_qz + off_h * stride_qh) + offs_m[:, None] * stride_qn + offs_k[None, :]
    Q_scale_ptr = Q_scale + q_scale_offset + (start_m * BLOCK_M) // Q_SCALE_BLOCK
    K_ptrs = K + (off_z * stride_kz + (off_h // num_kv_groups) * stride_kh) + offs_n[None, :] * stride_kn + offs_k[:, None]
    K_scale_ptr = K_scale + k_scale_offset
    V_ptrs = V + (off_z * stride_vz + (off_h // num_kv_groups) * stride_vh) + offs_n[:, None] * stride_vn + offs_k[None, :]
    O_block_ptr = Out + (off_z * stride_oz + off_h * stride_oh) + offs_m[:, None] * stride_on + offs_k[None, :]
    if mask is None:
        mask_ptrs = None
    else:
        mask_ptrs = mask + (off_z * stride_maskz + off_h * stride_maskh) + offs_m[:, None] * stride_maskm + offs_n[None, :] * stride_maskn

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q = tl.load(Q_ptrs, mask = offs_m[:, None] < qo_len)
    q_scale = tl.load(Q_scale_ptr)
    if STATIC_KV:
        acc, l_i, m_i = _attn_fwd_inner_static(acc, l_i, m_i, q, q_scale, qo_len, kv_len, K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                                               start_m, mask_ptrs, stride_maskn,
                                               BLOCK_M, HEAD_DIM, BLOCK_N,
                                               4 - STAGE, offs_m, offs_n, KV_BLOCKS, FULL_KV,
                                               K_SCALE_BLOCK
                                               )
    else:
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, q_scale, qo_len, kv_len, K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                                        start_m, mask_ptrs, stride_maskn,
                                        BLOCK_M, HEAD_DIM, BLOCK_N,
                                        4 - STAGE, offs_m, offs_n, K_SCALE_BLOCK
                                        )
    acc = acc / l_i[:, None]
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask = (offs_m[:, None] < qo_len))

    if RETURN_LSE:
        lse_ptrs = Lse + (off_z * qo_len * H + off_h * qo_len) + offs_m
        l_i = tl.log2(l_i) + m_i
        tl.store(lse_ptrs, l_i, mask = (offs_m < qo_len))


# Pack V so each lane can load eight contiguous FP16 values.
# Keep the original 64-token normalization and PV rounding boundaries.
@triton.jit
def _interleave_v(V, P):
    # Match the four lane groups of the 16-token MMAC operand.
    idx = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    v = tl.load(V + idx)
    v = tl.trans(v.reshape(4, 4, 4, 4, 2, 4), 2, 1, 5, 3, 4, 0)
    tl.store(P + idx, v.reshape(2048))


@triton.constexpr_function
def _wave_code(t):
    # Each wave owns 64 rows. Retain all 64 logits before the online update.
    lines = []
    emit = lines.append

    def reg(i, width=4):
        return f"v[{i}:{i+width-1}]"

    def load_k(part):
        for j in range(2 * part, 2 * part + 2):
            for h in range(2):
                emit(
                    f"buffer_load_dwordx4 {reg(160+j*8+h*4)}, $142, s[28:31], s{20+part} offen offset:{(j%2)*2048+h*64}"
                )

    def load_v(z):
        for j in range(4):
            emit(
                f"buffer_load_dwordx4 {reg(176-16*(z%2)+j*4)}, $136, s[16:19], s{22+j} offen offset:{z*1024}"
            )

    def exchange():
        for h in range(3):
            emit(f"ds_bpermute_b32 v{236+h}, ${138+h}, v242")

    def offsets():
        emit("s_lshr_b32 s20, s22, 1")
        emit("s_add_u32 s21, s20, 4096")
        for j in range(1, 4):
            emit(f"s_add_u32 s{22+j}, s22, {4096*j}")

    for j in range(4):
        for i in range(2):
            emit(
                f"global_load_dwordx4 {reg(128+8*j+4*i)}, ${132+j//2}, off offset:{2048*(j%2)+i*64}"
            )
    for base, arg in ((16, 134), (28, 141)):
        emit(f"s_mov_b64 s[{base}:{base+1}], ${arg}")
        emit(f"s_mov_b32 s{base+2}, 0x7ffffffe")
        emit(f"s_mov_b32 s{base+3}, 0x27000")
    emit("s_mov_b32 s22, 0")
    emit("s_mov_b32 s26, 0")
    offsets()
    load_k(0)
    load_k(1)
    for i in range(128):
        emit(f"v_mov_b32 v{i}, 0")
    for i in range(4):
        emit(f"v_mov_b32 v{224+i}, 0xff800000")
        emit(f"v_mov_b32 v{228+i}, 0")
    # Int8 dot products stay within +/-2**21. The biased bits map exactly
    # to FP32. Subtract the bias before applying the original FP32 scale.
    emit("1:")
    emit("s_load_dword s27, $135, s26")
    emit("s_add_u32 s26, s26, 4")
    for j in range(4):
        emit(f"v_mov_b32 v{240+j}, 0x4b200000")
    emit("s_waitcnt vmcnt(0)")
    for i in range(4):
        b = 192 + 8 * i
        for j in range(4):
            # The final query group can reuse consumed key registers.
            dest = b + 4 * j if i != 3 else (236 if not j else 160 + 4 * j)
            dst = reg(dest)
            for k in range(4):
                init = dst if k else reg(240)
                emit(
                    f"v_mmac_i32_16x16x32_i8 {dst}, {reg(128+i*8+2*k,2)}, {reg(160+j*8+2*k,2)}, {init}"
                )
            if i == 3 and j == 0:
                for h in range(4):
                    emit(f"v_mov_b32 v{160+h}, v{236+h}")
        if i == 3:
            load_v(0)
            b = 160
        if i == 0:
            emit("s_waitcnt lgkmcnt(0)")
        emit("v_mul_f32 v236, s27, $137")
        emit("v_mov_b32 v237, v236")
        emit("v_mov_b32 v238, 0xcb200000")
        emit("v_mov_b32 v239, 0xcb200000")
        for j in range(0, 16, 2):
            emit(f"v_pk_add_f32 {reg(b+j,2)}, {reg(b+j,2)}, v[238:239]")
        for j in range(0, 16, 2):
            emit(f"v_pk_mul_f32 {reg(b+j,2)}, {reg(b+j,2)}, v[236:237]")
        for j in range(5):
            p = b + 3 * j
            emit(f"v_max3_f32 v{236+j}, v{p}, v{p+1}, v{p+2}")
        emit("v_max3_f32 v241, v236, v237, v238")
        emit(f"v_max3_f32 v242, v239, v240, v{b+15}")
        emit(f"v_max3_f32 v242, v241, v242, v{224+i}")
        exchange()
        emit("s_waitcnt lgkmcnt(0)")
        emit("v_max3_f32 v236, v236, v237, v238")
        emit("v_max_f32 v242, v242, v236")
        emit(f"v_sub_f32 v{232+i}, v{224+i}, v242")
        emit(f"v_mov_b32 v{224+i}, v242")
        emit(f"v_exp_f32 v{232+i}, v{232+i}")
        emit("v_sub_f32 v242, 0, v242")
        emit("v_mov_b32 v243, v242")
        for j in range(0, 16, 2):
            emit(f"v_pk_add_f32 {reg(b+j,2)}, {reg(b+j,2)}, v[242:243]")
        for j in range(16):
            emit(f"v_exp_f32 v{b+j}, v{b+j}")
        # Keep the denominator in FP32 until the final cross-lane reduction.
        for d in (8, 4, 2):
            for j in range(0, d, 2):
                dst = reg(236 + j, 2)
                src = reg(b + j, 2) if d == 8 else dst
                rhs = reg((b if d == 8 else 236) + j + d, 2)
                emit(f"v_pk_add_f32 {dst}, {src}, {rhs}")
        emit("v_add_f32 v236, v236, v237")
        emit(f"v_fma_f32 v{228+i}, v{228+i}, v{232+i}, v236")
        for j in range(16):
            emit(f"v_cvt_f16_f32 v{b+j}, v{b+j}")
        for j in range(8):
            emit(f"v_pack_b32_f16 v{192+8*i+j}, v{b+j*2}, v{b+1+j*2}")
        for j in range(4):
            value = "0" if i == 3 else "0x4b200000"
            emit(f"v_mov_b32 v{240+j}, {value}")
    load_v(1)
    for z in range(4):
        emit("s_waitcnt vmcnt(4)")
        for i in range(4):
            for h in range(2):
                dst = reg(236)
                for j in range(4):
                    init = dst if j else reg(240)
                    emit(
                        f"v_mmac_f32_16x16x16_f16 {dst}, {reg(192+i*8+2*j,2)}, {reg(176-16*(z%2)+4*j+2*h,2)}, {init}"
                    )
                # Round the 64-token PV tile once before the FP32 FMA.
                for j in range(4):
                    emit(f"v_cvt_f16_f32 v{236+j}, v{236+j}")
                for j in range(4):
                    p = 32 * i + 8 * z + 4 * h + j
                    emit(
                        f"v_fma_mix_f32 v{p}, v{p}, v{232+i}, v{236+j} op_sel_hi:[0,0,1]"
                    )
        if z < 2:
            load_v(z + 2)
        else:
            if z == 2:
                emit("s_add_u32 s22, s22, 16384")
                emit(f"s_min_u32 s22, s22, {t*256-16384}")
                offsets()
            load_k(3 - z)
    emit(f"s_cmp_lt_u32 s26, {t//16}")
    emit("s_cbranch_scc1 1b")
    emit("s_waitcnt vmcnt(0)")
    for i in range(4):
        emit(f"v_mov_b32 v242, v{228+i}")
        exchange()
        emit("s_waitcnt lgkmcnt(0)")
        for j in range(3):
            emit(f"v_add_f32 v{228+i}, v{228+i}, v{236+j}")
        emit(f"v_mov_b32 v{128+i}, v{228+i}")
    return "\n".join(lines)


@triton.constexpr_function
def _wave_constraints():
    return ",".join(
        [f"=&{{v{i}}}" for i in range(132)]
        + ["v", "v", "s", "s", "v", "v", "v", "v", "v", "s", "v"]
        + [f"~{{v{i}}}" for i in range(132, 244)]
        + [f"~{{s{i}}}" for i in range(16, 32)]
        + ["~{vcc}", "~{scc}", "~{memory}"]
    )


@triton.jit
def _dense_wave(Q, K, P, QS, KS, O, T: tl.constexpr):
    bh = tl.program_id(1)
    lane = tl.arange(0, 64)
    row = tl.program_id(0) * 64
    off = bh * T * 128
    q = Q + off + (row + lane % 16) * 128 + lane // 16 * 16
    qs = tl.load(QS + bh * (T // 128) + row // 128)
    y = tl.inline_asm_elementwise(
        _wave_code(T),
        constraints=_wave_constraints(),
        args=[
            q.to(tl.int64),
            (q + 4096).to(tl.int64),
            (P + off).to(tl.int64),
            (KS + bh * (T // 64)).to(tl.int64),
            lane * 16,
            qs,
            (lane ^ 16) * 4,
            (lane ^ 32) * 4,
            (lane ^ 48) * 4,
            (K + off).to(tl.int64),
            lane % 16 * 128 + lane // 16 * 16,
        ],
        dtype=(tl.float32,) * 132,
        is_pure=False,
        pack=1,
    )
    for z in tl.static_range(16):
        a = tl.join(
            tl.join(
                tl.join((y[8 * z] / y[128 + z // 4]), (y[8 * z + 4] / y[128 + z // 4])),
                tl.join(
                    (y[8 * z + 2] / y[128 + z // 4]), (y[8 * z + 6] / y[128 + z // 4])
                ),
            ),
            tl.join(
                tl.join(
                    (y[8 * z + 1] / y[128 + z // 4]), (y[8 * z + 5] / y[128 + z // 4])
                ),
                tl.join(
                    (y[8 * z + 3] / y[128 + z // 4]), (y[8 * z + 7] / y[128 + z // 4])
                ),
            ),
        ).reshape(64, 8)
        ptr = (
            O
            + off
            + (row + lane % 16 + (z // 4) * 16) * 128
            + (lane // 16) * 8
            + (z % 4) * 32
        )
        tl.store(
            ptr[:, None] + tl.arange(0, 8)[None, :],
            a.to(tl.bfloat16),
        )


def _can_use_wave(q, k, v, qs, ks):
    if torch.version.hip is None or not q.is_cuda or q.ndim != 4:
        return False
    b, h, t, d = q.shape
    if not (0 < b * h <= 65535 and d == 128 and t >= 512 and t % 128 == 0):
        return False
    # Descriptor offsets and the per-head byte range must fit signed 32 bits.
    if q.numel() >= 1 << 30 or q.shape != k.shape or q.shape != v.shape:
        return False
    if qs.shape != (b, h, t // 128) or ks.shape != (b, h, t // 64):
        return False
    if q.dtype != torch.int8 or k.dtype != torch.int8 or v.dtype != torch.float16:
        return False
    if qs.dtype != torch.float32 or ks.dtype != torch.float32:
        return False
    device = q.device
    if device.index != torch.cuda.current_device():
        return False
    for x in (q, k, v, qs, ks):
        if (
            x.device != device
            or not x.is_contiguous()
            or x.storage_offset()
            or x.data_ptr() % 16
        ):
            return False
    target = triton.runtime.driver.active.get_current_target()
    return (
        target.backend == "hip"
        and target.warp_size == 64
        and torch.cuda.get_device_capability(device) == (9, 3)
    )


def forward(q, k, v, q_scale, k_scale, tensor_layout="HND", attn_mask=None,
            output_dtype=torch.float16, return_lse=False, maxnreg=None):
    if (
        output_dtype == torch.bfloat16 and tensor_layout == "HND"
        and attn_mask is None and not return_lse and maxnreg is None
        and _can_use_wave(q, k, v, q_scale, k_scale)
    ):
        b, h, t, _ = q.shape
        packed = torch.empty_like(v)
        _interleave_v[(b * h * t // 16,)](v, packed, num_warps=4, num_stages=1)
        out = torch.empty_like(v, dtype=output_dtype, memory_format=torch.contiguous_format)
        _dense_wave[(t // 64, b * h)](
            q, k, packed, q_scale, k_scale, out, t, num_warps=1, num_stages=1
        )
        return out, torch.empty(0, dtype=torch.float32, device="cpu")

    stage = 1

    o = torch.empty(q.shape, dtype=output_dtype, device=q.device)

    if tensor_layout == "HND":
        b, h_qo, qo_len, head_dim = q.shape
        _, h_kv, kv_len, _ = k.shape

        stride_bz_q, stride_h_q, stride_seq_q = q.stride(0), q.stride(1), q.stride(2)
        stride_bz_k, stride_h_k, stride_seq_k = k.stride(0), k.stride(1), k.stride(2)
        stride_bz_v, stride_h_v, stride_seq_v = v.stride(0), v.stride(1), v.stride(2)
        stride_bz_o, stride_h_o, stride_seq_o = o.stride(0), o.stride(1), o.stride(2)
    elif tensor_layout == "NHD":
        b, qo_len, h_qo, head_dim = q.shape
        _, kv_len, h_kv, _ = k.shape

        stride_bz_q, stride_h_q, stride_seq_q = q.stride(0), q.stride(2), q.stride(1)
        stride_bz_k, stride_h_k, stride_seq_k = k.stride(0), k.stride(2), k.stride(1)
        stride_bz_v, stride_h_v, stride_seq_v = v.stride(0), v.stride(2), v.stride(1)
        stride_bz_o, stride_h_o, stride_seq_o = o.stride(0), o.stride(2), o.stride(1)
    else:
        raise ValueError(f"tensor_layout {tensor_layout} not supported")

    if attn_mask is not None:
        stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask = attn_mask.stride(0), attn_mask.stride(1), attn_mask.stride(2), attn_mask.stride(3)
    else:
        stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask = 0, 0, 0, 0

    HEAD_DIM_K = head_dim
    num_kv_groups = h_qo // h_kv

    if return_lse:
        lse = torch.empty([b, h_qo, qo_len], dtype=torch.float32, device=q.device)
    else:
        lse = torch.empty([0], dtype=torch.float32, device='cpu')

    def grid(meta):
        return (triton.cdiv(qo_len, meta["BLOCK_M"]), h_qo, b)
    # Unroll only short KV sequences; long sequences use the equivalent loop.
    static_kv = kv_len <= 256
    launch_options = {}
    if maxnreg is not None and maxnreg <= 0:
        raise ValueError("maxnreg must be positive")

    _attn_fwd[grid](
        q, k, v, q_scale, k_scale, o, attn_mask, lse,
        stride_bz_q, stride_h_q, stride_seq_q,
        stride_bz_k, stride_h_k, stride_seq_k,
        stride_bz_v, stride_h_v, stride_seq_v,
        stride_bz_o, stride_h_o, stride_seq_o,
        stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask,
        qo_len, kv_len,
        h_qo, num_kv_groups,
        HEAD_DIM=HEAD_DIM_K,
        STAGE=stage, RETURN_LSE=return_lse, STATIC_KV=static_kv,
        Q_SCALE_BLOCK=128, K_SCALE_BLOCK=64,
        **launch_options)

    return o, lse
