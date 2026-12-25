# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_attn.hpc_ops_attention.prefill.attention_blocksparse_prefill_fp8 import (
    _check_inputs,
    _prepare_launch_context,
    _quant_type_value,
    attention_with_kvcache_blocksparse_prefill_fp8_triton,
)
from flag_attn.runtime import torch_device_fn


@triton.jit
def _round_probability_e4m3(p):
    # The scaled exponential lies in [0, 256]. E4M3 has three fraction bits,
    # with a minimum spacing of 2**-9 in the subnormal range.
    bits = p.to(tl.int32, bitcast=True)
    exponent = tl.maximum((bits & 0x7F800000) - (3 << 23), 118 << 23)
    step = exponent.to(tl.float32, bitcast=True)
    inverse_step = ((254 << 23) - exponent).to(tl.float32, bitcast=True)
    rounded = libdevice.rint(p * inverse_step)
    return (rounded * step).to(tl.float16)


@triton.jit
def _decode_e4m3(raw):
    # Reuse the E4M3 exponent/mantissa fields, then correct the exponent bias.
    # Convert the preliminary half to FP32 before scaling for subnormals.
    raw = raw.to(tl.uint16)
    mag = raw & 127
    half_bits = ((raw & 128) << 8) | (mag << 7)
    value = half_bits.to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where(mag == 127, float("nan"), value).to(tl.float16)


@triton.jit
def _single_tile_fp8(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CU,
    IDS,
    LENS,
    MASK,
    OUT,
    H,
    QH,
    QP,
    KP,
    KT,
    KH,
    VP,
    VT,
    VH,
    QSP,
    IDP,
    MB,
    MH,
    PAGE: tl.constexpr,
    TOKEN: tl.constexpr,
    MASKED: tl.constexpr,
    ROWS: tl.constexpr,
):
    head = tl.program_id(1)
    b = tl.program_id(2)
    kvh = head // (QH // H)
    start = tl.load(CU + b)
    qlen = tl.load(CU + b + 1) - start
    kv = tl.load(LENS + b)
    m = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    d = tl.arange(0, 128)
    q = _decode_e4m3(tl.load(Q + (start + m[:, None]) * QP + head * 128 + d[None, :], m[:, None] < qlen, 0))
    qs = tl.load(QS + (b * QH + head) * QSP + m, m < qlen, 0.0)
    result = tl.zeros((ROWS, 128), tl.float32)
    den = tl.zeros((ROWS,), tl.float32)
    # A single KV tile has just one mask bit for the entire query block.
    active = tl.program_id(0) * ROWS < qlen
    if MASKED:
        active = active & (tl.load(MASK + b * MB + head * MH) != 0)
    for tile in tl.range(0, tl.where(active, tl.cdiv(kv, 128), 0), num_stages=2):
        n = tile * 128 + tl.arange(0, 128)
        page = tl.load(IDS + b * IDP + n // PAGE, n < kv, 0)
        pos = n % PAGE
        k = _decode_e4m3(
            tl.load(K + page[:, None] * KP + pos[:, None] * KT + kvh * KH + d[None, :], n[:, None] < kv, 0)
        )
        if TOKEN:
            ks = tl.load(KS + ((page * (PAGE // 32) + pos // 32) * H + kvh) * 32 + pos % 32, n < kv, 0.0)
            scale = qs[:, None] * ks[None, :]
        else:
            scale = qs[:, None] * tl.load(KS)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale * 0.12751743082459868
        ok = (n[None, :] <= kv - qlen + m[:, None]) & (n[None, :] < kv)
        if tile * 128 + 127 > kv - qlen + tl.program_id(0) * ROWS:
            score = tl.where(ok, score, -float("inf"))
        p = tl.exp2(score - tl.max(score, axis=1)[:, None])
        den += tl.sum(p, axis=1)
        v = _decode_e4m3(
            tl.load(V + page[:, None] * VP + pos[:, None] * VT + kvh * VH + d[None, :], n[:, None] < kv, 0)
        )
        result = tl.dot(_round_probability_e4m3(p * 256.0), v, result, out_dtype=tl.float32)
    # A fully masked row retains the original 0/0 result.
    vs = tl.load(VS + kvh) if TOKEN else tl.load(VS)
    result = result * (vs / 256.0) / den[:, None]
    tl.store(OUT + ((start + m[:, None]) * QH + head) * 128 + d[None, :], result, m[:, None] < qlen)


@triton.jit
def _pack_qkv(
    Q,
    PQ,
    CU,
    HQ,
    QT,
    QH,
    PAD,
    K,
    V,
    KS,
    IDX,
    LENS,
    PK,
    PV,
    PS,
    N,
    H,
    IDB,
    IDP,
    KP,
    KT,
    KH,
    VP,
    VT,
    VH,
    SP,
    SG,
    SH,
    ST,
    PAGE: tl.constexpr,
    TOKEN: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    kv_tiles = H * (N // 32)
    if pid >= kv_tiles:
        h = (pid - kv_tiles) // (PAD // 32)
        block = (pid - kv_tiles) % (PAD // 32)
        start = tl.load(CU + b)
        length = tl.load(CU + b + 1) - start
        row = block * 32 + tl.arange(0, 32)
        d = tl.arange(0, 128)
        q = _decode_e4m3(
            tl.load(Q + (start + row[:, None]) * QT + h * QH + d[None, :], row[:, None] < length, 0)
        )
        dst = ((b * HQ + h) * PAD + block * 32) * 128 + tl.arange(0, 4096)
        tl.store(PQ + dst, tl.trans(q.reshape(2, 16, 4, 4, 8), 0, 2, 3, 1, 4).reshape(4096))

        return
    tile = pid % (N // 32)
    h = pid // (N // 32)
    start = tile * 32
    n = tl.load(LENS + b)
    pos = start + tl.arange(0, 32)
    d = tl.arange(0, 128)
    page = tl.load(IDX + b * IDB + (start // PAGE) * IDP, start < n, 0).to(tl.int64)
    r = pos % PAGE
    k = _decode_e4m3(tl.load(K + page * KP + r[:, None] * KT + h * KH + d[None, :], pos[:, None] < n, 0))
    v = _decode_e4m3(tl.load(V + page * VP + r[:, None] * VT + h * VH + d[None, :], pos[:, None] < n, 0))
    base = (b * H + h) * N
    # Store K and V in the two operand orders consumed by the wave.
    dst = (base + start) * 128 + tl.arange(0, 4096)
    tl.store(PK + dst, tl.trans(k.reshape(2, 16, 4, 4, 8), 0, 2, 3, 1, 4).reshape(4096))
    tl.store(PV + dst, tl.trans(v.reshape(2, 4, 4, 4, 4, 2, 4), 0, 3, 2, 6, 4, 5, 1).reshape(4096))
    if TOKEN:
        scale = tl.load(KS + page * SP + (r // 32) * SG + h * SH + (r % 32) * ST, pos < n, 0.0)
        tl.store(PS + base + pos, tl.trans(scale.reshape(2, 4, 4), 0, 2, 1).reshape(32))


@triton.constexpr_function
def _wave_block(token):
    lines = []
    emit = lines.append

    def v(i, n=4):
        return f"v[{i}:{i+n-1}]"

    def desc(base, arg):
        emit(f"s_mov_b64 s[{base}:{base+1}], ${arg}")
        emit(f"s_mov_b32 s{base+2}, 0x7ffffffe")
        emit(f"s_mov_b32 s{base+3}, 0x27000")

    def load_k(j):
        dst = 164 + 16 * (j % 2)
        emit(f"s_mov_b32 s24, {j*4096}")
        for u in range(4):
            emit(f"buffer_load_dwordx4 {v(dst+u*4)}, $138, s[16:19], s24 offen offset:{u*1024}")
        if token:
            emit(f"buffer_load_dwordx4 {v(196+j%2*4)}, $139, s[28:31], 0 offen offset:{j*64}")

    def load_v(j):
        dst = (68, 84, 164, 180)[j % 4]
        emit(f"s_mov_b32 s24, {j*4096}")
        for u in range(4):
            emit(f"buffer_load_dwordx4 {v(dst+u*4)}, $138, s[20:23], s24 offen offset:{u*1024}")

    def cross(src):
        for j in range(3):
            emit(f"ds_bpermute_b32 v{204+j}, ${140+j}, v{src}")
        emit("s_waitcnt lgkmcnt(0)")

    # Four lanes share a row. Alternate K loads while issuing the QK products.
    desc(16, 136)
    desc(20, 137)
    if token:
        desc(28, 143)
    desc(32, 144)
    for i in range(2):
        emit(f"s_mov_b32 s25, {4096*i}")
        for j in range(4):
            emit(f"buffer_load_dwordx4 {v(68+i*16+j*4)}, $138, s[32:35], s25 offen offset:{j*1024}")
    load_k(0)
    load_k(1)
    for z in range(4):
        emit(f"v_mov_b32 v{216+z}, 0")
    for j in range(8):
        emit(f"s_waitcnt vmcnt({(5 if token else 4) if j<7 else 0})")
        for k in range(8):
            for i in range(2):
                dst = v(100 + i * 32 + j * 4)
                a = v(68 + i * 16 + k * 2, 2)
                b = v(164 + (j % 2) * 16 + k * 2, 2)
                emit(f"v_mmac_f32_16x16x16_f16 {dst}, {a}, {b}, {dst if k else v(216)}")
        # Keep the two FP32 scaling steps separate on targets without packed ALU ops.
        for i in range(2):
            base = 100 + i * 32 + j * 4
            if token:
                for r in range(4):
                    emit(f"v_mul_f32 v{204+r}, ${145+i}, v{196+j%2*4+r}")
            for r in range(4):
                scale = f"v{204+r}" if token else f"${145+i}"
                emit(f"v_mul_f32 v{base+r}, v{base+r}, {scale}")
            for r in range(4):
                emit(f"v_mul_f32 v{base+r}, v{base+r}, v220")
        if j < 6:
            load_k(j + 2)
    # Reuse Q and K registers for V after the last dot product.
    load_v(0)
    load_v(1)
    load_v(2)
    emit("v_readfirstlane_b32 s24, $148")
    emit("s_cmp_ge_i32 s24, 127")
    emit("s_cbranch_scc1 1f")
    emit("v_mov_b32 v211, 0xff800000")
    for i in range(2):
        for r in range(32):
            dst = 100 + 32 * i + r
            emit(f"v_cmp_le_i32 vcc, {4*r-i*16}, $147")
            emit(f"v_cndmask_b32 v{dst}, v211, v{dst}, vcc")
    emit("1:")
    # Round 256 * P to E4M3 by adding and subtracting a power of two.
    emit("v_mov_b32 v212, 0x3c800000")
    emit("v_mov_b32 v213, 0x7f800000")
    emit("v_mov_b32 v214, 0x0a000000")
    emit("v_mov_b32 v215, 0x43800000")
    for i in range(2):
        b = 100 + 32 * i
        for j in range(11):
            a = b + 3 * j
            emit(f"v_max3_f32 v{180+j}, v{a}, v{a+1}, v{a+2 if j<10 else 64+i}")
        for j in range(3):
            a = 180 + 3 * j
            emit(f"v_max3_f32 v{192+j}, v{a}, v{a+1}, v{a+2}")
        emit("v_max3_f32 v195, v189, v190, v192")
        emit("v_max3_f32 v195, v193, v194, v195")
        cross(195)
        emit("v_max3_f32 v204, v204, v205, v206")
        emit("v_max_f32 v195, v195, v204")
        emit(f"v_sub_f32 v207, v{64+i}, v195")
        emit("v_exp_f32 v207, v207")
        emit(f"v_mov_b32 v{64+i}, v195")
        emit("v_sub_f32 v208, 0, v195")
        for j in range(32):
            emit(f"v_add_f32 v{b+j}, v{b+j}, v208")
            emit(f"v_mul_f32 v{i*32+j}, v{i*32+j}, v207")
        for j in range(32):
            emit(f"v_exp_f32 v{b+j}, v{b+j}")
        for width in [16, 8, 4, 2]:
            src = b if width == 16 else 180
            for j in range(width):
                emit(f"v_add_f32 v{180+j}, v{src+j}, v{src+width+j}")
        emit("v_add_f32 v180, v180, v181")
        cross(180)
        for j in range(3):
            emit(f"v_add_f32 v180, v180, v{204+j}")
        emit(f"v_fma_f32 v{66+i}, v{66+i}, v207, v180")
        for group in (0, 16):
            for op in range(6):
                for j in range(16):
                    x = f"v{b+j+group}"
                    y = f"v{180+j}"
                    emit(
                        (
                            f"v_mul_f32 {x}, v215, {x}",
                            f"v_and_b32 {y}, v213, {x}",
                            f"v_max_u32 {y}, v212, {y}",
                            f"v_add_u32 {y}, v214, {y}",
                            f"v_add_f32 {x}, {x}, {y}",
                            f"v_sub_f32 {x}, {x}, {y}",
                        )[op]
                    )
        for j in range(16):
            emit(f"v_cvt_pkrtz_f16_f32 v{b+j}, v{b+2*j}, v{b+2*j+1}")
    load_v(3)
    for j in range(8):
        emit(f"s_waitcnt vmcnt({min(12,4*(7-j))})")
        for i in range(2):
            for z in range(4):
                for h in range(2):
                    dst = v(i * 32 + 8 * z + 4 * h)
                    emit(
                        f"v_mmac_f32_16x16x16_f16 {dst}, {v(100+i*32+j*2,2)}, {v((68,84,164,180)[j%4]+4*z+2*h,2)}, {dst}"
                    )
        if j < 4:
            load_v(j + 4)
    # log2(e) / sqrt(128), rounded to FP32.
    return "v_mov_b32 v220, 0x3e0293ee\n" + "\n".join(lines)


@triton.constexpr_function
def _asm_constraints():
    return ",".join(
        [f"=&{{v{i}}}" for i in range(68)]
        + [str(i) for i in range(68)]
        + ["s", "s", "v", "v", "v", "v", "v", "s", "s", "v", "v", "v", "v"]
        + [f"~{{v{i}}}" for i in range(68, 221)]
        + [f"~{{s{i}}}" for i in range(16, 36)]
        + ["~{vcc}", "~{scc}", "~{memory}"]
    )


@triton.jit
def _attention_wave(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CU,
    LENS,
    MASK,
    OUT,
    N,
    H,
    HQ,
    KBLKS,
    SQB,
    SQH,
    SQT,
    PAD,
    MB,
    MH,
    MM,
    TOKEN: tl.constexpr,
    MASKED: tl.constexpr,
):
    b = tl.program_id(2)
    head = tl.program_id(1)
    h = head // (HQ // H)
    start = tl.load(CU + b)
    qlen = tl.load(CU + b + 1) - start
    kv = tl.load(LENS + b)
    first = tl.program_id(0) * 32
    if first >= qlen:
        return
    lane = tl.arange(0, 64)
    m = first + lane % 16
    qs0 = tl.load(QS + b * SQB + head * SQH + m * SQT, m < qlen, 0.0)
    qs1 = tl.load(QS + b * SQB + head * SQH + (m + 16) * SQT, m + 16 < qlen, 0.0)
    if not TOKEN:
        qs0 = qs0 * tl.load(KS)
        qs1 = qs1 * tl.load(KS)
    zero = tl.full((64,), 0.0, tl.float32)
    inf = tl.full((64,), -float("inf"), tl.float32)
    y = (zero,) * 64 + (inf, inf, zero, zero)
    base = (b * H + h) * N
    qptr = Q + ((b * HQ + head) * PAD + first) * 128
    stop = tl.minimum(tl.cdiv(kv - qlen + tl.minimum(first + 32, qlen), 128), N // 128)
    # A short sparse mask still admits the first tile beyond its last column.
    for tile in tl.range(0, stop, num_stages=1):
        active = True
        if MASKED:
            active = (tile == KBLKS) | (
                tl.load(MASK + b * MB + head * MH + first // 128 * MM + tile, tile < KBLKS, 0) != 0
            )
        if active:
            off = base + tile * 128
            delta = kv - qlen + first - tile * 128
            sk = KS + off if TOKEN else KS
            y = tl.inline_asm_elementwise(
                _wave_block(TOKEN),
                constraints=_asm_constraints(),
                args=y
                + (
                    (K + off * 128).to(tl.int64),
                    (V + off * 128).to(tl.int64),
                    lane * 16,
                    lane // 16 * 16,
                    (lane ^ 16) * 4,
                    (lane ^ 32) * 4,
                    (lane ^ 48) * 4,
                    sk.to(tl.int64),
                    qptr.to(tl.int64),
                    qs0,
                    qs1,
                    delta + lane % 16 - lane // 16,
                    delta + lane * 0,
                ),
                dtype=(tl.float32,) * 68,
                is_pure=False,
                pack=1,
            )
    scale = tl.load(VS + h) if TOKEN else tl.load(VS)
    for z in tl.static_range(8):
        row = m + (z // 4) * 16
        fac = scale / 256.0
        den = y[66 + z // 4]
        a = tl.join(
            tl.join(
                tl.join(y[8 * z] * fac / den, y[8 * z + 4] * fac / den),
                tl.join(y[8 * z + 2] * fac / den, y[8 * z + 6] * fac / den),
            ),
            tl.join(
                tl.join(y[8 * z + 1] * fac / den, y[8 * z + 5] * fac / den),
                tl.join(y[8 * z + 3] * fac / den, y[8 * z + 7] * fac / den),
            ),
        ).reshape(64, 8)
        ptr = OUT + ((start + row) * HQ + head) * 128 + (lane // 16) * 8 + (z % 4) * 32
        tl.store(ptr[:, None] + tl.arange(0, 8)[None, :], a.to(tl.bfloat16), row[:, None] < qlen)


def attention_prefill_hygon(
    q,
    kcache,
    vcache,
    qscale,
    kscale,
    vscale,
    cu_seqlens_q,
    block_ids,
    seqlens_kvcache,
    max_seqlens_q,
    quant_type=1,
    block_mask=None,
    output=None,
    *,
    sparsity_bucket=None,
):
    qt = _quant_type_value(quant_type)
    _check_inputs(
        q,
        kcache,
        vcache,
        qscale,
        kscale,
        vscale,
        cu_seqlens_q,
        block_ids,
        seqlens_kvcache,
        max_seqlens_q,
        qt,
        block_mask,
        output,
    )
    ctx = _prepare_launch_context(
        q, kcache, kscale, block_ids, max_seqlens_q, qt, block_mask, output, sparsity_bucket
    )
    b, h, hq = ctx.num_batch, ctx.num_head_kv, ctx.num_head_q
    n = triton.cdiv(ctx.max_kv_tokens, 128) * 128
    pad = triton.cdiv(max_seqlens_q, 32) * 32
    kv = b * h * n
    elements = (2 * kv + b * hq * pad) * 128
    single = n == 128 and pad <= 128
    if (
        q.is_contiguous()
        and kcache.stride(-1) == 1
        and vcache.stride(-1) == 1
        and qscale.is_contiguous()
        and vscale.is_contiguous()
        and cu_seqlens_q.is_contiguous()
        and seqlens_kvcache.is_contiguous()
        and block_ids.stride(1) == 1
        and (
            qt == 1
            or (
                ctx.kscale.dtype == torch.float32
                and ctx.kscale.is_contiguous()
                and ctx.kscale.shape == (kcache.shape[0], ctx.page_size // 32, h, 32)
            )
        )
        and b <= 65535
        and 0 < hq <= 65535
        and elements <= 128 * 1024**2
        # The multi-tile kernel distributes each row across four lanes of one 64-lane wave.
        and (single or getattr(torch.cuda.get_device_properties(q.device), "warp_size", None) == 64)
        and (
            not single
            or (
                kcache.shape[0] * max(kcache.stride(0), vcache.stride(0)) < 2**31
                and kcache.numel() < 2**31
                and vcache.numel() < 2**31
            )
        )
    ):
        with torch_device_fn.device(q.device):
            if single:
                rows = 64
                _single_tile_fp8[(triton.cdiv(max_seqlens_q, rows), q.shape[1], ctx.num_batch)](
                    q.view(torch.uint8),
                    kcache.view(torch.uint8),
                    vcache.view(torch.uint8),
                    qscale,
                    ctx.kscale,
                    vscale,
                    cu_seqlens_q,
                    block_ids,
                    seqlens_kvcache,
                    ctx.mask_arg,
                    ctx.output,
                    ctx.num_head_kv,
                    ctx.num_head_q,
                    q.stride(0),
                    *kcache.stride()[:3],
                    *vcache.stride()[:3],
                    qscale.stride(1),
                    block_ids.stride(0),
                    *ctx.mask_strides[:2],
                    ctx.page_size,
                    qt == 0,
                    ctx.has_mask,
                    rows,
                    num_warps=8,
                    num_stages=3,
                )
                return ctx.output
            # The temporary layout is private to this invocation.
            buf = torch.empty(elements, device=q.device, dtype=torch.float16)
            pk, pv, pq = buf[: kv * 128], buf[kv * 128 : 2 * kv * 128], buf[2 * kv * 128 :]
            ps = torch.empty((b, h, n), device=q.device, dtype=torch.float32) if qt == 0 else ctx.kscale
            st = ctx.kscale.stride() if qt == 0 else (0,) * 4
            _pack_qkv[((n * h + pad * hq) // 32, b)](
                q.view(torch.uint8),
                pq,
                cu_seqlens_q,
                hq,
                *q.stride()[:2],
                pad,
                kcache.view(torch.uint8),
                vcache.view(torch.uint8),
                ctx.kscale,
                block_ids,
                seqlens_kvcache,
                pk,
                pv,
                ps,
                n,
                h,
                *block_ids.stride(),
                *kcache.stride()[:3],
                *vcache.stride()[:3],
                *st,
                ctx.page_size,
                qt == 0,
                num_warps=4,
                num_stages=1,
            )
            _attention_wave[(pad // 32, hq, b)](
                pq,
                pk,
                pv,
                qscale,
                ps,
                vscale,
                cu_seqlens_q,
                seqlens_kvcache,
                ctx.mask_arg,
                ctx.output,
                n,
                h,
                hq,
                ctx.num_mask_kv_tiles,
                *qscale.stride(),
                pad,
                *ctx.mask_strides[:3],
                qt == 0,
                ctx.has_mask,
                num_warps=1,
                num_stages=1,
            )
            return ctx.output
    return attention_with_kvcache_blocksparse_prefill_fp8_triton(
        q,
        kcache,
        vcache,
        qscale,
        kscale,
        vscale,
        cu_seqlens_q,
        block_ids,
        seqlens_kvcache,
        max_seqlens_q,
        quant_type,
        block_mask,
        ctx.output,
        sparsity_bucket=sparsity_bucket,
        _block_m=64,
        _decode_fp8=_decode_e4m3,
        _round_fp8=_round_probability_e4m3,
    )
