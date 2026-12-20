# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def _gfx936_round_probability_e4m3(p):
    # The scaled exponential lies in [0, 256]. E4M3 has three fraction bits,
    # with a minimum spacing of 2**-9 in the subnormal range.
    bits = p.to(tl.int32, bitcast=True)
    exponent = tl.maximum((bits & 0x7F800000) - (3 << 23), 118 << 23)
    step = exponent.to(tl.float32, bitcast=True)
    inverse_step = ((254 << 23) - exponent).to(tl.float32, bitcast=True)
    rounded = tl.inline_asm_elementwise(
        "v_rndne_f32 $0, $1",
        constraints="=v,v",
        args=[p * inverse_step],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return (rounded * step).to(tl.float16)


@triton.jit
def _gfx936_decode_e4m3(raw):
    # Reuse the E4M3 exponent/mantissa fields, then correct the exponent bias.
    # Convert the preliminary half to FP32 before scaling for subnormals.
    raw = raw.to(tl.uint16)
    mag = raw & 127
    half_bits = ((raw & 128) << 8) | (mag << 7)
    value = half_bits.to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where(mag == 127, float("nan"), value).to(tl.float16)
