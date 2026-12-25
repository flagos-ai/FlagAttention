# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused quantization of aligned FP16 Q and K blocks."""

import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
from triton.experimental.tle.raw import dialect

from . import include_dirs, source_key
from ..msa.index_topk import _bind_compilation_translation

_PACK_KEY = source_key("raw_quant_pack.cpp")


@dialect(
    name="cann",
    file="raw_quant_pack.cpp",
    extern_func_name="sage_pack_i8",
    pipeline={"core": "vector", "pipe": "PIPE_V"},
    includes=include_dirs(),
    extra_buffers=(tl.uint8, 8192),
)
def _pack_i8(*args):
    pass


@triton.jit
def _quant_blocks(
    X,
    Y,
    Scale,
    gain,
    count,
    BLOCK: tl.constexpr,
):
    for i in range(tl.program_id(0), count, tl.num_programs(0)):
        base = i.to(tl.int64) * BLOCK
        x = tl.load(X + base + tl.arange(0, BLOCK))
        # Divide the partial maxima as a vector to match torch_npu's FP32 rounding.
        peaks = tl.max(tl.reshape(tl.abs(x), (64, BLOCK // 64)), axis=1).to(tl.float32)
        scale = tl.max(tl.maximum(peaks * gain, 1.0e-8) / 127.0, axis=0)
        tl.store(Scale + i, scale)
        for j in range(BLOCK // 4096):
            data = tle.dsa.extract_slice(x, [j * 4096], [4096], [1])
            scaled = data.to(tl.float32) * gain / scale
            buf = tl.full((32, 128), 0, tl.int8)
            quant = tle_raw.call(_pack_i8, [tl.reshape(scaled, (32, 128)), buf], output_indices=[1])
            tl.store(Y + base + j * 4096 + tl.arange(0, 4096), tl.reshape(quant, (4096,)))


@triton.jit
def _quant_pair(
    Q,
    K,
    IQ,
    IK,
    SQ,
    SK,
    gain,
    q_count,
    k_count,
    RAW_KEY: tl.constexpr,
):
    _quant_blocks(Q, IQ, SQ, gain, q_count, 128 * 128)
    _quant_blocks(K, IK, SK, 1.0, k_count, 64 * 128)


_bind_compilation_translation(_quant_pair, "_quant_pair")


def quant_pair(q, k, gain, cores):
    qi = torch.empty_like(q, dtype=torch.int8)
    ki = torch.empty_like(k, dtype=torch.int8)
    qs = torch.empty((*q.shape[:2], q.shape[2] // 128), device=q.device, dtype=torch.float32)
    ks = torch.empty((*k.shape[:2], k.shape[2] // 64), device=k.device, dtype=torch.float32)
    grid = min(max(qs.numel(), ks.numel()), cores)
    _quant_pair[(grid,)](
        q,
        k,
        qi,
        ki,
        qs,
        ks,
        gain,
        qs.numel(),
        ks.numel(),
        _PACK_KEY,
        use_bytecode=False,
    )
    return qi, qs, ki, ks
