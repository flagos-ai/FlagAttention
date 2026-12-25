// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Pack one 4096-element strip using round-to-nearest-even.
#ifndef TILING_KEY_VAR
#define TILING_KEY_VAR 0
#endif
#include "kernel_operator.h"
using namespace AscendC;

template <class T, int R>
struct MemRef {
    T* allocated;
    T* aligned;
    int64_t offset;
    int64_t sizes[R];
    int64_t strides[R];
};

extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_sage_pack_i8(MemRef<__ubuf__ float, 2>* src, MemRef<__ubuf__ int8_t, 2>* dst,
                         MemRef<__ubuf__ uint8_t, 1>* workspace) {
    const uint64_t base = reinterpret_cast<uint64_t>(workspace->aligned + workspace->offset);
    LocalTensor<float> x(TPosition::VECCALC, reinterpret_cast<uint64_t>(src->aligned + src->offset), 4096);
    LocalTensor<int8_t> y(TPosition::VECCALC, reinterpret_cast<uint64_t>(dst->aligned + dst->offset), 4096);
    LocalTensor<int16_t> rounded(TPosition::VECCALC, base, 4096);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    ResetMask();
    Cast<int16_t, float, false>(rounded, x, RoundMode::CAST_RINT, 64, 64, {1, 1, 4, 8});
    PipeBarrier<PIPE_V>();

    // Identity dequantization writes the low and high 16 bytes of each
    // 32-byte output block. All integers are already in [-127, 127].
    SetDeqScale(1.0f, 0, true);
    CastDequant<int8_t, int16_t, false, false, false>(y, rounded, 128, 16, {1, 2, 8, 16});
    PipeBarrier<PIPE_V>();
    CastDequant<int8_t, int16_t, false, false, true>(y, rounded[16], 128, 16, {1, 2, 8, 16});
    PipeBarrier<PIPE_V>();
}
