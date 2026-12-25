// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// One Vector subblock handles 128 queries x 1024 keys. QK stays INT32 in GM.
// Each strip is consumed as FP32 and only the weights for PV become FP16.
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

using State = MemRef<__ubuf__ float, 2>;
using Factors = MemRef<__ubuf__ float, 1>;
using Workspace = MemRef<__ubuf__ uint8_t, 1>;

// 8 rows of 1024 -> 8 rows of 128 -> 8 rows of 16 -> 8 rows of 8 -> 8.
// Keep the last eight scalars contiguous when validating a whole panel.
template <bool Peak>
__aicore__ __attribute__((always_inline)) void ReduceRows(
    LocalTensor<float> dst, LocalTensor<float> x, LocalTensor<float> tmp) {
    auto partial = tmp[1088];
    auto pairs = tmp[1296];
    if constexpr (Peak) {
        BlockReduceMax<float, false>(tmp, x, 128, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        BlockReduceMax<float, false>(partial, tmp, 16, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Max<float, false>(pairs, partial, partial[8], 64, 1, {1, 2, 2, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        BlockReduceMax<float, false>(dst, pairs, 1, 64, 1, 1, 8);
    } else {
        BlockReduceSum<float, false>(tmp, x, 128, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float, false>(partial, tmp, 16, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Add<float, false>(pairs, partial, partial[8], 64, 1, {1, 2, 2, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float, false>(dst, pairs, 1, 64, 1, 1, 8);
    }
}

template <bool Update>
__aicore__ __attribute__((always_inline)) bool CommitFixed(
    LocalTensor<float> m, LocalTensor<float> l, LocalTensor<float> a, LocalTensor<float> tmp) {
    auto sums = tmp[1456];
    auto high = tmp[1632];
    auto low = tmp[1648];
    auto old = tmp[1664];
    auto partial = tmp[1088];
    PipeBarrier<PIPE_V>();
    WholeReduceMax<float, false>(high, sums, 64, 2, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMin<float, false>(low, sums, 64, 2, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    if constexpr (Update) {
        Abs(tmp, m, 1024);
        PipeBarrier<PIPE_V>();
        BlockReduceMax<float, false>(partial, tmp, 16, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceMax<float, false>(old, partial, 64, 2, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID6);
    WaitFlag<HardEvent::V_S>(EVENT_ID6);

    // All rows must still use zero as their reference for the unshifted sum.
    // exp(11.05) > 60000, so even a single capped logit forces a replay.
    // At sum >= 256, flushing every subnormal FP16 weight could discard
    // at most 1024 * 2^-14 / 256 = 2^-12 of a row's probability mass.
    const bool safe = low.GetValue(0) >= 256.0f && low.GetValue(1) >= 256.0f &&
                      high.GetValue(0) <= 60000.0f && high.GetValue(1) <= 60000.0f;
    if (!safe) return false;
    if constexpr (Update) {
        if (old.GetValue(0) != 0.0f || old.GetValue(1) != 0.0f) return false;
        Brcb(tmp, sums, 16, {1, 8});
        PipeBarrier<PIPE_V>();
        Add<float, false>(l, l, tmp, 64, 16, {1, 1, 1, 8, 8, 8});
    } else {
        Brcb(l, sums, 16, {1, 8});
        Duplicate(m, 0.0f, 1024);
    }
    Duplicate(a, 1.0f, 1024);
    PipeBarrier<PIPE_ALL>();
    return true;
}

template <bool Update, bool Shift>
__aicore__ __attribute__((always_inline)) bool Panel(
    uint64_t scores, uint64_t probabilities, Factors* factors, State* maximum,
    State* total, State* alpha, Workspace* workspace) {
    PipeBarrier<PIPE_ALL>();
    const uint64_t base = reinterpret_cast<uint64_t>(workspace->aligned + workspace->offset);
    // Disjoint windows in the 96 KiB scratch. Stagger the vector banks.
    LocalTensor<int32_t> input(TPosition::VECCALC, base, 8192);
    LocalTensor<float> tmp(TPosition::VECCALC, base + 33024, 2048);
    LocalTensor<half> packed(TPosition::VECCALC, base + 49024, 8192);
    LocalTensor<float> scaled(TPosition::VECCALC, base + 65408, 8192);
    LocalTensor<float> m(TPosition::VECCALC, reinterpret_cast<uint64_t>(maximum->aligned + maximum->offset), 1024);
    LocalTensor<float> l(TPosition::VECCALC, reinterpret_cast<uint64_t>(total->aligned + total->offset), 1024);
    LocalTensor<float> a(TPosition::VECCALC, reinterpret_cast<uint64_t>(alpha->aligned + alpha->offset), 1024);
    LocalTensor<float> scales(TPosition::VECCALC, reinterpret_cast<uint64_t>(factors->aligned + factors->offset), 1024);
    GlobalTensor<int32_t> sg;
    GlobalTensor<half> pg;
    sg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scores), 128 * 1024);
    pg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(probabilities), 128 * 1024);
    if constexpr (Update && !Shift) {
        // Reject early when the preceding panel already needed a nonzero shift.
        if (m.GetValue(0) != 0.0f) return false;
    }
    SetMaskNorm();
    ResetMask();

    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    for (int chunk = 0; chunk < 16; ++chunk) {
        if (chunk) WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
        DataCopy(input, sg[chunk * 8192], 8192);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        Cast<float, int32_t, false>(scaled, input, RoundMode::CAST_RINT, 64, 128, {1, 1, 8, 8});
        if (chunk < 15) SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int row = 0; row < 8; ++row) {
            Mul<float, false>(scaled[row * 1024], scaled[row * 1024], scales, 64, 16, {1, 1, 1, 8, 8, 8});
        }
        PipeBarrier<PIPE_V>();

        auto mc = m[chunk * 64];
        auto lc = l[chunk * 64];
        auto ac = a[chunk * 64];
        auto rows = tmp[1392];
        if constexpr (Shift) {
            // Conventional online softmax, including transitions from fixed origins.
            ReduceRows<true>(rows, scaled, tmp);
            PipeBarrier<PIPE_V>();
            if constexpr (Update) {
                auto peak = tmp[1536];
                Brcb(peak, rows, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                Max<float, false>(peak, peak, mc, 64, 1, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Sub<float, false>(ac, mc, peak, 64, 1, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Exp<float, false>(ac, ac, 64, 1, {1, 1, 8, 8});
                Copy<float, false>(mc, peak, 64, 1, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                Mul<float, false>(lc, lc, ac, 64, 1, {1, 1, 1, 8, 8, 8});
            } else {
                Brcb(mc, rows, 1, {1, 8});
                Duplicate(ac, 0.0f, 64);
                PipeBarrier<PIPE_V>();
            }
            #pragma unroll
            for (int row = 0; row < 8; ++row) {
                Sub<float, false>(scaled[row * 1024], scaled[row * 1024], mc[row * 8], 64, 16, {1, 1, 0, 8, 8, 0});
            }
        } else {
            Mins<float, false>(scaled, scaled, 11.05f, 64, 128, {1, 1, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        Exp<float, false>(scaled, scaled, 64, 128, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        Cast<half, float, false>(packed, scaled, RoundMode::CAST_ROUND, 64, 128, {1, 1, 4, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(pg[chunk * 8192], packed, 8192);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        if constexpr (Shift) {
            ReduceRows<false>(rows, scaled, tmp);
            PipeBarrier<PIPE_V>();
            if constexpr (Update) {
                auto sum = tmp[1664];
                Brcb(sum, rows, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                Add<float, false>(lc, lc, sum, 64, 1, {1, 1, 1, 8, 8, 8});
            } else {
                Brcb(lc, rows, 1, {1, 8});
            }
            PipeBarrier<PIPE_V>();
        } else {
            ReduceRows<false>(tmp[1456 + chunk * 8], scaled, tmp);
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    if constexpr (!Shift) return CommitFixed<Update>(m, l, a, tmp);
    PipeBarrier<PIPE_ALL>();
    return true;
}

// A rejected attempt has neither changed m/l/alpha nor notified Cube.
// Overwrite all provisional weights before releasing this slot to PV.
#define SAGE_ENTRY(NAME, UPDATE) \
extern "C" __aicore__ __attribute__((always_inline)) void \
_mlir_ciface_##NAME(uint64_t s, uint64_t p, Factors* scale, State* m, State* l, State* a, Workspace* work) { \
    if (!Panel<UPDATE, false>(s, p, scale, m, l, a, work)) { \
        Panel<UPDATE, true>(s, p, scale, m, l, a, work); \
    } \
}
SAGE_ENTRY(sage_pair_first, false)
SAGE_ENTRY(sage_pair_update, true)
