// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;

template <typename T, int Dim> struct memref_t {
    T *allocated;
    T *aligned;
    int64_t offset;
    int64_t sizes[Dim];
    int64_t strides[Dim];
};
#ifndef HD
#define HD 7168
#endif
#ifndef BC
#define BC 128
#endif
#ifndef BR
#define BR 64
#endif
#ifdef INPUT_HALF
using InputType = half;
#else
using InputType = bfloat16_t;
#endif
template <typename T>
__aicore__ __attribute__((always_inline)) LocalTensor<T> local_at(
    __ubuf__ int32_t *scratch, uint32_t offset, uint32_t count) {
    TBuffAddr addr{};
    addr.bufferAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(scratch)) + offset;
    addr.dataLen = count * sizeof(T);
    addr.logicPos = static_cast<uint8_t>(TPosition::VECCALC);
    LocalTensor<T> tensor;
    tensor.SetAddr(addr);
    return tensor;
}
__aicore__ __attribute__((always_inline)) void native_attnres_score_impl(
    GM_ADDR query, GM_ADDR weight, GM_ADDR pointers, GM_ADDR logits,
    int N, int L, float eps, int block_id, int grid_size,
    __ubuf__ int32_t *scratch0, __ubuf__ int32_t *scratch1) {
    if(N%BR) return;
    constexpr int PARTS=BC/64;
    constexpr int PAD=PARTS<8?8:PARTS;
    constexpr int RESULT_STEP=PAD/PARTS;
    BinaryRepeatParams broadcast;
    broadcast.dstBlkStride=1;broadcast.src0BlkStride=1;broadcast.src1BlkStride=1;
    broadcast.dstRepStride=BC/8;broadcast.src0RepStride=BC/8;broadcast.src1RepStride=0;
    constexpr uint32_t tile_bytes = BR * BC * sizeof(float);
    constexpr uint32_t input_bytes = BR * BC * sizeof(InputType);
    constexpr uint32_t output_bytes = BR * sizeof(float);
    constexpr uint32_t query_bytes = HD * sizeof(float);
    constexpr uint32_t scratch_bytes = BR * PAD * sizeof(float);
    constexpr uint32_t sums_bytes = 2 * BR * sizeof(float);
    auto raw = local_at<InputType>(scratch0, 0, tile_bytes / sizeof(InputType));
    auto product = local_at<float>(scratch0, 0, BR * BC);
    auto values = local_at<float>(scratch0, tile_bytes, BR * BC);
    auto square = local_at<float>(scratch0, 2 * tile_bytes, BR * BC);
    auto dot = local_at<float>(scratch0, 3 * tile_bytes, BR * BC);
    auto input0 = local_at<InputType>(scratch1, 0, BR * BC);
    auto result = local_at<float>(scratch1, input_bytes, BR);
    auto qw = local_at<float>(scratch1, input_bytes + output_bytes, HD);
    auto scratch = local_at<float>(scratch1, input_bytes + output_bytes + query_bytes, BR * PAD);
    auto sums = local_at<float>(scratch1, input_bytes + output_bytes + query_bytes + scratch_bytes, 2 * BR);
    auto input1 = local_at<InputType>(scratch1,
        input_bytes + output_bytes + query_bytes + scratch_bytes + sums_bytes, BR * BC);
    auto variance_bits = local_at<uint32_t>(scratch1, input_bytes + output_bytes + query_bytes, BR * PAD);
    GlobalTensor<InputType> q,w,residual;GlobalTensor<uint64_t> table;GlobalTensor<float> out;
    q.SetGlobalBuffer((__gm__ InputType*)query);w.SetGlobalBuffer((__gm__ InputType*)weight);
    table.SetGlobalBuffer((__gm__ uint64_t*)pointers);out.SetGlobalBuffer((__gm__ float*)logits);
    // Query/weight are reused across every row assigned to this physical core.
    // Reuse the existing product buffer to stage both vectors in one DMA
    // each. No extra UB allocation or per-column pipeline drain is needed.
    static_assert(2 * HD * sizeof(InputType) <= BR * BC * sizeof(float));
    static_assert(HD <= BR * BC);
    DataCopy(raw,q,HD);DataCopy(raw[HD],w,HD);PipeBarrier<PIPE_ALL>();
    Cast(qw,raw,RoundMode::CAST_NONE,HD);
    Cast(values,raw[HD],RoundMode::CAST_NONE,HD);PipeBarrier<PIPE_V>();
    Mul(qw,qw,values,HD);PipeBarrier<PIPE_ALL>();
    int groups=(N+BR-1)/BR;
    for(int job=block_id;job<L*groups;job+=grid_size){
        int source=job/groups;int first=(job%groups)*BR;int rows=((N-first)<BR?(N-first):BR);
        residual.SetGlobalBuffer((__gm__ InputType*)table.GetValue(source));
        Duplicate(square,0.f,BR*BC);Duplicate(dot,0.f,BR*BC);
        DataCopyParams cp;cp.blockCount=BR;cp.blockLen=BC*sizeof(InputType)/32;
        cp.srcStride=(HD-BC)*sizeof(InputType)/32;cp.dstStride=0;
        DataCopy(input0,residual[first*HD],cp);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
        for(int col=0;col<HD;col+=BC){
            int tile=col/BC;
            int channel=tile%2;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(channel));
            if(col+BC<HD){
                int next_channel=1-channel;
                if(tile>0)
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(next_channel));
                auto next_input=next_channel?input1:input0;
                DataCopy(next_input,residual[first*HD+col+BC],cp);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(next_channel));
            }
            auto current_input=channel?input1:input0;
            Cast(values,current_input,RoundMode::CAST_NONE,BR*BC);PipeBarrier<PIPE_V>();
            Mul(product,values,values,BR*BC);PipeBarrier<PIPE_V>();
            Add(square,square,product,BR*BC);PipeBarrier<PIPE_V>();
            for(int lane=0;lane<BC;lane+=64)
                Mul(product[lane],values[lane],qw[col+lane],uint64_t(64),uint8_t(BR),broadcast);
            PipeBarrier<PIPE_V>();Add(dot,dot,product,BR*BC);
            PipeBarrier<PIPE_V>();
            if(col+2*BC<HD)
                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(channel));
        }
        PipeBarrier<PIPE_ALL>();
        Duplicate(sums,0.f,2*BR);PipeBarrier<PIPE_V>();
        // Reduce all rows together, keeping per-row partial sums contiguous.
        Duplicate(scratch,0.f,BR*PAD);PipeBarrier<PIPE_V>();
        WholeReduceSum(scratch,square,64,BR*BC/64,RESULT_STEP,1,8);PipeBarrier<PIPE_V>();
        WholeReduceSum(sums,scratch,PAD,BR,1,1,PAD/8);PipeBarrier<PIPE_V>();
        Duplicate(scratch,0.f,BR*PAD);PipeBarrier<PIPE_V>();
        WholeReduceSum(scratch,dot,64,BR*BC/64,RESULT_STEP,1,8);PipeBarrier<PIPE_V>();
        WholeReduceSum(sums[BR],scratch,PAD,BR,1,1,PAD/8);PipeBarrier<PIPE_V>();
        Muls(sums,sums,1.f/HD,BR);PipeBarrier<PIPE_V>();
        Adds(sums,sums,eps,BR);PipeBarrier<PIPE_V>();
        Muls(scratch,sums,1.f,BR);PipeBarrier<PIPE_V>();
        Rsqrt(sums,sums,BR);PipeBarrier<PIPE_V>();
        for(int refine=0;refine<2;++refine){
            Mul(scratch[BR],scratch,sums,BR);PipeBarrier<PIPE_V>();
            Mul(scratch[BR],scratch[BR],sums,BR);PipeBarrier<PIPE_V>();
            Muls(scratch[BR],scratch[BR],-0.5f,BR);PipeBarrier<PIPE_V>();
            Adds(scratch[BR],scratch[BR],1.5f,BR);PipeBarrier<PIPE_V>();
            Mul(sums,sums,scratch[BR],BR);PipeBarrier<PIPE_V>();
        }
        // Refine finite variances while retaining rsqrt(+inf) == 0.
        WholeReduceMax(scratch[2*BR],scratch,BR,1,1,1,8);PipeBarrier<PIPE_ALL>();
        if((variance_bits.GetValue(2*BR)&0x7f800000u)==0x7f800000u){
            for(int row=0;row<BR;++row)
                if(variance_bits.GetValue(row)==0x7f800000u) sums.SetValue(row,0.f);
            PipeBarrier<PIPE_ALL>();
        }
        Mul(result,sums[BR],sums,BR);PipeBarrier<PIPE_ALL>();
        DataCopy(out[source*N+first],result,BR);PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __aicore__ __attribute__((always_inline)) void _mlir_ciface_native_attnres_score(
    uint64_t query, uint64_t weight, uint64_t pointers, uint64_t logits,
    int64_t N, int64_t L, float eps, int64_t block_id, int64_t grid_size,
    memref_t<__ubuf__ int32_t, 1> *scratch0,
    memref_t<__ubuf__ int32_t, 1> *scratch1) {
    native_attnres_score_impl(
        (GM_ADDR)query, (GM_ADDR)weight, (GM_ADDR)pointers, (GM_ADDR)logits,
        (int)N, (int)L, eps, (int)block_id, (int)grid_size,
        scratch0->aligned, scratch1->aligned);
}
