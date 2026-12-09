// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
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
extern "C" __global__ __aicore__ void native_attnres_score(
    GM_ADDR query, GM_ADDR weight, GM_ADDR pointers, GM_ADDR logits, int N, int L, float eps) {
    if(N%BR) return;
    constexpr int PARTS=BC/64;
    constexpr int PAD=PARTS<8?8:PARTS;
    constexpr int RESULT_STEP=PAD/PARTS;
    BinaryRepeatParams broadcast;
    broadcast.dstBlkStride=1;broadcast.src0BlkStride=1;broadcast.src1BlkStride=1;
    broadcast.dstRepStride=BC/8;broadcast.src0RepStride=BC/8;broadcast.src1RepStride=0;
    TPipe pipe;
    TQue<TPosition::VECIN,2> input_queue;
    TQue<TPosition::VECOUT,1> output_queue;
    pipe.InitBuffer(input_queue,2,BR*BC*sizeof(InputType));
    pipe.InitBuffer(output_queue,1,BR*sizeof(float));
    TBuf<TPosition::VECCALC> raw_buf, value_buf, square_buf, dot_buf, query_buf, scratch_buf, scalar_buf;
    pipe.InitBuffer(raw_buf, BR*BC*sizeof(float));
    pipe.InitBuffer(value_buf, BR*BC*sizeof(float));
    pipe.InitBuffer(square_buf, BR*BC*sizeof(float));
    pipe.InitBuffer(dot_buf, BR*BC*sizeof(float));
    pipe.InitBuffer(query_buf, HD*sizeof(float));
    pipe.InitBuffer(scratch_buf, BR*PAD*sizeof(float));
    pipe.InitBuffer(scalar_buf, 2*BR*sizeof(float));
    auto raw=raw_buf.Get<InputType>();auto values=value_buf.Get<float>();
    auto square=square_buf.Get<float>();auto dot=dot_buf.Get<float>();
    auto product=raw_buf.Get<float>();
    auto qw=query_buf.Get<float>();auto scratch=scratch_buf.Get<float>();auto sums=scalar_buf.Get<float>();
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
    for(int job=GetBlockIdx();job<L*groups;job+=GetBlockNum()*GetTaskRatio()){
        int source=job/groups;int first=(job%groups)*BR;int rows=((N-first)<BR?(N-first):BR);
        residual.SetGlobalBuffer((__gm__ InputType*)table.GetValue(source));
        Duplicate(square,0.f,BR*BC);Duplicate(dot,0.f,BR*BC);
        DataCopyParams cp;cp.blockCount=BR;cp.blockLen=BC*sizeof(InputType)/32;
        cp.srcStride=(HD-BC)*sizeof(InputType)/32;cp.dstStride=0;
        {
            auto first_tile=input_queue.AllocTensor<InputType>();
            DataCopy(first_tile,residual[first*HD],cp);input_queue.EnQue(first_tile);
        }
        for(int col=0;col<HD;col+=BC){
            if(col+BC<HD){
                auto next_tile=input_queue.AllocTensor<InputType>();
                DataCopy(next_tile,residual[first*HD+col+BC],cp);input_queue.EnQue(next_tile);
            }
            auto current=input_queue.DeQue<InputType>();
            Cast(values,current,RoundMode::CAST_NONE,BR*BC);PipeBarrier<PIPE_V>();
            Mul(product,values,values,BR*BC);PipeBarrier<PIPE_V>();
            Add(square,square,product,BR*BC);PipeBarrier<PIPE_V>();
            for(int lane=0;lane<BC;lane+=64)
                Mul(product[lane],values[lane],qw[col+lane],uint64_t(64),uint8_t(BR),broadcast);
            PipeBarrier<PIPE_V>();Add(dot,dot,product,BR*BC);
            PipeBarrier<PIPE_V>();input_queue.FreeTensor(current);
        }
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
        auto variance_bits=scratch_buf.Get<uint32_t>();
        if((variance_bits.GetValue(2*BR)&0x7f800000u)==0x7f800000u){
            for(int row=0;row<BR;++row)
                if(variance_bits.GetValue(row)==0x7f800000u) sums.SetValue(row,0.f);
            PipeBarrier<PIPE_ALL>();
        }
        auto result=output_queue.AllocTensor<float>();
        Mul(result,sums[BR],sums,BR);output_queue.EnQue(result);
        auto ready=output_queue.DeQue<float>();
        DataCopy(out[source*N+first],ready,BR);output_queue.FreeTensor(ready);
    }
}
