// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
#ifndef HD
#define HD 7168
#endif
#ifndef SOURCES
#define SOURCES 9
#endif
#ifndef KEEP_QUERY
#define KEEP_QUERY 0
#endif
#ifndef HAS_NORM
#define HAS_NORM 0
#endif
#ifdef INPUT_HALF
using InputType=half;
#else
using InputType=bfloat16_t;
#endif
constexpr int next_power(int n){int p=1;while(p<n)p*=2;return p;}
constexpr int LP=next_power(SOURCES),SLOTS=LP*8;
constexpr int WORK=((HD/8+63)/64)*64;
constexpr int CACHE_SOURCES=SOURCES<2?2:SOURCES;
constexpr int ROW_POWER=next_power(HD)==HD?HD:next_power(HD)/2;
__aicore__ void reduce_full(LocalTensor<float> dst,LocalTensor<float> src,
                           LocalTensor<float> work,LocalTensor<float> groups){
    // First sum each 32-byte block, then combine 64-block groups.
    BlockReduceSum(work,src,HD/64,64,1,1,8);PipeBarrier<PIPE_V>();
    WholeReduceSum(groups,work,64,HD/512,1,1,8);PipeBarrier<PIPE_V>();
    WholeReduceSum(dst,groups,HD/512,1,1,1,8);PipeBarrier<PIPE_V>();
}
__aicore__ void inverse_rms(LocalTensor<float> variance,LocalTensor<float> temporary,
                            int count){
    Muls(temporary,variance,1.f,count);PipeBarrier<PIPE_V>();
    Rsqrt(variance,variance,count);PipeBarrier<PIPE_V>();
    for(int step=0;step<2;++step){
        Mul(temporary[count],temporary,variance,count);PipeBarrier<PIPE_V>();
        Mul(temporary[count],temporary[count],variance,count);PipeBarrier<PIPE_V>();
        Muls(temporary[count],temporary[count],-0.5f,count);PipeBarrier<PIPE_V>();
        Adds(temporary[count],temporary[count],1.5f,count);PipeBarrier<PIPE_V>();
        Mul(variance,variance,temporary[count],count);PipeBarrier<PIPE_V>();
    }
}
extern "C" __global__ __aicore__ void native_attnres_cached(
    GM_ADDR query,GM_ADDR weight,GM_ADDR pointers,GM_ADDR output_weight,
    GM_ADDR output,GM_ADDR logits,int N,int L,float eps,float scale,int want_logits){
    if(L!=SOURCES)return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> cache_buf,product_buf,temp_buf,variance_buf,dot_buf,
        work_buf,groups_buf,softmax_buf,small_buf;
    pipe.InitBuffer(cache_buf,CACHE_SOURCES*HD*sizeof(InputType));
    pipe.InitBuffer(product_buf,HD*sizeof(float));
    pipe.InitBuffer(temp_buf,HD*sizeof(float));
    pipe.InitBuffer(variance_buf,SLOTS*sizeof(float));
    pipe.InitBuffer(dot_buf,SLOTS*sizeof(float));
    pipe.InitBuffer(work_buf,WORK*sizeof(float));
    pipe.InitBuffer(groups_buf,32*sizeof(float));
    pipe.InitBuffer(softmax_buf,LP*sizeof(float));
    pipe.InitBuffer(small_buf,32*sizeof(float));
#if KEEP_QUERY
    TBuf<TPosition::VECCALC> accumulator_buf;
    pipe.InitBuffer(accumulator_buf,HD*sizeof(float));
    auto acc=accumulator_buf.Get<float>();
#else
    auto acc=product_buf.Get<float>();
#endif
    auto cached=cache_buf.Get<InputType>();auto product=product_buf.Get<float>();
    auto temp=temp_buf.Get<float>();auto variance=variance_buf.Get<float>();
    auto dots=dot_buf.Get<float>();auto work=work_buf.Get<float>();
    auto groups=groups_buf.Get<float>();auto scores=softmax_buf.Get<float>();
    auto small=small_buf.Get<float>();
    GlobalTensor<InputType> q,w,residual,norm,out;
    GlobalTensor<uint64_t> table;GlobalTensor<float> logit_out;
    q.SetGlobalBuffer((__gm__ InputType*)query);w.SetGlobalBuffer((__gm__ InputType*)weight);
    norm.SetGlobalBuffer((__gm__ InputType*)output_weight);out.SetGlobalBuffer((__gm__ InputType*)output);
    table.SetGlobalBuffer((__gm__ uint64_t*)pointers);logit_out.SetGlobalBuffer((__gm__ float*)logits);
    uint64_t addresses[SOURCES];
    for(int source=0;source<SOURCES;++source)addresses[source]=table.GetValue(source);
    Duplicate(work,0.f,WORK);PipeBarrier<PIPE_V>();
#if KEEP_QUERY
    DataCopy(cached,q,HD);DataCopy(cached[HD],w,HD);PipeBarrier<PIPE_ALL>();
    Cast(product,cached,RoundMode::CAST_NONE,HD);
    Cast(temp,cached[HD],RoundMode::CAST_NONE,HD);PipeBarrier<PIPE_V>();
    Mul(product,product,temp,HD);PipeBarrier<PIPE_ALL>();
#endif
    for(int row=GetBlockIdx();row<N;row+=GetBlockNum()*GetTaskRatio()){
#if !KEEP_QUERY
        DataCopy(cached,q,HD);DataCopy(cached[HD],w,HD);PipeBarrier<PIPE_ALL>();
        Cast(product,cached,RoundMode::CAST_NONE,HD);
        Cast(temp,cached[HD],RoundMode::CAST_NONE,HD);PipeBarrier<PIPE_V>();
        Mul(product,product,temp,HD);PipeBarrier<PIPE_ALL>();
#endif
        // Two ready/acknowledgment channels prevent event reuse before consumption.
        for(int source=0;source<2 && source<SOURCES;++source){
            residual.SetGlobalBuffer((__gm__ InputType*)addresses[source]);
            DataCopy(cached[source*HD],residual[row*HD],HD);
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(source));
        }
        Duplicate(variance,0.f,SLOTS);Duplicate(dots,0.f,SLOTS);PipeBarrier<PIPE_V>();
        for(int source=0;source<SOURCES;++source){
            event_t channel=static_cast<event_t>(source%2);
            WaitFlag<HardEvent::MTE2_V>(channel);
            if(source+2<SOURCES){
                SetFlag<HardEvent::V_MTE2>(channel);
                WaitFlag<HardEvent::V_MTE2>(channel);
                residual.SetGlobalBuffer((__gm__ InputType*)addresses[source+2]);
                DataCopy(cached[(source+2)*HD],residual[row*HD],HD);
                SetFlag<HardEvent::MTE2_V>(channel);
            }
            Cast(temp,cached[source*HD],RoundMode::CAST_NONE,HD);PipeBarrier<PIPE_V>();
            Mul(temp,temp,temp,HD);PipeBarrier<PIPE_V>();
            reduce_full(variance[source*8],temp,work,groups);
            Cast(temp,cached[source*HD],RoundMode::CAST_NONE,HD);PipeBarrier<PIPE_V>();
            Mul(temp,temp,product,HD);PipeBarrier<PIPE_V>();
            reduce_full(dots[source*8],temp,work,groups);
        }
        Muls(variance,variance,1.f/HD,SLOTS);PipeBarrier<PIPE_V>();
        Adds(variance,variance,eps,SLOTS);PipeBarrier<PIPE_V>();
        inverse_rms(variance,temp,SLOTS);PipeBarrier<PIPE_ALL>();
        auto variance_bits=temp_buf.Get<uint32_t>();bool infinity=false;
        for(int source=0;source<SOURCES;++source){
            if(variance_bits.GetValue(source*8)==0x7f800000u){variance.SetValue(source*8,0.f);infinity=true;}
        }
        if(infinity)PipeBarrier<PIPE_ALL>();
        Mul(dots,dots,variance,SLOTS);PipeBarrier<PIPE_V>();
        Duplicate(scores,-__builtin_inff(),LP);PipeBarrier<PIPE_ALL>();
        if(want_logits){
            DataCopyExtParams copy;copy.blockCount=1;copy.blockLen=sizeof(float);
            copy.srcStride=0;copy.dstStride=0;
            for(int source=0;source<SOURCES;++source)
                DataCopyPad(logit_out[source*N+row],dots[source*8],copy);
            PipeBarrier<PIPE_ALL>();
        }
        Muls(dots,dots,scale,SLOTS);PipeBarrier<PIPE_ALL>();
        for(int source=0;source<SOURCES;++source)scores.SetValue(source,dots.GetValue(source*8));
        PipeBarrier<PIPE_ALL>();
        WholeReduceMax(small,scores,LP,1,1,1,8);PipeBarrier<PIPE_ALL>();
        Duplicate(dots,small.GetValue(0),LP);PipeBarrier<PIPE_V>();
        Sub(scores,scores,dots,LP);PipeBarrier<PIPE_V>();
        Exp(scores,scores,LP);PipeBarrier<PIPE_V>();
        WholeReduceSum(small,scores,LP,1,1,1,8);PipeBarrier<PIPE_ALL>();
        Duplicate(dots,small.GetValue(0),LP);PipeBarrier<PIPE_V>();
        Div(scores,scores,dots,LP);PipeBarrier<PIPE_ALL>();
        Duplicate(acc,0.f,HD);PipeBarrier<PIPE_V>();
        for(int source=0;source<SOURCES;++source){
            Cast(temp,cached[source*HD],RoundMode::CAST_NONE,HD);PipeBarrier<PIPE_V>();
            Axpy(acc,temp,scores.GetValue(source),HD);PipeBarrier<PIPE_V>();
        }
#if HAS_NORM
        Mul(temp,acc,acc,HD);PipeBarrier<PIPE_V>();
        reduce_full(variance,temp,work,groups);
        Muls(variance,variance,1.f/HD,8);PipeBarrier<PIPE_V>();
        Adds(variance,variance,eps,8);PipeBarrier<PIPE_V>();
        inverse_rms(variance,temp,8);PipeBarrier<PIPE_ALL>();
        if(variance_bits.GetValue(0)==0x7f800000u){variance.SetValue(0,0.f);PipeBarrier<PIPE_ALL>();}
        float row_scale=variance.GetValue(0);
        DataCopy(cached[HD],norm,HD);PipeBarrier<PIPE_ALL>();
        Cast(temp,cached[HD],RoundMode::CAST_NONE,HD);PipeBarrier<PIPE_V>();
        Muls(acc,acc,row_scale,HD);PipeBarrier<PIPE_V>();
        Mul(acc,acc,temp,HD);PipeBarrier<PIPE_V>();
#endif
        Cast(cached,acc,RoundMode::CAST_RINT,HD);PipeBarrier<PIPE_ALL>();
        DataCopy(out[row*HD],cached,HD);PipeBarrier<PIPE_ALL>();
    }
}
