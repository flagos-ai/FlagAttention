// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
#ifndef NK
#define NK 8192
#endif
#ifdef OUTPUT_HALF
using OutputType=half;
#else
using OutputType=bfloat16_t;
#endif
extern "C" __global__ __aicore__ void native_parallax_softmax(
    GM_ADDR score_ptr,GM_ADDR projection_ptr,GM_ADDR output_ptr,int rows,int time){
    TPipe pipe;
    TQue<TPosition::VECIN,2> input;
    TQue<TPosition::VECOUT,1> output;
    TBuf<TPosition::VECCALC> work_buf,scalar_buf;
    pipe.InitBuffer(input,2,2*NK*sizeof(float));
    pipe.InitBuffer(output,1,NK*sizeof(OutputType));
    pipe.InitBuffer(work_buf,NK*sizeof(float));
    pipe.InitBuffer(scalar_buf,32*sizeof(float));
    auto work=work_buf.Get<float>();auto scalar=scalar_buf.Get<float>();
    event_t scalar_ready=static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    GlobalTensor<float> scores,projection;GlobalTensor<OutputType> out;
    scores.SetGlobalBuffer((__gm__ float*)score_ptr);projection.SetGlobalBuffer((__gm__ float*)projection_ptr);
    out.SetGlobalBuffer((__gm__ OutputType*)output_ptr);
    int step=GetBlockNum()*GetTaskRatio();int first=GetBlockIdx();
    for(int initial=0;initial<2;++initial){
        int row=first+initial*step;
        if(row<rows){
            int count=row%time+1;int transfer=(count+7)/8*8;
            auto next=input.AllocTensor<float>();
            DataCopy(next,scores[row*NK],transfer);
            DataCopy(next[NK],projection[row*NK],transfer);input.EnQue(next);
        }
    }
    for(int row=first;row<rows;row+=step){
        int count=row%time+1;
        auto current=input.DeQue<float>();auto p=current;auto rk=current[NK];
        Duplicate(scalar,0.f,32);PipeBarrier<PIPE_V>();
        ReduceMax(scalar,p,work,count);PipeBarrier<PIPE_V>();
        Muls(scalar,scalar,-1.f,8);
        SetFlag<HardEvent::V_S>(scalar_ready);WaitFlag<HardEvent::V_S>(scalar_ready);
        float negative_max=scalar.GetValue(0);
        Adds(p,p,negative_max,count);PipeBarrier<PIPE_V>();
        Muls(p,p,0.6931471805599453f,count);PipeBarrier<PIPE_V>();
        Exp(p,p,count);PipeBarrier<PIPE_V>();
        ReduceSum(scalar[8],p,work,count);PipeBarrier<PIPE_V>();
        Mul(rk,rk,p,count);PipeBarrier<PIPE_V>();
        ReduceSum(scalar[16],rk,work,count);PipeBarrier<PIPE_V>();
        Div(scalar[16],scalar[16],scalar[8],1);PipeBarrier<PIPE_V>();
        Adds(scalar[16],scalar[16],1.f,1);
        SetFlag<HardEvent::V_S>(scalar_ready);WaitFlag<HardEvent::V_S>(scalar_ready);
        float alpha=scalar.GetValue(16);float denominator=scalar.GetValue(8);
        Muls(p,p,alpha,count);PipeBarrier<PIPE_V>();
        Sub(p,p,rk,count);PipeBarrier<PIPE_V>();
        Duplicate(rk,denominator,count);PipeBarrier<PIPE_V>();
        Div(p,p,rk,count);PipeBarrier<PIPE_V>();
        int stored=(count+127)/128*128;
        auto result=output.AllocTensor<OutputType>();
        Duplicate(result,(OutputType)0.f,stored);PipeBarrier<PIPE_V>();
        Cast(result,p,RoundMode::CAST_RINT,count);output.EnQue(result);
        auto ready=output.DeQue<OutputType>();
        DataCopy(out[row*NK],ready,stored);output.FreeTensor(ready);
        input.FreeTensor(current);
        int future=row+2*step;
        if(future<rows){
            int future_count=future%time+1;int transfer=(future_count+7)/8*8;
            auto next=input.AllocTensor<float>();
            DataCopy(next,scores[future*NK],transfer);
            DataCopy(next[NK],projection[future*NK],transfer);input.EnQue(next);
        }
    }
}

