// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#define TILING_KEY_VAR 0
#include "kernel_operator.h"

template <typename T, int Rank>
struct MemRef {
  T* allocated;
  T* aligned;
  long long offset;
  long long sizes[Rank];
  long long strides[Rank];
};

template <typename T, int Rank>
[aicore] inline T* address(MemRef<T, Rank>* ref) {
  return ref->aligned + ref->offset;
}

using namespace AscendC;

// int8 -> fp16 dequantisation, 128 rows x 128 cols per call, per-row scales.
// Processed in two 64-row halves so that the UB footprint stays at 56 KB
// (8 KB int8 + 32 KB fp32 + 16 KB fp16), which fits inside one AIV sub-block.
extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_deq128(MemRef<__gm__ int8_t, 2>* x, MemRef<__gm__ float, 1>* sc,
                    MemRef<__gm__ half, 2>* o) {
  constexpr int kHalfRows = 64;
  constexpr int kCols = 128;
  constexpr int kHalf = kHalfRows * kCols;   // 8192 elements per half

  TPipe pipe;
  TBuf<TPosition::VECCALC> bi;
  TBuf<TPosition::VECCALC> bf;
  TBuf<TPosition::VECCALC> bh;
  pipe.InitBuffer(bi, kHalf * sizeof(int8_t));
  pipe.InitBuffer(bf, kHalf * sizeof(float));
  pipe.InitBuffer(bh, kHalf * sizeof(half));

  LocalTensor<int8_t> xi = bi.Get<int8_t>();
  LocalTensor<float> xf = bf.Get<float>();
  LocalTensor<half> xh = bh.Get<half>();

  __gm__ int8_t* xbase = address(x);
  __gm__ half* obase = address(o);

  for (int h = 0; h < 2; ++h) {
    GlobalTensor<int8_t> gx;
    GlobalTensor<half> go;
    gx.SetGlobalBuffer(xbase + h * kHalf, kHalf);
    go.SetGlobalBuffer(obase + h * kHalf, kHalf);
    DataCopy(xi, gx, kHalf);
    PipeBarrier<PIPE_ALL>();
    Cast(xh, xi, RoundMode::CAST_NONE, kHalf);   // int8 -> half
    Cast(xf, xh, RoundMode::CAST_NONE, kHalf);   // half -> float
    PipeBarrier<PIPE_ALL>();
    for (int r = 0; r < kHalfRows; ++r) {
      const float s = sc->aligned[sc->offset + h * kHalfRows + r];
      Muls(xf[r * kCols], xf[r * kCols], s, kCols);
    }
    PipeBarrier<PIPE_ALL>();
    Cast(xh, xf, RoundMode::CAST_RINT, kHalf);   // float -> half
    PipeBarrier<PIPE_ALL>();
    DataCopy(go, xh, kHalf);
    PipeBarrier<PIPE_ALL>();
  }
}
