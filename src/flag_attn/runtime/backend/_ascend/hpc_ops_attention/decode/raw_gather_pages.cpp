// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>

// Ranked memref descriptor used by the MLIR C interface.
template <typename T, int Rank>
struct PageMemRef {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[Rank];
  int64_t strides[Rank];
};

static __aicore__ __attribute__((always_inline)) void copy_rows(
    __cbuf__ bfloat16_t *dst, __gm__ bfloat16_t *src, int rows, int width,
    int row_stride, int tile_tokens) {
  copy_gm_to_cbuf_multi_nd2nz_b16(dst, src, 0, 1, rows, width, 0, row_stride,
                                  tile_tokens, 1, 0);
}

extern "C" __aicore__ void _mlir_ciface_hy3_gather_pages_bf16(
    PageMemRef<__gm__ bfloat16_t, 2> *source,
    PageMemRef<__gm__ int32_t, 2> *pages,
    PageMemRef<__gm__ bfloat16_t, 2> *zeros,
    int64_t tile_tokens, int64_t width, int64_t page_stride, int64_t row_stride,
    int64_t first_valid, int64_t valid_end,
    PageMemRef<__cbuf__ bfloat16_t, 4> *dest) {
  auto source_base = source->aligned + source->offset;
  auto page_ids = pages->aligned + pages->offset;
  auto zero_base = zeros->aligned + zeros->offset;
  auto tile = dest->aligned + dest->offset;
  constexpr int page_tokens = 64;
  constexpr int lanes = 16;
  int64_t pstride = pages->strides[0];
  int num_pages = tile_tokens / page_tokens;

  int64_t pids[16];
  int preload_pages = num_pages <= 16 ? num_pages : 16;
  if (first_valid == 0) {
    int needed = valid_end >= tile_tokens ? preload_pages : (valid_end + page_tokens - 1) / page_tokens;
    if (needed > preload_pages) needed = preload_pages;
    for (int i = 0; i < needed; ++i) {
      pids[i] = static_cast<int64_t>(page_ids[i * pstride]);
    }
  }

  if (first_valid == 0 && valid_end >= tile_tokens) {
    if (page_stride == page_tokens * row_stride && num_pages <= 16) {
      int i = 0;
      while (i < num_pages) {
        int64_t start_page = pids[i];
        int run = 1;
        while (i + run < num_pages && pids[i + run] == start_page + run) {
          ++run;
        }
        copy_rows(tile + i * (page_tokens * lanes),
                  source_base + start_page * page_stride,
                  run * page_tokens, width, row_stride, tile_tokens);
        i += run;
      }
      return;
    }
    for (int i = 0; i < num_pages; ++i) {
      auto page = i < 16 ? pids[i] : static_cast<int64_t>(page_ids[i * pstride]);
      copy_rows(tile + i * (page_tokens * lanes),
                source_base + page * page_stride,
                page_tokens, width, row_stride, tile_tokens);
    }
    return;
  }

  if (first_valid == 0 && valid_end < tile_tokens) {
    int full_pages = valid_end / page_tokens;
    int rem = valid_end - full_pages * page_tokens;
    for (int i = 0; i < full_pages; ++i) {
      auto page = i < 16 ? pids[i] : static_cast<int64_t>(page_ids[i * pstride]);
      copy_rows(tile + i * (page_tokens * lanes),
                source_base + page * page_stride,
                page_tokens, width, row_stride, tile_tokens);
    }
    if (rem > 0 && full_pages < num_pages) {
      auto page = full_pages < 16 ? pids[full_pages] : static_cast<int64_t>(page_ids[full_pages * pstride]);
      auto dst = tile + full_pages * (page_tokens * lanes);
      copy_rows(dst, source_base + page * page_stride,
                rem, width, row_stride, tile_tokens);
      copy_rows(dst + rem * lanes, zero_base, page_tokens - rem, width, 128, tile_tokens);
    }
    int start_zero = full_pages + (rem > 0 ? 1 : 0);
    for (int i = start_zero; i < num_pages; ++i) {
      copy_rows(tile + i * (page_tokens * lanes), zero_base, page_tokens, width, 128, tile_tokens);
    }
    return;
  }

  for (int i = 0; i < num_pages; ++i) {
    int begin = i * page_tokens;
    int lo = first_valid > begin ? first_valid - begin : 0;
    lo = lo < page_tokens ? lo : page_tokens;
    int hi = valid_end - begin;
    hi = hi > lo ? hi : lo;
    hi = hi < page_tokens ? hi : page_tokens;
    auto dst = tile + begin * lanes;
    if (lo > 0)
      copy_rows(dst, zero_base, lo, width, 128, tile_tokens);
    if (hi > lo) {
      auto page = static_cast<int64_t>(page_ids[i * pstride]);
      copy_rows(dst + lo * lanes,
                source_base + page * page_stride + lo * row_stride,
                hi - lo, width, row_stride, tile_tokens);
    }
    if (hi < page_tokens)
      copy_rows(dst + hi * lanes, zero_base, page_tokens - hi, width, 128, tile_tokens);
  }
}
