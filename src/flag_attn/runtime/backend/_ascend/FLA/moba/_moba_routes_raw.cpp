// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

// Ranked memref descriptor used by the MLIR C interface.
template <typename T, int Rank>
struct MobaMemRef {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[Rank];
  int64_t strides[Rank];
};

extern "C" {

// Stable top-eight selection from a contiguous [128, 96] gate tile.
// UB scratch: pairs [16, 192], sorted [16, 64], running best [128, 16].
// Each proposal stores an FP32 score followed by uint32 id bits.
__aicore__ void _mlir_ciface_moba_sort_topk(
    MobaMemRef<__ubuf__ uint32_t, 2> *ids,
    MobaMemRef<__ubuf__ float, 2> *gate,
    MobaMemRef<__ubuf__ float, 2> *pairs,
    MobaMemRef<__ubuf__ float, 2> *sorted,
    MobaMemRef<__ubuf__ float, 2> *best) {
  const int tokens = gate->sizes[0];
  const int chunks = gate->sizes[1];
  const int group_tokens = 16;
  auto scores = gate->aligned + gate->offset;
  auto indices = ids->aligned + ids->offset;
  auto proposals = pairs->aligned + pairs->offset;
  auto local = sorted->aligned + sorted->offset;
  auto running = best->aligned + best->offset;

  // All token groups share the same chunk ids and sorting scratch.
  for (int group = 0; group < tokens; group += group_tokens) {
    auto tile = scores + group * chunks;
    auto current = running + group * 16;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vbitsort(proposals, tile, indices, group_tokens * chunks / 32);
    pipe_barrier(PIPE_V);

    // Keep older ids first on ties. Copy the top eight of each 32-chunk
    // list as integers to preserve the index bits.
    set_vector_mask(0, 65535ULL);
    vadds((__ubuf__ int32_t *)tile, (__ubuf__ int32_t *)current,
          0, group_tokens, 1, 1, 8, 2);
#pragma unroll
    for (int list = 0; list < 3; ++list) {
      vadds((__ubuf__ int32_t *)(tile + 16 * (list + 1)),
            (__ubuf__ int32_t *)(proposals + 64 * list),
            0, group_tokens, 1, 1, 8, 24);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    __ubuf__ float *lists[4] = {tile, tile + 16, tile + 32, tile + 48};
    vmrgsort4(local, lists, group_tokens, 8, 8, 8, 8, false, 15);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 65535ULL);
    vadds((__ubuf__ int32_t *)current, (__ubuf__ int32_t *)local,
          0, group_tokens, 1, 1, 2, 8);
    pipe_barrier(PIPE_ALL);
    set_vector_mask(~0ULL, ~0ULL);
  }
}

// Advance the tile-local row offset and the compact position together.
// The low word counts at most 8 * 2048 rows, so it cannot carry.
__aicore__ void _mlir_ciface_moba_routes_bucket(
    MobaMemRef<__ubuf__ int32_t, 2> *ids,
    int32_t h,
    int32_t num_heads,
    int32_t row_base,
    MobaMemRef<__ubuf__ uint64_t, 1> *cursors,
    MobaMemRef<__ubuf__ int32_t, 1> *out,
    MobaMemRef<__ubuf__ int32_t, 1> *pos) {
  auto chunks = ids->aligned + ids->offset;
  auto cursor = cursors->aligned + cursors->offset;
  auto rows = out->aligned + out->offset;
  auto positions = pos->aligned + pos->offset;
  const int32_t nc = cursors->sizes[0];
  const int32_t width = ids->sizes[1];
  pipe_barrier(PIPE_ALL);
  for (int32_t rank = 0; rank < ids->sizes[0]; ++rank) {
#pragma unroll 8
    for (int32_t t = 0; t < width; ++t) {
      const int32_t chunk = chunks[rank * ids->strides[0] + t];
      if (chunk >= 0 && chunk < nc) {
        const uint64_t old = cursor[chunk];
        cursor[chunk] = old + ((1ULL << 32) | 1ULL);
        rows[static_cast<uint32_t>(old)] = row_base + t * num_heads + h;
        positions[rank * width + t] = static_cast<int32_t>(old >> 32);
      }
    }
  }
}

// A DMA block holds eight FP32 values. Gather the block containing each LSE
// alongside the matching BF16 row, then select its lane in the vector kernel.
__aicore__ void _mlir_ciface_moba_gather_rows(
    MobaMemRef<__gm__ bfloat16_t, 1> *rows,
    MobaMemRef<__gm__ float, 1> *lse,
    MobaMemRef<__ubuf__ int32_t, 1> *positions,
    MobaMemRef<__ubuf__ float, 2> *lse_blocks,
    MobaMemRef<__ubuf__ bfloat16_t, 2> *values) {
  auto src = rows->aligned + rows->offset;
  auto src_lse = lse->aligned + lse->offset;
  auto ids = positions->aligned + positions->offset;
  auto dst_lse = lse_blocks->aligned + lse_blocks->offset;
  auto dst = values->aligned + values->offset;
  constexpr int width = 128;
  pipe_barrier(PIPE_ALL);
#pragma unroll 8
  for (int i = 0; i < positions->sizes[0]; ++i) {
    const int32_t row = ids[i];
    if (row >= 0) {
      copy_gm_to_ubuf(dst + i * width, src + (int64_t)row * width, 0, 1,
                      width / 16, 0, 0);
      copy_gm_to_ubuf(dst_lse + i * 8, src_lse + (row & ~7), 0, 1, 1, 0, 0);
    }
  }
  pipe_barrier(PIPE_ALL);
}
}
