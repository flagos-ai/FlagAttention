// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

// Ranked 2D memref passed by the TLE-Raw MLIR C interface.
struct TileMemRef {
  __ubuf__ uint32_t *allocated;
  __ubuf__ uint32_t *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
};

// Advance two independent 32x32 lower-triangular Raw inverses at the same
// recurrence index. All six operands and the two work sets are disjoint views
// into one explicit caller-owned UB arena.
extern "C" {
__aicore__ void _mlir_ciface_raw_inverse32_outer_dual(
    TileMemRef *lower_a_u,
    TileMemRef *lower_d_u,
    TileMemRef *identity_a_u,
    TileMemRef *identity_d_u,
    TileMemRef *gather_offsets_u,
    TileMemRef *inverse_pair_u) {
  __ubuf__ float *lower_a =
      (__ubuf__ float *)(lower_a_u->aligned + lower_a_u->offset);
  __ubuf__ float *lower_d =
      (__ubuf__ float *)(lower_d_u->aligned + lower_d_u->offset);
  __ubuf__ float *identity_a =
      (__ubuf__ float *)(identity_a_u->aligned + identity_a_u->offset);
  __ubuf__ float *identity_d =
      (__ubuf__ float *)(identity_d_u->aligned + identity_d_u->offset);
  __ubuf__ uint32_t *offsets =
      gather_offsets_u->aligned + gather_offsets_u->offset;
  __ubuf__ float *inverse_pair =
      (__ubuf__ float *)(inverse_pair_u->aligned + inverse_pair_u->offset);
  __ubuf__ float *inverse_a = inverse_pair;
  __ubuf__ float *inverse_d = inverse_pair + 33 * 32;

  if (lower_a_u->sizes[0] != 32 || lower_a_u->sizes[1] != 32 ||
      lower_d_u->sizes[0] != 32 || lower_d_u->sizes[1] != 32 ||
      identity_a_u->sizes[0] != 32 || identity_a_u->sizes[1] != 32 ||
      identity_d_u->sizes[0] != 32 || identity_d_u->sizes[1] != 32 ||
      gather_offsets_u->sizes[0] != 1 || gather_offsets_u->sizes[1] != 32 ||
      inverse_pair_u->sizes[0] != 66 || inverse_pair_u->sizes[1] != 32 ||
      lower_a_u->offset != 0 || lower_d_u->offset != 1024 ||
      identity_a_u->offset != 2048 || identity_d_u->offset != 3072 ||
      gather_offsets_u->offset != 4096 || inverse_pair_u->offset != 4128 ||
      lower_a_u->strides[0] != 32 || lower_a_u->strides[1] != 1 ||
      lower_d_u->strides[0] != 32 || lower_d_u->strides[1] != 1 ||
      identity_a_u->strides[0] != 32 || identity_a_u->strides[1] != 1 ||
      identity_d_u->strides[0] != 32 || identity_d_u->strides[1] != 1 ||
      gather_offsets_u->strides[1] != 1 ||
      inverse_pair_u->strides[0] != 32 || inverse_pair_u->strides[1] != 1) {
    return;
  }

  constexpr int work_rows = 35;
  static_assert(129 + 66 + 2 * work_rows == 265, "UB arena size mismatch");
  __ubuf__ float *work_a = inverse_d + 33 * 32;
  __ubuf__ float *work_d = work_a + work_rows * 32;
  __ubuf__ float *column_a = work_a;
  __ubuf__ float *row_a = work_a + 32;
  __ubuf__ float *product_a = work_a + 3 * 32;
  __ubuf__ float *column_d = work_d;
  __ubuf__ float *row_d = work_d + 32;
  __ubuf__ float *product_d = work_d + 3 * 32;

  set_mask_count();
  set_vector_mask(0, 32 * 32);
  vadds(inverse_a, identity_a, 0.0f, 16, 1, 1, 8, 8);
  vadds(inverse_d, identity_d, 0.0f, 16, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  // Forward substitution: update all remaining rows in place.
  for (int32_t i = 1; i < 32; ++i) {
    const int32_t cur_i = i - 1;
    const int32_t valid_rows = 32 - i;
    const uint32_t base_a = static_cast<uint32_t>(
        reinterpret_cast<uint64_t>(lower_a + i * 32 + cur_i));
    const uint32_t base_d = static_cast<uint32_t>(
        reinterpret_cast<uint64_t>(lower_d + i * 32 + cur_i));

    set_vector_mask(0, valid_rows);
    vgather((__ubuf__ uint32_t *)column_a, offsets, base_a, 8, 1);
    vgather((__ubuf__ uint32_t *)column_d, offsets, base_d, 8, 1);
    pipe_barrier(PIPE_V);

    // Broadcast each column value directly into four 8-float blocks.
    const int repeats = (valid_rows + 7) / 8;
    for (int group = 0; group < 4; ++group) {
      vbrcb((__ubuf__ uint32_t *)(product_a + group * 8),
            (__ubuf__ uint32_t *)column_a, 4, 32, repeats);
      vbrcb((__ubuf__ uint32_t *)(product_d + group * 8),
            (__ubuf__ uint32_t *)column_d, 4, 32, repeats);
    }
    // One vector repeat covers two rows. Reuse that pair for all rows.
    set_vector_mask(0, 32);
    vadds(row_a, inverse_a + cur_i * 32, 0.0f, 1, 1, 1, 8, 8);
    vadds(row_a + 32, inverse_a + cur_i * 32, 0.0f, 1, 1, 1, 8, 8);
    vadds(row_d, inverse_d + cur_i * 32, 0.0f, 1, 1, 1, 8, 8);
    vadds(row_d + 32, inverse_d + cur_i * 32, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const int count = valid_rows * 32;
    const int vectors = (count + 63) / 64;
    set_vector_mask(0, count);
    vmul(product_a, product_a, row_a, vectors, 1, 1, 1, 8, 8, 0);
    vmul(product_d, product_d, row_d, vectors, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vsub(inverse_a + i * 32, inverse_a + i * 32, product_a,
         vectors, 1, 1, 1, 8, 8, 8);
    vsub(inverse_d + i * 32, inverse_d + i * 32, product_d,
         vectors, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }

  set_vector_mask(0, 32);
  vector_dup(inverse_a + 32 * 32, 0.0f, 1, 1, 0, 8, 0);
  vector_dup(inverse_d + 32 * 32, 0.0f, 1, 1, 0, 8, 0);
  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  pipe_barrier(PIPE_V);
}
}
