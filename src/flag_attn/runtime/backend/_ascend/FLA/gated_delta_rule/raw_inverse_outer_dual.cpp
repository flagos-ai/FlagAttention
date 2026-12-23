// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

// Raw inverse and wavefront helpers for 64x64 Ascend GDN tiles.
//
// RawMemRef ABI
// -------------
// Raw entry points receive ranked memref descriptors from the Triton Raw
// dialect. `RawMemRef<T, Rank>` (declared locally below) matches the MLIR
// C-interface descriptor layout:
//   - `allocated`: allocation base pointer (not used by these kernels);
//   - `aligned`: aligned base pointer of the backing storage;
//   - `offset`: element offset from `aligned` to element (0, 0);
//   - `sizes[Rank]`, `strides[Rank]`: extents and element strides.
// Data pointers are formed as `aligned + offset`; offset, sizes and strides
// are all in elements. Rank-2 UB operands are row-major `[rows, 32]` views
// (`sizes={rows,32}`, `strides={32,1}`, `offset=row_start*32`), except the
// standalone 32x32 float tiles checked by `tile32_ok` (`sizes={32,32}`,
// `strides={32,1}`) and the GM input tile (`sizes[0]>=512`, `sizes[1]>=64`,
// `strides={64,1}`). Every entry validates its layout and calls `trap()` on
// mismatch.
//
// Python mapping: `tle.dsa.alloc([rows,32], dtype=uint32, UB)` creates the
// caller-owned arena; `tle.dsa.subview(arena, [row,0], [height,32], [1,1])`
// defines each row-major view; `tle.dsa.to_tensor(view, writable=...)`
// materialises the descriptor (`writable=True` for mutated outputs), and
// `tle_raw.call`/`raw.call` with `output_indices=[i]` returns a tensor over
// that operand. Python extracts only the packed result prefix with
// `extract_slice` (for example 264 of 584 octo rows); the remainder is
// scratch. Standalone tensors and GM block pointers may be passed directly.
//
// Entry points (shared translation unit used by raw_inverse_dual.py,
// wide_ascend.py and fused_scan_safe_ascend.py; keep entry names and mailbox
// layouts synchronized across all three modules):
//   - `_mlir_ciface_raw_inverse32_outer_octo`: 8-chain inverse for 4 tiles per
//     CTA, Python dialect `_raw_inverse32_outer_octo` -> `_octo_inverse_quad`
//     -> `_inverse64_rawdiag_octo[_ad]_kernel`. Arena [872,32]: A stack rows
//     0..127, D 128..255, eye 256..287, out 288..871 (584 rows = 264 result +
//     128 two-bank broadcast + 192 column scratch); Python extracts the 264
//     result rows as (4,2,33,32).
//   - `_mlir_ciface_wave_bf/fp/w2/late_bf`: wavefront inverse of 8 jobs per
//     CTA (4 per AIV) from GM FP32 `l` [jobs,64,64]. Python dialects `_bf`,
//     `_fp`, `_bf_late` in raw_inverse_dual.py (`_pipe_group`, `_raw_pipe_group`,
//     `launch_pipe_group`, `launch_raw_pipe_group`, consumed by
//     fused_scan_ascend.py and fused_scan_safe_ascend.py) and `_wave_w2` in
//     wide_ascend.py (`_wide2_wave_group`, `launch_wide2_wave`). UB `mem`
//     [872,32]: stack rows 0..255 hold four A then four D 32x32 blocks (words
//     0..4095 become 8x512-word converted halfword pairs), packed result
//     starts at word 9216 (row 288; 8x1032-word blocks + 192-word gap = 264
//     rows), followed by two 2048-word broadcast banks (128 rows) and 6144
//     column words (192 rows); rows 256..287 are an unused gap.
//   - `_mlir_ciface_wave_pre_fp`: FP16 wave inverse with four A and four D
//     diagonal blocks preloaded as 32x32 UB tiles. Python dialect `_fp_pre`
//     in fused_scan_safe_ascend.py passes an arena of at least 712 rows,
//     starting with 4096 conversion words before the inverse data.
//   - `_mlir_ciface_wide2_prefix32`: in-place [64,32] inclusive prefix over
//     token rows (SIMD lanes are heads), Python dialect `_prefix32` in
//     wide_ascend.py (`_wide2_packed_factor`); canonicalizes signed zeros.
//
// Wave mailbox constants and sign/conversion invariants
// -----------------------------------------------------
//   - 8 jobs/wave (4 per AIV), 20 persistent programs, 2 slots/program =
//     16 job slots/core. DIAG scratch is `_WAVE_DIAG_FLOATS =
//     20*16*2*33*32` FP32; each job uses 2112 floats (A at +0, D at +1056,
//     1056 = 33*32 pitch; wave stores 32x32 at that pitch leaving row 32
//     untouched). `_store_wave` (shared from raw_inverse_dual.py) extracts
//     packed FP32 from word 9216 with 129-row block
//     pitch (8 padding words/block), and converted halfword pairs from words
//     0..4095. Cross-core tokens: vector->cube 0 (MTE3/MTE2) after store,
//     cube->vector 1 (FIX/MTE2) after Schur dots.
//   - Batched inverse entries receive already-negated strict-lower blocks
//     (-L; octo can receive them pre-negated via `L_NEGATED=True`) and return
//     positive A/D inverses in FP32. Wave entries read positive L and negate
//     it in UB before the recurrence. `wave_bf/fp` convert positive A/D
//     to BF16/FP16 pairs in the stack for diagonal quadrants, then negate
//     FP32 A blocks in DIAG so Cube's D@C@(-A) yields the negative lower-left
//     block. `wave_w2` returns early with FP32 A positive and D negated (no
//     conversion, no A negation); the wide2 tail negates D back for the
//     bottom-right diagonal while Cube stores (-D)@C@A directly to OUT.
//     `wave_late_bf` converts positive A/D to BF16 and skips the FP32 A
//     negation; the W64 vector tail negates the lower-left block after both
//     Schur dots. Byte reinterpretation stays in Python (`_store_wave`/tail).
//
// Compile/link constraints
// ------------------------
//   - C++17 (`if constexpr`, `static_assert`, template helpers) with only
//     `<stdint.h>` included. `RawMemRef` is intentionally local to this
//     translation unit: do not add FlagTree/AscendC headers or external
//     shared declarations.
//   - Entry points are `extern "C"` `_mlir_ciface_*` device symbols emitted
//     for the Raw dialect. Synchronization uses device primitives only:
//     `PIPE_V` barriers around UB vector work, `PIPE_ALL` for wave staging,
//     and `LIB_EVENT_ID0` (`EVENT_ID7`) for the LateSign MTE3->MTE2 and
//     MTE2->PIPE_V handshake. No host code, allocation or external runtime
//     symbols.
//
// Ranked memref descriptor used by the MLIR C interface. Keeping the ABI
// local avoids depending on FlagTree's optional AscendC template headers.
template <typename T, int Rank>
struct RawMemRef {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[Rank];
  int64_t strides[Rank];
};

#define __aiv__ [aicore]
#define LIB_EVENT_ID0 EVENT_ID7

#define INTRINSIC(NAME, ...) NAME(__VA_ARGS__)
#define INTRINSIC_NO_ARGS(NAME) NAME()

extern "C" {
__aiv__ void _mlir_ciface_raw_inverse32_outer_octo(
    RawMemRef<__ubuf__ uint32_t, 2> *a,
    RawMemRef<__ubuf__ uint32_t, 2> *d,
    RawMemRef<__ubuf__ uint32_t, 2> *eye,
    RawMemRef<__ubuf__ uint32_t, 2> *out) {
  __ubuf__ float *identity = (__ubuf__ float *)(eye->aligned + eye->offset);
  __ubuf__ float *inverse = (__ubuf__ float *)(out->aligned + out->offset);
  // Arena (rows): inputs 256, eye 32, result 264, banks 128, columns 192.
  if (a->offset != 0 || d->offset != 4096 || eye->offset != 8192 ||
      out->offset != 9216 || a->strides[0] != 32 || d->strides[0] != 32 ||
      eye->strides[0] != 32 || out->strides[0] != 32 ||
      a->strides[1] != 1 || d->strides[1] != 1 ||
      eye->strides[1] != 1 || out->strides[1] != 1 ||
      a->sizes[0] != 128 || d->sizes[0] != 128 ||
      eye->sizes[0] != 32 || out->sizes[0] != 584 ||
      a->sizes[1] != 32 || d->sizes[1] != 32 ||
      eye->sizes[1] != 32 || out->sizes[1] != 32) {
    trap();
    return;
  }

  __ubuf__ float *inverse_a0 = inverse + 0;
  __ubuf__ float *inverse_d0 = inverse + 1056;
  __ubuf__ float *inverse_a1 = inverse + 2112;
  __ubuf__ float *inverse_d1 = inverse + 3168;
  __ubuf__ float *inverse_a2 = inverse + 4224;
  __ubuf__ float *inverse_d2 = inverse + 5280;
  __ubuf__ float *inverse_a3 = inverse + 6336;
  __ubuf__ float *inverse_d3 = inverse + 7392;

  // First 16 columns: all 8 * 32 rows. Last 16 columns:
  // advance by 32 rows each repeat, reading only rows 16..31.
  __ubuf__ uint32_t *cols = (__ubuf__ uint32_t *)(inverse + 12544);
  #pragma unroll
  for (int block = 0; block < 2; ++block) {
    // Each source is a separate 128-row operand. Never step from A into D.
    __ubuf__ uint32_t *stack = block ? d->aligned + d->offset : a->aligned + a->offset;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint64_t src[16], dst[16];
      const int height = p < 2 ? 256 : 128;
      const int off = p < 2 ? p * 2048 : 4096 + (p - 2) * 1024;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        src[j] = (uint64_t)(stack + (p < 2 ? 0 : 512) + p * 8 + j * 32);
        dst[j] = (uint64_t)(cols + off + block * (height / 2)
                            + (j >> 1) * height + (j & 1) * 8);
      }
      set_va_reg_sb(VA2, src);
      set_va_reg_sb(VA3, src + 8);
      set_va_reg_sb(VA0, dst);
      set_va_reg_sb(VA1, dst + 8);
      if (p < 2) scatter_vnchwconv_b32(VA0, VA2, 8, 2, 64);
      else scatter_vnchwconv_b32(VA0, VA2, 4, 2, 128);
    }
  }
  // Keep the ABI and the caller-owned arena. Two banks of eight disjoint
  // 32 x 8 broadcast buffers start immediately after the packed result;
  // column i is prefetched into the opposite bank while step i+1 runs, so
  // the recurrence needs only one PIPE_V barrier per step.
  INTRINSIC_NO_ARGS(set_mask_count);
  INTRINSIC(set_vector_mask, 0, 1024);
  INTRINSIC(vadds, inverse_a0, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d0, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a1, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d1, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a2, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d2, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a3, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d3, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC_NO_ARGS(set_mask_norm);
  INTRINSIC(set_vector_mask, 0, static_cast<uint64_t>(0xffffffffULL));
  INTRINSIC(vbrcb, (__ubuf__ uint32_t *)(inverse + 8448), cols, 1, 8, 32);
  INTRINSIC(pipe_barrier, PIPE_V);
  // No consumer reads padding; initialize all eight final rows in one op.
  INTRINSIC(vector_dup, inverse + 1024, 0.0f, 8, 1, 0, 132, 0);
  #pragma unroll
  for (int half_id = 0; half_id < 2; ++half_id) {
    const int nrow = half_id == 0 ? 32 : 16;
    for (int i = 16 * half_id + 1; i <= 16 + 15 * half_id; ++i) {
      __ubuf__ float *br = inverse + 8448 + ((i - 1) & 1) * 2048
                          + (i - half_id * 16) * 8;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int chain = (k >> 1) + 4 * (k & 1);
        __ubuf__ float *cur = inverse + 1056 * k + i * 32;
        INTRINSIC(vmla, cur, br + chain * nrow * 8, cur - 32,
                  32 - i, 1, 0, 1, 4, 1, 0);
      }
      if (i < 31) {
        __ubuf__ uint32_t *next = (__ubuf__ uint32_t *)(inverse + 8448 + (i & 1) * 2048);
        if (i < 16) INTRINSIC(vbrcb, next, cols + i * 256, 1, 8, 32);
        else INTRINSIC(vbrcb, next, cols + 4096 + (i - 16) * 128, 1, 8, 16);
      }
      INTRINSIC(pipe_barrier, PIPE_V);
    }
  }
  INTRINSIC_NO_ARGS(set_mask_norm);
  INTRINSIC(set_vector_mask, static_cast<uint64_t>(-1),
            static_cast<uint64_t>(-1));
  INTRINSIC(pipe_barrier, PIPE_V);
}
}

// Advance 8 independent 32x32 lower-triangular Raw inverses (4 64x64
// tiles, A/D diagonal blocks each) at the same recurrence index. The GM
// input tile is read-only; eye and the eight packed outputs/work sets are
// disjoint views into the caller-owned UB arena, so all chains share every
// PIPE_V barrier.
static __aiv__ __attribute__((always_inline)) bool tile32_ok(
    RawMemRef<__ubuf__ float,2> *v) {
  return v->sizes[0] == 32 && v->sizes[1] == 32 &&
         v->strides[0] == 32 && v->strides[1] == 1;
}

static __aiv__ __attribute__((always_inline)) bool arena_ok(
    RawMemRef<__ubuf__ uint32_t,2> *v, int rows) {
  return v->sizes[0] == rows && v->sizes[1] == 32 &&
         v->strides[0] == 32 && v->strides[1] == 1;
}

template<bool BF, bool Wide = false, bool LateSign = false>
__aiv__ __attribute__((always_inline)) void wave(
    RawMemRef<__gm__ float,2> *l,
    RawMemRef<__ubuf__ float,2> *eye,
    RawMemRef<__ubuf__ uint32_t,2> *mem) {
  if (!arena_ok(mem, 872) || !tile32_ok(eye) ||
      l->sizes[0] < 512 || l->sizes[1] < 64 ||
      l->strides[0] != 64 || l->strides[1] != 1) {
    trap();
    return;
  }
  const int t = get_subblockid() * 4;
  __gm__ float *in = l->aligned + l->offset + t * 4096;
  __ubuf__ uint32_t *stack = mem->aligned + mem->offset;
  __ubuf__ float *identity = eye->aligned + eye->offset;
  __ubuf__ float *inverse = (__ubuf__ float *)(stack + 9216);
  if constexpr (LateSign) {
    set_flag(PIPE_MTE3, PIPE_MTE2, LIB_EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, LIB_EVENT_ID0);
  } else {
    pipe_barrier(PIPE_ALL);
  }
  #pragma unroll
  for (int k=0;k<4;k++) {
    copy_gm_to_ubuf_align_b32(stack+k*1024, in+k*4096, 0,32,128,0,0,128,0);
    copy_gm_to_ubuf_align_b32(stack+4096+k*1024, in+k*4096+2080, 0,32,128,0,0,128,0);
  }
  if constexpr (LateSign) {
    set_flag(PIPE_MTE2, PIPE_V, LIB_EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, LIB_EVENT_ID0);
  } else {
    pipe_barrier(PIPE_ALL);
  }
  set_mask_norm();
  set_vector_mask((uint64_t)-1,(uint64_t)-1);
  vmuls((__ubuf__ float *)stack, (__ubuf__ float *)stack, -1.0f, 128, 1,1,8,8);
  pipe_barrier(PIPE_V);
  __ubuf__ float *inverse_a0 = inverse + 0;
  __ubuf__ float *inverse_d0 = inverse + 1032;
  __ubuf__ float *inverse_a1 = inverse + 2064;
  __ubuf__ float *inverse_d1 = inverse + 3096;
  __ubuf__ float *inverse_a2 = inverse + 4128;
  __ubuf__ float *inverse_d2 = inverse + 5160;
  __ubuf__ float *inverse_a3 = inverse + 6192;
  __ubuf__ float *inverse_d3 = inverse + 7224;

  // First 16 columns: all 8 * 32 rows. Last 16 columns:
  // advance by 32 rows each repeat, reading only rows 16..31.
  __ubuf__ uint32_t *cols = (__ubuf__ uint32_t *)(inverse + 12544);
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint64_t src[16], dst[16];
    const int height = p < 2 ? 256 : 128;
    const int off = p < 2 ? p * 2048 : 4096 + (p - 2) * 1024;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      // Each transpose repeat emits two rows of eight A,D pairs in
      // packed inverse order. The next repeat advances by two rows.
      const int slot = j & 7;
      const int chain = (slot >> 1) + 4 * (slot & 1);
      src[j] = (uint64_t)(stack + chain * 1024 + (p < 2 ? 0 : 512)
                          + p * 8 + (j >> 3) * 32);
      dst[j] = (uint64_t)(cols + off + (j >> 1) * height + (j & 1) * 8);
    }
    set_va_reg_sb(VA2, src);
    set_va_reg_sb(VA3, src + 8);
    set_va_reg_sb(VA0, dst);
    set_va_reg_sb(VA1, dst + 8);
    if (p < 2) scatter_vnchwconv_b32(VA0, VA2, 16, 2, 8);
    else scatter_vnchwconv_b32(VA0, VA2, 8, 2, 8);
  }
  // Two banks of eight 32x8 broadcast buffers follow the packed result
  // (192-word gap). Alternating banks lets each step issue one vmla and one
  // vbrcb with a single PIPE_V barrier per step.
  INTRINSIC_NO_ARGS(set_mask_count);
  INTRINSIC(set_vector_mask, 0, 1024);
  INTRINSIC(vadds, inverse_a0, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d0, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a1, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d1, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a2, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d2, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a3, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d3, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC_NO_ARGS(set_mask_norm);
  INTRINSIC(set_vector_mask, static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  INTRINSIC(vbrcb, (__ubuf__ uint32_t *)(inverse + 8448), cols + 8, 1, 8, 31);
  INTRINSIC(pipe_barrier, PIPE_V);
  // Odd 129-block pitch distributes a repeat across UB banks; the 129th
  // 8-word row per block is padding dropped by _store_wave. At pivot i-1
  // every column >= i of that row is still +0, so skip only complete zero
  // panels: those accumulators still hold their initial identity value.
  // All live FMAs keep increasing pivot order.
  #pragma unroll
  for (int panel = 0; panel < 4; ++panel) {
    for (int i = 8 * panel + 1; i <= (panel == 3 ? 31 : 8 * (panel + 1)); ++i) {
      __ubuf__ float *br = inverse + 8448 + ((i - 1) & 1) * 2048;
      #pragma unroll
      for (int group = 0; group <= panel; ++group) {
        __ubuf__ float *cur = inverse + i * 32 + group * 8;
        INTRINSIC(vmla, cur, br, cur - 32, 32 - i, 129, 1, 129, 4, 8, 0);
      }
      if (i < 31) {
        __ubuf__ uint32_t *next = (__ubuf__ uint32_t *)(inverse + 8448 + (i & 1) * 2048);
        if (i < 16) INTRINSIC(vbrcb, next, cols + i * 256 + (i + 1) * 8, 1, 8, 31 - i);
        else INTRINSIC(vbrcb, next, cols + 4096 + (i - 16) * 128 + (i - 15) * 8, 1, 8, 31 - i);
      }
      INTRINSIC(pipe_barrier, PIPE_V);
    }
  }
  if constexpr (LateSign) {
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  } else {
    pipe_barrier(PIPE_ALL);
  }
  // Wide2 returns FP32 blocks to the Triton tail with the D blocks
  // negated, so Cube's (-D)@C@A Schur product is the negative lower-left
  // block and can be stored directly to OUT.  The tail negates the D blocks
  // back when writing the diagonal quadrants.
  if constexpr (Wide) {
    if constexpr (LateSign) pipe_barrier(PIPE_ALL);
    vmuls(inverse_d0, inverse_d0, -1.0f, 16, 1,1,8,8);
    vmuls(inverse_d1, inverse_d1, -1.0f, 16, 1,1,8,8);
    vmuls(inverse_d2, inverse_d2, -1.0f, 16, 1,1,8,8);
    vmuls(inverse_d3, inverse_d3, -1.0f, 16, 1,1,8,8);
    pipe_barrier(PIPE_ALL);
    return;
  }
  #pragma unroll
  for (int k=0;k<8;k++) {
    if constexpr (BF)
      vconv_f322bf16r((__ubuf__ bfloat16_t *)stack+k*1024, inverse+k*1032, 16,1,1,4,8);
    else
      vconv_f322f16r((__ubuf__ half *)stack+k*1024, inverse+k*1032, 16,1,1,4,8);
  }
  pipe_barrier(PIPE_V);
  // The W64 tail negates the lower-left block after both Schur dots.
  if constexpr (LateSign) return;
  // DIAG is FP32 scratch consumed only by the cube Schur dots. Negate A in
  // the FP32 inverse blocks so D @ C @ (-A) carries the required lower-left
  // sign; the converted stack above still carries positive A and D to OUT.
  vmuls(inverse_a0, inverse_a0, -1.0f, 16, 1,1,8,8);
  vmuls(inverse_a1, inverse_a1, -1.0f, 16, 1,1,8,8);
  vmuls(inverse_a2, inverse_a2, -1.0f, 16, 1,1,8,8);
  vmuls(inverse_a3, inverse_a3, -1.0f, 16, 1,1,8,8);
  pipe_barrier(PIPE_ALL);
}
extern "C" __aiv__ void _mlir_ciface_wave_bf(
    RawMemRef<__gm__ float,2> *l,
    RawMemRef<__ubuf__ float,2> *eye,
    RawMemRef<__ubuf__ uint32_t,2> *mem) {
  wave<true>(l,eye,mem);
}
extern "C" __aiv__ void _mlir_ciface_wave_fp(
    RawMemRef<__gm__ float,2> *l,
    RawMemRef<__ubuf__ float,2> *eye,
    RawMemRef<__ubuf__ uint32_t,2> *mem) {
  wave<false>(l,eye,mem);
}
extern "C" __aiv__ void _mlir_ciface_wave_w2(
    RawMemRef<__gm__ float,2> *l,
    RawMemRef<__ubuf__ float,2> *eye,
    RawMemRef<__ubuf__ uint32_t,2> *mem) {
  wave<false, true>(l,eye,mem);
}
extern "C" __aiv__ void _mlir_ciface_wave_late_bf(
    RawMemRef<__gm__ float,2> *l,
    RawMemRef<__ubuf__ float,2> *eye,
    RawMemRef<__ubuf__ uint32_t,2> *mem) {
  wave<true, false, true>(l,eye,mem);
}

// Preloaded variant: the four A and four D 32x32 scaled diagonal blocks are
// supplied directly as separate [32,32] row-major UB tensors (A0..A3,D0..D3),
// so the eight GM->UB copies are skipped. The workspace memref starts with a
// 4096-word FP16 conversion buffer followed by the unchanged inverse layout.
extern "C" __aiv__ void _mlir_ciface_wave_pre_fp(
    RawMemRef<__ubuf__ float,2> *a0,
    RawMemRef<__ubuf__ float,2> *a1,
    RawMemRef<__ubuf__ float,2> *a2,
    RawMemRef<__ubuf__ float,2> *a3,
    RawMemRef<__ubuf__ float,2> *d0,
    RawMemRef<__ubuf__ float,2> *d1,
    RawMemRef<__ubuf__ float,2> *d2,
    RawMemRef<__ubuf__ float,2> *d3,
    RawMemRef<__ubuf__ float,2> *eye,
    RawMemRef<__ubuf__ uint32_t,2> *mem) {
  if (!arena_ok(mem, 712) || !tile32_ok(eye) || !tile32_ok(a0) ||
      !tile32_ok(a1) || !tile32_ok(a2) || !tile32_ok(a3) ||
      !tile32_ok(d0) || !tile32_ok(d1) || !tile32_ok(d2) ||
      !tile32_ok(d3)) {
    trap();
    return;
  }
  __ubuf__ uint32_t *conv = mem->aligned + mem->offset;
  __ubuf__ float *identity = eye->aligned + eye->offset;
  __ubuf__ float *inverse = (__ubuf__ float *)(conv + 4096);
  __ubuf__ float *chain_ptr[8];
  chain_ptr[0] = a0->aligned + a0->offset;
  chain_ptr[1] = a1->aligned + a1->offset;
  chain_ptr[2] = a2->aligned + a2->offset;
  chain_ptr[3] = a3->aligned + a3->offset;
  chain_ptr[4] = d0->aligned + d0->offset;
  chain_ptr[5] = d1->aligned + d1->offset;
  chain_ptr[6] = d2->aligned + d2->offset;
  chain_ptr[7] = d3->aligned + d3->offset;
  pipe_barrier(PIPE_ALL);
  set_mask_norm();
  set_vector_mask((uint64_t)-1,(uint64_t)-1);
  __ubuf__ float *inverse_a0 = inverse + 0;
  __ubuf__ float *inverse_d0 = inverse + 1032;
  __ubuf__ float *inverse_a1 = inverse + 2064;
  __ubuf__ float *inverse_d1 = inverse + 3096;
  __ubuf__ float *inverse_a2 = inverse + 4128;
  __ubuf__ float *inverse_d2 = inverse + 5160;
  __ubuf__ float *inverse_a3 = inverse + 6192;
  __ubuf__ float *inverse_d3 = inverse + 7224;

  __ubuf__ uint32_t *cols = (__ubuf__ uint32_t *)(inverse + 12544);
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint64_t src[16], dst[16];
    const int height = p < 2 ? 256 : 128;
    const int off = p < 2 ? p * 2048 : 4096 + (p - 2) * 1024;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int slot = j & 7;
      const int chain = (slot >> 1) + 4 * (slot & 1);
      src[j] = (uint64_t)(chain_ptr[chain] + (p < 2 ? 0 : 512)
                          + p * 8 + (j >> 3) * 32);
      dst[j] = (uint64_t)(cols + off + (j >> 1) * height + (j & 1) * 8);
    }
    set_va_reg_sb(VA2, src);
    set_va_reg_sb(VA3, src + 8);
    set_va_reg_sb(VA0, dst);
    set_va_reg_sb(VA1, dst + 8);
    if (p < 2) scatter_vnchwconv_b32(VA0, VA2, 16, 2, 8);
    else scatter_vnchwconv_b32(VA0, VA2, 8, 2, 8);
  }
  // Negating after the value-preserving transpose matches the original
  // pre-transpose vmuls(-1) on the 6144 live words exactly.
  pipe_barrier(PIPE_V);
  vmuls((__ubuf__ float *)cols, (__ubuf__ float *)cols, -1.0f, 96, 1,1,8,8);
  INTRINSIC_NO_ARGS(set_mask_count);
  INTRINSIC(set_vector_mask, 0, 1024);
  INTRINSIC(vadds, inverse_a0, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d0, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a1, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d1, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a2, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d2, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_a3, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, inverse_d3, identity, 0.0f, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC_NO_ARGS(set_mask_norm);
  INTRINSIC(set_vector_mask, static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  INTRINSIC(vbrcb, (__ubuf__ uint32_t *)(inverse + 8448), cols + 8, 1, 8, 31);
  INTRINSIC(pipe_barrier, PIPE_V);
  #pragma unroll
  for (int panel = 0; panel < 4; ++panel) {
    for (int i = 8 * panel + 1; i <= (panel == 3 ? 31 : 8 * (panel + 1)); ++i) {
      __ubuf__ float *br = inverse + 8448 + ((i - 1) & 1) * 2048;
      #pragma unroll
      for (int group = 0; group <= panel; ++group) {
        __ubuf__ float *cur = inverse + i * 32 + group * 8;
        INTRINSIC(vmla, cur, br, cur - 32, 32 - i, 129, 1, 129, 4, 8, 0);
      }
      if (i < 31) {
        __ubuf__ uint32_t *next = (__ubuf__ uint32_t *)(inverse + 8448 + (i & 1) * 2048);
        if (i < 16) INTRINSIC(vbrcb, next, cols + i * 256 + (i + 1) * 8, 1, 8, 31 - i);
        else INTRINSIC(vbrcb, next, cols + 4096 + (i - 16) * 128 + (i - 15) * 8, 1, 8, 31 - i);
      }
      INTRINSIC(pipe_barrier, PIPE_V);
    }
  }
  pipe_barrier(PIPE_ALL);
  #pragma unroll
  for (int k=0;k<8;k++) {
    vconv_f322f16r((__ubuf__ half *)conv+k*1024, inverse+k*1032, 16,1,1,4,8);
  }
  pipe_barrier(PIPE_V);
  vmuls(inverse_a0, inverse_a0, -1.0f, 16, 1,1,8,8);
  vmuls(inverse_a1, inverse_a1, -1.0f, 16, 1,1,8,8);
  vmuls(inverse_a2, inverse_a2, -1.0f, 16, 1,1,8,8);
  vmuls(inverse_a3, inverse_a3, -1.0f, 16, 1,1,8,8);
  pipe_barrier(PIPE_ALL);
}

// Same four 16-element trees and serial carry as Ascend910B4's 1-D
// triton_cumsum<float,64>. Lanes are heads, never different time steps.
extern "C" __aiv__ void _mlir_ciface_wide2_prefix32(
    RawMemRef<__ubuf__ uint32_t, 2> *packed) {
  if (packed->sizes[0] != 64 || packed->sizes[1] != 32 ||
      packed->strides[0] != 32 || packed->strides[1] != 1) {
    trap();
    return;
  }
  __ubuf__ float *x = (__ubuf__ float *)(packed->aligned + packed->offset);
  set_mask_norm();
  set_vector_mask(0, static_cast<uint64_t>(0xffffffffULL));
  // Wait for the producer's in-place UB write before reading the prefix.
  pipe_barrier(PIPE_V);
  // Each right subtree gets the inclusive last value of its left subtree.
  // Repeats span disjoint subtrees, with row stride 4 (32-byte blocks).
  #pragma unroll
  for (int d = 1; d < 16; d *= 2) {
    #pragma unroll
    for (int j = 0; j < d; ++j) {
      __ubuf__ float *dst = x + (d + j) * 32;
      vadd(dst, x + (d - 1) * 32, dst, 32 / d, 1, 1, 1,
           8 * d, 8 * d, 8 * d);
    }
    pipe_barrier(PIPE_V);
  }
  // Canonicalize signed zeros after the tree reduction, matching the
  // reference inclusive prefix.
  vadds(x, x, 0.0f, 16, 1, 1, 4, 4);
  pipe_barrier(PIPE_V);
  #pragma unroll
  for (int group = 1; group < 4; ++group) {
    __ubuf__ float *dst = x + group * 512;
    vadd(dst, dst - 32, dst, 16, 1, 1, 1, 4, 0, 4);
    pipe_barrier(PIPE_V);
  }
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}
