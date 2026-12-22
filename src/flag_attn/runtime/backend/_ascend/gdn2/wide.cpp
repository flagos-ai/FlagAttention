// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// TLE-Raw device functions for Ascend 910B. The launch and ABI are owned by
// @dialect(name="cann") in _wide.py. There is one AIC and two AIVs per group.
// Scores, the inverse accumulator, U, residual and state use FP32.
template <typename T>
struct Tensor {
    __gm__ T *base;
    __gm__ T *aligned;
    long offset, size, stride;
};

#define LOCAL __aicore__ __attribute__((always_inline)) inline
#define EXPORT extern "C" __aicore__ __attribute__((always_inline))
#define SYNC(x, y) do {                                   \
    set_flag(PIPE_##x, PIPE_##y, EVENT_ID0);              \
    wait_flag(PIPE_##x, PIPE_##y, EVENT_ID0);             \
} while (false)

constexpr int tile = 4096;   // Elements per square tile.
constexpr int scan_stride = 10 * tile;  // FP32 elements per slot.

#define PREP_ARGS(D) Tensor<D> *Q, Tensor<D> *Key, Tensor<D> *Val, Tensor<D> *Gate, \
    Tensor<D> *Erase, Tensor<D> *Gain, Tensor<D> *W, Tensor<D> *Kg,                 \
    Tensor<float> *U, Tensor<D> *Aq, Tensor<float> *G, Tensor<float> *Masks,       \
    Tensor<float> *Work, int B, int T, int H, int V
#define PREP_CALL Q, Key, Val, Gate, Erase, Gain, W, Kg, U, Aq, G, Masks, Work, B, T, H, V

#define SCAN_ARGS(D) Tensor<D> *W, Tensor<D> *Kg, Tensor<float> *U, Tensor<D> *Aq,  \
    Tensor<float> *G, Tensor<float> *Start, Tensor<float> *End, Tensor<D> *Out,      \
    Tensor<float> *Work, int B, int T, int H, int V
#define SCAN_CALL W, Kg, U, Aq, G, Start, End, Out, Work, B, T, H, V

// Split a short tail into single panels only when it fits in one wave.
LOCAL int paired_jobs(int B, int H, int V, int groups) {
    const int pairs = B * H * (V / 128);
    const int tail = pairs % groups;
    return tail * 2 <= groups ? pairs - tail : pairs;
}

struct Task {
    int head, col, count;
    long first;
};

LOCAL Task locate(int index, int paired, int B, int H, int V, int T) {
    const int panels = V / 64;
    const int even = panels & ~1;
    const int divisor = even ? even : 1;
    const int j = index < paired ? 2 * index : index + paired;
    const int limit = B * H * even;
    Task t;
    t.head = j < limit ? j / divisor : j - limit;
    t.col = j < limit ? (j % divisor) * 64 : V - 64;
    t.count = index < paired ? 2 : 1;
    t.first = (long)(t.head / H) * T * H + t.head % H;
    return t;
}

#if defined(__DAV_C220_CUBE__)
LOCAL void product(__cc__ float *dst, __cbuf__ float *a, __cbuf__ float *b, bool init = true) {
    auto ca = (__ca__ float *)0;
    auto cb = (__cb__ float *)0;
    set_fmatrix(0x10040ul);
    set_fmatrix_b(0x10040ul);
    img2colv2_cbuf_to_ca(ca, a, 0x400040ul, 0x40001010101041ul);
    img2colv2_cbuf_to_cb(cb, b, 0x400040ul, 0x40c01010101041ul);
    SYNC(MTE1, M);
    mad(dst, ca, cb, 64, 64, 64, 0, false, false, init);
    SYNC(M, MTE1);
}

// The packed panels are contiguous in K. Keep the common right operand in L0B.
template <int K>
LOCAL void scores(__cc__ float *cc, __cbuf__ float *a) {
    auto ca = (__ca__ float *)0;
    auto cb = (__cb__ float *)0;
    constexpr unsigned long width = static_cast<unsigned long>(K) << 48;
    set_fmatrix(0x10040ul);
    load_cbuf_to_cb(cb, a + 2 * K * 64, 0, K / 2, 1, 0, 0, false, inc);
    for (int j = 0; j < 2; ++j) {
        img2colv2_cbuf_to_ca(ca, a + j * K * 64, 0x400000ul | K, width | 0x1010101041ul);
        SYNC(MTE1, M);
        mad(cc + j * tile, ca, cb, 64, K, 64, 0, false, false, true);
        SYNC(M, MTE1);
    }
}

LOCAL void load_tile(__cbuf__ float *dst, __gm__ float *src) {
    copy_gm_to_cbuf_multi_nd2nz_b32s(dst, src, 0, 1, 64, 64, 0, 64, 64, 1, 1);
}

LOCAL void save_tile(__gm__ float *dst, __cc__ float *src) {
    copy_matrix_cc_to_gm(dst, src, 0, 64, 64, 64, 64, 0, NoQuant, 0, false, true);
}

template <typename D>
LOCAL void write_low(__gm__ D *dst, __cc__ float *src, int pitch) {
    if constexpr (__is_same(D, half))
        copy_matrix_cc_to_gm(dst, src, 0, 64, 64, pitch, 64, 0, F322F16, 0, false, true);
    else
        copy_matrix_cc_to_gm(dst, src, 0, 64, 64, pitch, 64, 0, F322BF16, 0, false, true);
}

LOCAL void retain(__cbuf__ bfloat16_t *dst, __cc__ float *src) {
    copy_matrix_cc_to_cbuf(dst, src, 0, 64, 64, 64, 64, 0, F322BF16, 0, false, false);
}

LOCAL void refine(__cc__ float *dst, __cbuf__ bfloat16_t *a, __cbuf__ bfloat16_t *b, bool init) {
    auto ca = (__ca__ half *)0;
    auto cb = (__cb__ half *)0;
    set_fmatrix(0x10040ul);
    set_fmatrix_b(0x10040ul);
    img2colv2_cbuf_to_ca(ca, (__cbuf__ half *)a, 0x400040ul, 0x40001010101041ul);
    img2colv2_cbuf_to_cb(cb, (__cbuf__ half *)b, 0x400040ul, 0x40c01010101041ul);
    SYNC(MTE1, M);
    mad(dst, (__ca__ bfloat16_t *)ca, (__cb__ bfloat16_t *)cb, 64, 64, 64, 0, false, false, init);
    SYNC(M, MTE1);
}

template <int K, typename D>
LOCAL void prepare(PREP_ARGS(D)) {
    constexpr int key_panels = K / 64;
    constexpr int factors = K == 64 ? 6 : 3 * key_panels;
    const int groups = get_block_num();
    const int block = get_block_idx();
    const int panels = V / 64;
    const int count = (B * (T / 64) * H + groups - 1 - block) / groups;
    auto l1 = (__cbuf__ float *)0;
    auto cc = (__cc__ float *)0;
    set_nd_para(1ul);
    // L1 tiles 0..2 hold the inverse inputs and BF16 operands. Tile 31 holds I.
    load_tile(l1 + 31 * tile, Masks->aligned + 2 * tile);
    pipe_barrier(PIPE_ALL);
    // Prefetch the next score inputs only if they fit alongside the WY operands.
    const bool overlap = 3 + key_panels + panels + 3 * key_panels <= 31;
    auto next = l1 + (31 - 3 * key_panels) * tile;
    const int stride = (factors + key_panels + panels) * tile;
    for (int i = 0; i < count; ++i) {
        const int slot = i % 2;
        const int id = block + i * groups;
        const long row = (long)(id / H) * 64 * H + id % H;
        const long wr = (long)(id / H) * 128 * H + id % H;
        auto tmp = Work->aligned + (block * 2 + slot) * stride;
        if (!overlap || i == 0) {
            if (slot == 0) wait_flag_dev(0); else wait_flag_dev(4);
            for (int j = 0; j < 3 * key_panels; ++j)
                load_tile(l1 + j * tile, tmp + j * tile);
            SYNC(MTE2, MTE1);
        }
        scores<K>(cc, overlap && i > 0 ? next : l1);
        // Reuse the input tiles for the two scores, masked factors and final inverse.
        SYNC(M, FIX);
        save_tile(tmp, cc);
        save_tile(tmp + tile, cc + tile);
        if (slot == 0) ffts_cross_core_sync(PIPE_FIX, 0x121);
        else ffts_cross_core_sync(PIPE_FIX, 0x521);
        pipe_barrier(PIPE_ALL);
        if (slot == 0) wait_flag_dev(2); else wait_flag_dev(6);
        load_tile(l1, tmp + 2 * tile);
        load_tile(l1 + tile, tmp + 3 * tile);
        SYNC(MTE2, MTE1);

        // Fetch the WY operands while the inverse is being formed.
        for (int j = 0; j < key_panels + panels; ++j)
            load_tile(l1 + (3 + j) * tile, tmp + (factors + j) * tile);

        // Accumulate N += N @ P in FP32. Only operands for the next dot use BF16.
        auto power = (__cbuf__ bfloat16_t *)(l1 + 2 * tile);
        auto inv = power + tile;
        product(cc, l1, l1);
        SYNC(M, FIX);
        retain(power, cc);
        product(cc + tile, l1 + tile, l1 + 31 * tile);
        SYNC(M, FIX);
        retain(inv, cc + tile);
        SYNC(FIX, MTE1);
        for (int j = 0; j < 4; ++j) {
            refine(cc + tile, inv, power, false);
            SYNC(M, FIX);
            retain(inv, cc + tile);
            refine(cc, power, power, true);
            SYNC(M, FIX);
            retain(power, cc);
            SYNC(FIX, MTE1);
        }
        refine(cc + tile, inv, power, false);
        SYNC(M, FIX);
        save_tile(tmp + 5 * tile, cc + tile);
        SYNC(FIX, MTE2);
        load_tile(l1 + tile, tmp + 5 * tile);
        SYNC(MTE2, MTE1);
        if (overlap && i + 1 < count) {
            auto src = Work->aligned + (block * 2 + 1 - slot) * stride;
            if (slot == 0) wait_flag_dev(4); else wait_flag_dev(0);
            for (int j = 0; j < 3 * key_panels; ++j)
                load_tile(next + j * tile, src + j * tile);
        }
        for (int j = 0; j < key_panels + panels; ++j) {
            auto dst = cc + (2 + j % 3) * tile;
            product(dst, l1 + tile, l1 + (3 + j) * tile);
            SYNC(M, FIX);
            if (j < key_panels)
                write_low(W->aligned + wr * K + j * 64, dst, H * K);
            else
                copy_matrix_cc_to_gm(U->aligned + row * V + (j - key_panels) * 64,
                                     dst, 0, 64, 64, H * V, 64, 0, NoQuant, 0, false, true);
            if (j % 3 == 2) { SYNC(FIX, M); }
        }
        if (slot == 0) ffts_cross_core_sync(PIPE_FIX, 0x321);
        else ffts_cross_core_sync(PIPE_FIX, 0x721);
        pipe_barrier(PIPE_ALL);
    }
    pipe_barrier(PIPE_ALL);
    set_ffts_base_addr(0ul);
}

template <int K, typename D>
LOCAL void project(__cc__ float *dst, __cbuf__ D *a, __cbuf__ D *b, bool update) {
    auto ca = (__ca__ D *)0;
    auto cb = (__cb__ D *)0;
    // W/QG [64,K] x H [K,64] or KG^T [K,64] x residual [64,64].
    set_fmatrix(0x10040ul);
    // Encode the actual key width in both image dimensions and the L0A load.
    constexpr unsigned long width = static_cast<unsigned long>(K) << 48;
    set_fmatrix_b(update ? 0x10040ul : (0x10000ul | K));
    img2colv2_cbuf_to_ca((__ca__ half *)ca, (__cbuf__ half *)a, (0x400000ul | K),
                        width | (update ? 0x401010101041ul : 0x1010101041ul));
    img2colv2_cbuf_to_cb((__cb__ half *)cb, (__cbuf__ half *)b,
                        update ? 0x400040ul : ((K << 16) | 64ul), 0x40c01010101041ul);
    SYNC(MTE1, M);
    mad(dst, ca, cb, update ? K : 64, update ? 64 : K, 64, 0, false, false, true);
    SYNC(M, MTE1);
}

template <int K, typename D>
LOCAL void fetch(__cbuf__ D *l1, Tensor<D> *W, Tensor<D> *Kg, Task job, int H, int step) {
    const long src = job.first + step * 64 * H;
    auto weights = W->aligned + (src * 2 - job.head % H) * K;
    copy_gm_to_cbuf_multi_nd2nz_b16(l1, weights, 0, 1, 64, K, 0, H*K, 64, 1, 1);
    copy_gm_to_cbuf_multi_nd2nz_b16(l1 + 4 * tile, weights + 64*H*K, 0, 1, 64, K, 0, H*K, 64, 1, 1);
    copy_gm_to_cbuf_multi_nd2nz_b16(l1 + 8 * tile, Kg->aligned + src * K, 0, 1, 64, K, 0, H*K, 64, 1, 1);
}

template <int K, typename D>
LOCAL void scan(SCAN_ARGS(D)) {
    const int groups = get_block_num();
    const int block = get_block_idx();
    const int paired = paired_jobs(B, H, V, groups);
    auto l1 = (__cbuf__ D *)0;
    auto fp = (__cbuf__ float *)(32 * tile * 2);
    auto cc = (__cc__ float *)0;
    set_nd_para(1ul);
    for (int task = block; task < B * H * (V / 64) - paired; task += groups) {
        Task job = locate(task, paired, B, H, V, T);
        fetch<K>(l1, W, Kg, job, H, 0);
        for (int t = 0; t < T / 64; ++t) {
            const long row = job.first + t * 64 * H;
            for (int slot = 0; slot < job.count; ++slot) {
                auto tmp = Work->aligned + (block * 2 + slot) * scan_stride;
                auto state = l1 + (12 + slot * 4) * tile;
                if (slot == 0) wait_flag_dev(0); else wait_flag_dev(4);
                copy_gm_to_cbuf_multi_nd2nz_b16(state, (__gm__ D *)tmp, 0, 1, K, 64, 0, 64, K, 1, 1);
                SYNC(MTE2, MTE1);
                project<K>(cc, l1, state, false);
                SYNC(M, FIX);
                save_tile(tmp + 2 * tile, cc);
                if (slot == 0) ffts_cross_core_sync(PIPE_FIX, 0x121);
                else ffts_cross_core_sync(PIPE_FIX, 0x521);
                project<K>(cc + (1 + slot) * tile, l1 + 4 * tile, state, false);
                SYNC(FIX, M);
            }
            for (int slot = 0; slot < job.count; ++slot) {
                auto tmp = Work->aligned + (block * 2 + slot) * scan_stride;
                auto short_r = l1 + (20 + slot) * tile;
                auto aq = fp + 2 * slot * tile;
                if (slot == 0) wait_flag_dev(2); else wait_flag_dev(6);
                copy_gm_to_cbuf_multi_nd2nz_b16(short_r, (__gm__ D *)(tmp + 4 * tile), 0, 1, 64, 64, 0, 64, 64, 1, 1);
                load_tile(aq, tmp + 5 * tile);
                load_tile(aq + tile, tmp + 3 * tile);
                SYNC(MTE2, MTE1);
                project<K>(cc + 3 * tile, l1 + 8 * tile, short_r, true);
                SYNC(M, FIX);
                copy_matrix_cc_to_gm(tmp + 6 * tile, cc + 3 * tile, 0, 64, K, 64, K, 0, NoQuant, 0, false, true);
                if (slot == 0) ffts_cross_core_sync(PIPE_FIX, 0x321);
                else ffts_cross_core_sync(PIPE_FIX, 0x721);
                // Wait for the last KG read before reusing its L1 storage.
                if (slot + 1 == job.count && t + 1 < T / 64) {
                    SYNC(MTE1, MTE2);
                    fetch<K>(l1, W, Kg, job, H, t + 1);
                }
                auto result = cc + (1 + slot) * tile;
                product(result, aq, aq + tile, false);
                SYNC(M, FIX);
                write_low(Out->aligned + row * V + job.col + slot * 64, result, H * V);
                SYNC(FIX, M);
            }
            pipe_barrier(PIPE_ALL);
        }
    }
    pipe_barrier(PIPE_ALL);
    set_ffts_base_addr(0ul);
}

#elif defined(__DAV_C220_VEC__)
#define VBAR pipe_barrier(PIPE_V)
#define X(i) ((__ubuf__ float *)((i) * 16384))
#define Y(i) ((__ubuf__ D *)((i) * 16384))
#define VF(i) ((__ubuf__ float *)((i) * 8192))
#define VB(i) ((__ubuf__ D *)((i) * 8192))
#define PROD(dst, a, b) vmul(dst, a, b, 64, 1, 1, 1, 8, 8, 8)
#define LOAD(dst, src, pitch) copy_gm_to_ubuf(dst, src, 0, 64, 4, ((pitch) - 64) / 16, 0)
#define SAVE(dst, src, pitch) copy_ubuf_to_gm(dst, src, 0, 64, 4, 0, ((pitch) - 64) / 16)
#define PUT(dst, src) copy_ubuf_to_gm(dst, src, 0, 1, 512, 0, 0)
#define READ_ROWS(dst, src, rows, pitch) copy_gm_to_ubuf(dst, src, 0, rows, 8, ((pitch) - 64) / 8, 0)
#define WRITE_ROWS(dst, src, rows, pitch) copy_ubuf_to_gm(dst, src, 0, rows, 8, 0, ((pitch) - 64) / 8)

template <typename D>
LOCAL void widen(__ubuf__ float *dst, __ubuf__ D *src, int steps) {
    if constexpr (__is_same(D, half))
        vconv_f162f32(dst, src, steps, 1, 1, 8, 4);
    else
        vconv_bf162f32(dst, src, steps, 1, 1, 8, 4);
}

template <typename D>
LOCAL void narrow(__ubuf__ D *dst, __ubuf__ float *src, int steps) {
    if constexpr (__is_same(D, half))
        vconv_f322f16(dst, src, steps, 1, 1, 4, 8);
    else
        vconv_f322bf16r(dst, src, steps, 1, 1, 4, 8);
}

template <int K, typename D>
LOCAL void prepare(PREP_ARGS(D)) {
    constexpr int key_panels = K / 64;
    constexpr int factors = K == 64 ? 6 : 3 * key_panels;
    const int groups = get_block_num();
    const int block = get_block_idx(), sub = get_subblockid();
    const int panels = V / 64;
    const int count = (B * (T / 64) * H + groups - 1 - block) / groups;
    set_vector_mask(-1ul, -1ul);
    for (int iter = 0; iter < count; ++iter) {
        const int slot = iter % 2;
        const int id = block + iter * groups;
        const long row = (long)(id / H) * 64 * H + id % H;
        const long wr = (long)(id / H) * 128 * H + id % H;
        auto tmp = Work->aligned + (block * 2 + slot) * (factors + key_panels + panels) * tile;
        // Each slot has four flags: packed factors, scores, masked factors,
        // and WY complete. Wait only when reusing the same slot.
        if (iter >= 2) {
            if (slot == 0) wait_flag_dev(3); else wait_flag_dev(7);
        }
        // With one K panel, the second AIV must still signal readiness.
        if (sub >= key_panels) {
            if (slot == 0) ffts_cross_core_sync(PIPE_MTE3, 0x21);
            else ffts_cross_core_sync(PIPE_MTE3, 0x421);
        }
        for (int j = sub; j < key_panels; j += 2) {
            const long p = row * K + j * 64;
            LOAD(Y(0), Gate->aligned + p, H * K);
            LOAD(Y(1), Q->aligned + p, H * K);
            LOAD(Y(2), Key->aligned + p, H * K);
            LOAD(Y(3), Erase->aligned + p, H * K);
            SYNC(MTE2, V);
            widen(X(4), Y(0), 64);
            widen(X(5), Y(1), 64);
            widen(X(6), Y(2), 64);
            widen(X(7), Y(3), 64);
            VBAR;
            PROD(X(7), X(7), X(6));
            // Prefix sums in eight independent groups, then carry the
            // preceding group's last row into all eight rows at once.
            for (int i = 1; i < 8; ++i) {
                vadd(X(4) + i * 64, X(4) + (i - 1) * 64, X(4) + i * 64, 8, 1, 1, 1, 64, 64, 64);
                VBAR;
            }
            for (int i = 1; i < 8; ++i) {
                vadd(X(4) + i * 512, X(4) + i * 512 - 64, X(4) + i * 512, 8, 1, 1, 1, 8, 0, 8);
                VBAR;
            }
            auto last = X(4) + 63 * 64;
            vmuls(X(8), last, 1.44269504089f, 1, 1, 1, 8, 8);
            vadd(X(8) + 64, last, X(4), 1, 1, 1, 1, 8, 8, 8);
            VBAR;
            vmuls(X(8) + 64, X(8) + 64, 0.5f, 1, 1, 1, 8, 8);
            VBAR;
            SYNC(V, MTE3);
            copy_ubuf_to_gm(G->aligned + id * K + j * 64, X(8), 0, 1, 8, 0, 0);
            vsub(X(9), X(4), X(8) + 64, 64, 1, 1, 1, 8, 8, 0);
            vsub(X(10), X(8) + 64, X(4), 64, 1, 1, 1, 8, 0, 8);
            vsub(X(11), last, X(4), 64, 1, 1, 1, 8, 0, 8);
            VBAR;
            vexp(X(9), X(9), 64, 1, 1, 8, 8);
            vexp(X(10), X(10), 64, 1, 1, 8, 8);
            vexp(X(11), X(11), 64, 1, 1, 8, 8);
            vexp(X(4), X(4), 64, 1, 1, 8, 8);
            VBAR;
            // Input staging 0..3 is dead after widen. Reuse for FP32 products.
            PROD(X(0), X(5), X(9));
            PROD(X(1), X(7), X(9));
            PROD(X(2), X(6), X(10));
            PROD(X(3), X(7), X(4));
            // Q and K still feed the score writes above. Finish all reads
            // before reusing their UB rows for the recurrent factors.
            VBAR;
            PROD(X(6), X(6), X(11));
            PROD(X(5), X(5), X(4));
            VBAR;
            SYNC(V, MTE3);
            PUT(tmp + j * tile, X(0));
            PUT(tmp + (key_panels + j) * tile, X(1));
            PUT(tmp + (2 * key_panels + j) * tile, X(2));
            if (j + 2 >= key_panels) {
                if (slot == 0) ffts_cross_core_sync(PIPE_MTE3, 0x21);
                else ffts_cross_core_sync(PIPE_MTE3, 0x421);
            }
            PUT(tmp + (factors + j) * tile, X(3));
            // Fold the default query scale into QG before narrowing.
            vmuls(X(5), X(5), K == 64 ? 0.125f : (K == 128 ? 0.08838834764831845f : 0.0625f), 64, 1, 1, 8, 8);
            VBAR;
            narrow(Y(9), X(5), 64);
            narrow(Y(10), X(6), 64);
            SYNC(V, MTE3);
            SAVE(W->aligned + (wr + 64 * H) * K + j * 64, Y(9), H * K);
            SAVE(Kg->aligned + p, Y(10), H * K);
            pipe_barrier(PIPE_ALL);
        }
        for (int j = sub; j < panels; j += 2) {
            LOAD(Y(0), Val->aligned + row * V + j * 64, H * V);
            LOAD(Y(1), Gain->aligned + row * V + j * 64, H * V);
            SYNC(MTE2, V);
            widen(X(2), Y(0), 64);
            widen(X(3), Y(1), 64);
            VBAR;
            PROD(X(2), X(2), X(3));
            SYNC(V, MTE3);
            PUT(tmp + (factors + key_panels + j) * tile, X(2));
            pipe_barrier(PIPE_ALL);
        }
        for (int j = 0; j < 3; ++j)
            copy_gm_to_ubuf(X(j), Masks->aligned + j * tile + sub * 2048, 0, 1, 256, 0, 0);
        if (slot == 0) wait_flag_dev(1); else wait_flag_dev(5);
        copy_gm_to_ubuf(X(3), tmp + sub * 2048, 0, 1, 256, 0, 0);
        copy_gm_to_ubuf(X(4), tmp + tile + sub * 2048, 0, 1, 256, 0, 0);
        SYNC(MTE2, V);
        vmul(X(3), X(3), X(0), 32, 1, 1, 1, 8, 8, 8);
        vmul(X(4), X(4), X(1), 32, 1, 1, 1, 8, 8, 8);
        VBAR;
        vsub(X(5), X(2), X(4), 32, 1, 1, 1, 8, 8, 8);
        narrow(Y(6), X(3), 32);
        SYNC(V, MTE3);
        copy_ubuf_to_gm(tmp + 2 * tile + sub * 2048, X(4), 0, 1, 256, 0, 0);
        copy_ubuf_to_gm(tmp + 3 * tile + sub * 2048, X(5), 0, 1, 256, 0, 0);
        copy_ubuf_to_gm(Aq->aligned + (row + sub * 32 * H) * 64, Y(6), 0, 32, 4, 0, 4 * (H - 1));
        if (slot == 0) ffts_cross_core_sync(PIPE_MTE3, 0x221);
        else ffts_cross_core_sync(PIPE_MTE3, 0x621);
        pipe_barrier(PIPE_ALL);
    }
    if (count >= 1) wait_flag_dev(3);
    if (count >= 2) wait_flag_dev(7);
    pipe_barrier(PIPE_ALL);
    set_ffts_base_addr(0ul);
}

template <int K, typename D>
LOCAL void scan(SCAN_ARGS(D)) {
    constexpr int rows = K / 2;
    constexpr int elements = rows * 64;
    const int groups = get_block_num();
    const int block = get_block_idx(), sub = get_subblockid();
    const int paired = paired_jobs(B, H, V, groups);
    set_vector_mask(-1ul, -1ul);
    for (int task = block; task < B * H * (V / 64) - paired; task += groups) {
        Task job = locate(task, paired, B, H, V, T);
        const long state_base = ((long)job.head * K + sub * rows) * V + job.col;
        // Each AIV owns half the state rows and 32 complete score rows.
        // Do not split a GM row between two writers.
        for (int slot = 0; slot < job.count; ++slot) {
            auto tmp = Work->aligned + (block * 2 + slot) * scan_stride;
            auto h = VF(0) + slot * elements;
            READ_ROWS(h, Start->aligned + state_base + slot * 64, rows, V);
            SYNC(MTE2, V);
            narrow(VB(8), h, rows);
            SYNC(V, MTE3);
            copy_ubuf_to_gm((__gm__ D *)tmp + sub * elements, VB(8), 0, 1, rows * 4, 0, 0);
            if (slot == 0) ffts_cross_core_sync(PIPE_MTE3, 0x21);
            else ffts_cross_core_sync(PIPE_MTE3, 0x421);
            pipe_barrier(PIPE_ALL);
        }
        for (int t = 0; t < T / 64; ++t) {
            const long row = job.first + (t * 64 + sub * 32) * H;
            const int g_row = (job.head / H * (T / 64) + t) * H + job.head % H;
            copy_gm_to_ubuf(VF(16), G->aligned + g_row * K + sub * rows, 0, 1, rows / 8, 0, 0);
            for (int slot = 0; slot < job.count; ++slot) {
                auto tmp = Work->aligned + (block * 2 + slot) * scan_stride;
                READ_ROWS(VF(10), U->aligned + row * V + job.col + slot * 64, 32, H * V);
                copy_gm_to_ubuf(VB(11), Aq->aligned + row * 64, 0, 32, 4, 4 * (H - 1), 0);
                SYNC(MTE2, V);
                widen(VF(12), VB(11), 32);
                SYNC(V, MTE3);
                WRITE_ROWS(tmp + 5 * tile + sub * 2048, VF(12), 32, 64);
                if (slot == 0) {
                    SYNC(MTE2, V);
                    vmuls(VF(16), VF(16), 0.6931471805599453f, (rows + 63) / 64, 1, 1, 8, 8);
                    VBAR;
                    vexp(VF(16), VF(16), (rows + 63) / 64, 1, 1, 8, 8);
                    VBAR;
                    for (int j = 0; j < 8; ++j)
                        vbrcb((__ubuf__ unsigned int *)VF(17) + j * 8,
                              (__ubuf__ unsigned int *)VF(16), 8, 64, rows / 8);
                    VBAR;
                }
                if (slot == 0) wait_flag_dev(1); else wait_flag_dev(5);
                READ_ROWS(VF(13), tmp + 2 * tile + sub * 2048, 32, 64);
                SYNC(MTE2, V);
                vsub(VF(14), VF(10), VF(13), 32, 1, 1, 1, 8, 8, 8);
                VBAR;
                narrow(VB(15), VF(14), 32);
                SYNC(V, MTE3);
                WRITE_ROWS(tmp + 3 * tile + sub * 2048, VF(14), 32, 64);
                copy_ubuf_to_gm((__gm__ D *)(tmp + 4 * tile) + sub * 2048, VB(15), 0, 1, 128, 0, 0);
                if (slot == 0) ffts_cross_core_sync(PIPE_MTE3, 0x221);
                else ffts_cross_core_sync(PIPE_MTE3, 0x621);
                pipe_barrier(PIPE_ALL);
            }
            for (int slot = 0; slot < job.count; ++slot) {
                auto tmp = Work->aligned + (block * 2 + slot) * scan_stride;
                auto h = VF(0) + slot * elements;
                vmul(h, h, VF(17), rows, 1, 1, 1, 8, 8, 8);
                if (slot == 0) wait_flag_dev(3); else wait_flag_dev(7);
                READ_ROWS(VF(10), tmp + 6 * tile + sub * elements, rows, 64);
                SYNC(MTE2, V);
                VBAR;
                vadd(h, h, VF(10), rows, 1, 1, 1, 8, 8, 8);
                if (t + 1 < T / 64) {
                    VBAR;
                    narrow(VB(8), h, rows);
                    SYNC(V, MTE3);
                    copy_ubuf_to_gm((__gm__ D *)tmp + sub * elements, VB(8), 0, 1, rows * 4, 0, 0);
                    if (slot == 0) ffts_cross_core_sync(PIPE_MTE3, 0x21);
                    else ffts_cross_core_sync(PIPE_MTE3, 0x421);
                } else {
                    SYNC(V, MTE3);
                    WRITE_ROWS(End->aligned + state_base + slot * 64, h, rows, V);
                }
                pipe_barrier(PIPE_ALL);
            }
        }
    }
    pipe_barrier(PIPE_ALL);
    set_ffts_base_addr(0ul);
}
#else
#error "GDN2 TLE-Raw requires the 910B cube/vector JIT targets"
#endif

template <typename D>
LOCAL void prepare_by_width(PREP_ARGS(D), int keys) {
    if (keys == 64)
        prepare<64>(PREP_CALL);
    else if (keys == 128)
        prepare<128>(PREP_CALL);
    else
        prepare<256>(PREP_CALL);
}

template <typename D>
LOCAL void scan_by_width(SCAN_ARGS(D), int keys) {
    if (keys == 64)
        scan<64>(SCAN_CALL);
    else if (keys == 128)
        scan<128>(SCAN_CALL);
    else
        scan<256>(SCAN_CALL);
}

#if defined(__DAV_C220_CUBE__)
EXPORT void _mlir_ciface_gdn2_prep_cube_b(PREP_ARGS(bfloat16_t), int keys) {
    prepare_by_width(PREP_CALL, keys);
}
EXPORT void _mlir_ciface_gdn2_prep_cube_h(PREP_ARGS(half), int keys) {
    prepare_by_width(PREP_CALL, keys);
}
EXPORT void _mlir_ciface_gdn2_scan_cube_b(SCAN_ARGS(bfloat16_t), int keys) {
    scan_by_width(SCAN_CALL, keys);
}
EXPORT void _mlir_ciface_gdn2_scan_cube_h(SCAN_ARGS(half), int keys) {
    scan_by_width(SCAN_CALL, keys);
}
#endif
#if defined(__DAV_C220_VEC__)
EXPORT void _mlir_ciface_gdn2_prep_vec_b(PREP_ARGS(bfloat16_t), int keys) {
    prepare_by_width(PREP_CALL, keys);
}
EXPORT void _mlir_ciface_gdn2_prep_vec_h(PREP_ARGS(half), int keys) {
    prepare_by_width(PREP_CALL, keys);
}
EXPORT void _mlir_ciface_gdn2_scan_vec_b(SCAN_ARGS(bfloat16_t), int keys) {
    scan_by_width(SCAN_CALL, keys);
}
EXPORT void _mlir_ciface_gdn2_scan_vec_h(SCAN_ARGS(half), int keys) {
    scan_by_width(SCAN_CALL, keys);
}
#endif
