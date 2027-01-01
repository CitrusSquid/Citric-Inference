// SPDX-License-Identifier: MIT
//
// Q1S (1-bit sign sketch) + exact Q8_0 top-K rescore for NemoChonk MTP draft lm_head.
// Stage 1: scan all vocab rows using a 4-bit nibble LUT in LDS over the first K_sketch
//          elements (default 2048 for V2 -> 65 MiB total, 16 KB LDS LUT; 3072 -> 97 MiB, 24 KB).
// Stage 2: exact Q8_0 dot product on ONLY the shortlisted 2,048 candidate token IDs.
// Unselected logits are set to -1e9f (draft tokens are always verified by target).

#include "q1s-head.cuh"
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

constexpr int Q1S_SHORTLIST_WGS   = 64;
constexpr int Q1S_WAVES_PER_WG    = 8;
constexpr int Q1S_THREADS         = Q1S_WAVES_PER_WG * 32;  // 256
constexpr int Q1S_TOTAL_WAVES     = Q1S_SHORTLIST_WGS * Q1S_WAVES_PER_WG;  // 512
constexpr int Q1S_TOP_PER_WAVE    = 4;
constexpr int Q1S_MAX_CANDS       = Q1S_TOTAL_WAVES * Q1S_TOP_PER_WAVE;    // 2048

struct q1s_head_entry {
    int        device       = -1;
    bool       v2           = false;
    bool       two_stage    = false;
    int        N            = 0;
    int        K            = 0;
    int        K_sketch     = 0;
    int        n_words      = 0;  // K_sketch / 32
    int        n_chunks     = 0;
    int        n_cands      = 0;
    int        n_cands_s1   = 0;
    uint32_t * d_signs      = nullptr;  // V1 layout
    uint2    * d_signs_pair = nullptr;  // V2 layout: [n_chunks][n_words][1024]
    int32_t  * d_col_idx    = nullptr;  // V2 sorted top-energy column indices [K_sketch]
    float    * d_scales     = nullptr;
    int32_t  * d_cands      = nullptr;
    // 2-stage 512+1024 MALL-resident buffers
    uint2    * d_signs_s1   = nullptr;  // [n_chunks][16][1024] (16.0 MiB at N=262144)
    uint32_t * d_signs_s2   = nullptr;  // [N][32] row-major (32.0 MiB at N=262144)
    int32_t  * d_col_idx_s1 = nullptr;  // [512]
    int32_t  * d_col_idx_s2 = nullptr;  // [1024]
    float    * d_scales_s1  = nullptr;  // [N] (1.0 MiB)
    float    * d_scales_s2  = nullptr;  // [N] (1.0 MiB)
    int32_t  * d_cands_s1   = nullptr;  // [Q1S_MAX_T * n_cands_s1]
    float    * d_scores_s1  = nullptr;  // [Q1S_MAX_T * n_cands_s1]
};

static std::mutex g_q1s_mutex;
static std::unordered_map<const void *, q1s_head_entry> g_q1s_heads;

static bool q1s_v2_env() {
    static const bool v = !getenv("STRIX_Q1S_V2") || atoi(getenv("STRIX_Q1S_V2")) != 0;
    return v;
}

static bool q1s_2stage_env() {
    static const bool v = getenv("STRIX_Q1S_2STAGE") && atoi(getenv("STRIX_Q1S_2STAGE")) != 0;
    return v;
}

constexpr int Q1S_2S_K1             = 512;
constexpr int Q1S_2S_W1             = Q1S_2S_K1 / 32;   // 16
constexpr int Q1S_2S_K2             = 1536;
constexpr int Q1S_2S_W2             = Q1S_2S_K2 / 32;   // 48
constexpr int Q1S_2S_TOP_PER_WAVE   = 16;               // 8 waves * 16 = 128 / chunk -> 16384 s1 cands
constexpr int Q1S_2S_FINAL_PER_WAVE = 4;                // 64 blocks * 8 waves * 4 = 2048 final cands
constexpr int Q1S_2S_S2_GRID        = 64;

static int q1s_k_sketch_env() {
    static const int v = [] {
        const char * s = getenv("STRIX_Q1S_K");
        const int def = q1s_v2_env() ? 2048 : 3072;
        if (!s || !*s) return def;
        int k = atoi(s);
        if (k != 1536 && k != 3072 && k != 1024 && k != 2048) return def;
        return k;
    }();
    return v;
}

__device__ __forceinline__ float q1s_wave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float q1s_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ void q1s_insert_top4(
        float score, int32_t id,
        float & v0, int32_t & i0,
        float & v1, int32_t & i1,
        float & v2, int32_t & i2,
        float & v3, int32_t & i3) {
    if (score > v3) {
        if (score > v2) {
            v3 = v2; i3 = i2;
            if (score > v1) {
                v2 = v1; i2 = i1;
                if (score > v0) {
                    v1 = v0; i1 = i0;
                    v0 = score; i0 = id;
                } else {
                    v1 = score; i1 = id;
                }
            } else {
                v2 = score; i2 = id;
            }
        } else {
            v3 = score; i3 = id;
        }
    }
}

// One wave (32 threads) per vocab row r.
static __global__ void __launch_bounds__(32) q1s_build_q8_0_kernel(
        const block_q8_0 * __restrict__ w,
        uint32_t * __restrict__ d_signs,
        float * __restrict__ d_scales,
        int N, int n_blocks_row, int n_words) {
    const int r = (int) blockIdx.x;
    if (r >= N) return;
    const int lane = (int) threadIdx.x;

    const block_q8_0 * row_w = w + (size_t) r * (size_t) n_blocks_row;
    uint32_t * row_s = d_signs + (size_t) r * (size_t) n_words;

    float abs_sum = 0.0f;
    for (int b = lane; b < n_words; b += 32) {
        const block_q8_0 blk = row_w[b];
        const float d = fabsf(__half2float(*(const half *) &blk.d));
        uint32_t mask = 0u;
        int32_t isum = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int32_t q = (int32_t) blk.qs[j];
            if (q >= 0) {
                mask |= (1u << j);
                isum += q;
            } else {
                isum -= q;
            }
        }
        row_s[b] = mask;
        abs_sum += d * (float) isum;
    }

    abs_sum = q1s_wave_sum(abs_sum);
    if (lane == 0) {
        d_scales[r] = abs_sum / (float) (n_words * 32);
    }
}

// Stage 1: build 4-bit nibble LUT in LDS (normalized by max|x| to avoid FP16 overflow),
// then each wave scans its slice of rows and emits its top-4 candidate IDs.
// Layout: s_lut[nib_idx (0..7)][val (0..15)][word_idx (0..N_WORDS-1)]
template <int N_WORDS>
static __global__ void __launch_bounds__(Q1S_THREADS) q1s_shortlist_kernel(
        const uint32_t * __restrict__ d_signs,
        const float * __restrict__ d_scales,
        const float * __restrict__ x,
        int32_t * __restrict__ d_cands,
        int N) {
    // Each word has 8 nibbles (4 bits each).
    __shared__ _Float16 s_lut[8][16][N_WORDS];
    __shared__ float s_x_norm_inv;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    // 1. Find max|x[0..N_WORDS*32-1]| to scale LUT cleanly into FP16 range.
    const int K_s = N_WORDS * 32;
    float local_max = 0.0f;
    for (int i = tid; i < K_s; i += Q1S_THREADS) {
        local_max = fmaxf(local_max, fabsf(x[i]));
    }
    local_max = q1s_wave_max(local_max);
    __shared__ float s_wmax[Q1S_WAVES_PER_WG];
    if (lane == 0) s_wmax[wave] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < Q1S_WAVES_PER_WG; ++w) m = fmaxf(m, s_wmax[w]);
        s_x_norm_inv = (m > 1e-12f) ? (1.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv_m = s_x_norm_inv;

    // 2. Build 4-bit sign-dot LUT for each (nibble_pos k in 0..7, word w in 0..N_WORDS-1).
    const int total_groups = N_WORDS * 8;
    for (int g = tid; g < total_groups; g += Q1S_THREADS) {
        const int w = g >> 3;
        const int k = g & 7;
        const float4 xv = *(const float4 *) (x + g * 4);
        const float x0 = xv.x * inv_m;
        const float x1 = xv.y * inv_m;
        const float x2 = xv.z * inv_m;
        const float x3 = xv.w * inv_m;
        const float s0 = x0 + x1;
        const float d0 = x0 - x1;
        const float s1 = x2 + x3;
        const float d1 = x2 - x3;
        // bit j=1 -> +x_j, bit j=0 -> -x_j
        s_lut[k][ 0][w] = (_Float16) (-s0 - s1);
        s_lut[k][ 1][w] = (_Float16) ( d0 - s1);
        s_lut[k][ 2][w] = (_Float16) (-d0 - s1);
        s_lut[k][ 3][w] = (_Float16) ( s0 - s1);
        s_lut[k][ 4][w] = (_Float16) (-s0 + d1);
        s_lut[k][ 5][w] = (_Float16) ( d0 + d1);
        s_lut[k][ 6][w] = (_Float16) (-d0 + d1);
        s_lut[k][ 7][w] = (_Float16) ( s0 + d1);
        s_lut[k][ 8][w] = (_Float16) (-s0 - d1);
        s_lut[k][ 9][w] = (_Float16) ( d0 - d1);
        s_lut[k][10][w] = (_Float16) (-d0 - d1);
        s_lut[k][11][w] = (_Float16) ( s0 - d1);
        s_lut[k][12][w] = (_Float16) (-s0 + s1);
        s_lut[k][13][w] = (_Float16) ( d0 + s1);
        s_lut[k][14][w] = (_Float16) (-d0 + s1);
        s_lut[k][15][w] = (_Float16) ( s0 + s1);
    }
    __syncthreads();

    // 3. Scan this wave's contiguous slice of vocab rows.
    const int gwave = (int) blockIdx.x * Q1S_WAVES_PER_WG + wave;
    const int rows_per_wave = (N + Q1S_TOTAL_WAVES - 1) / Q1S_TOTAL_WAVES;
    const int r0 = gwave * rows_per_wave;
    const int r1 = min(N, r0 + rows_per_wave);

    float   v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = 0, i1 = 1, i2 = 2, i3 = 3;

    const int n_iters = (N_WORDS + 31) / 32;
    for (int r = r0; r < r1; ++r) {
        const uint32_t * row_s = d_signs + (size_t) r * (size_t) N_WORDS;
        float acc = 0.0f;
#pragma unroll
        for (int it = 0; it < n_iters; ++it) {
            const int w = lane + it * 32;
            if (w < N_WORDS) {
                const uint32_t bits = row_s[w];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t nib = (bits >> (k * 4)) & 0xFu;
                    acc += (float) s_lut[k][nib][w];
                }
            }
        }
        const float dot = q1s_wave_sum(acc);
        if (lane == 0) {
            const float sc = dot * d_scales[r];
            q1s_insert_top4(sc, r, v0, i0, v1, i1, v2, i2, v3, i3);
        }
    }

    if (lane == 0) {
        int32_t * out = d_cands + gwave * Q1S_TOP_PER_WAVE;
        out[0] = i0;
        out[1] = i1;
        out[2] = i2;
        out[3] = i3;
    }
}

// ============================================================================
// V2: Top-energy column selection + word-major adjacent-row-pair uint2 layout
// ============================================================================
constexpr int Q1S_V2_CHUNK_ROWS = 2048;
constexpr int Q1S_V2_CHUNK_PAIRS = Q1S_V2_CHUNK_ROWS / 2;  // 1024
constexpr int Q1S_V2_TOP_PER_CHUNK = 16;
constexpr int Q1S_V2_GRID = 32;
constexpr int Q1S_MAX_T = 8;
constexpr int Q1S_V2_TILE_W = 16;

// One block (8 waves x 32 lanes) per Q8_0 column block (32 columns).
static __global__ void __launch_bounds__(256) q1s_col_energy_q8_0_kernel(
        const block_q8_0 * __restrict__ w,
        float * __restrict__ d_energy,
        int N, int n_blocks_row) {
    const int blk_idx = (int) blockIdx.x;
    const int wave    = (int) threadIdx.x >> 5;
    const int lane    = (int) threadIdx.x & 31;

    float e = 0.0f;
    for (int r = wave; r < N; r += 8) {
        const block_q8_0 * b = w + (size_t) r * (size_t) n_blocks_row + blk_idx;
        const float d = __half2float(*(const half *) &b->d);
        const float v = d * (float) b->qs[lane];
        e = fmaf(v, v, e);
    }
    __shared__ float s_e[8][32];
    s_e[wave][lane] = e;
    __syncthreads();
    if (wave == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += s_e[i][lane];
        d_energy[blk_idx * 32 + lane] = sum;
    }
}

// Build word-major uint2 sign pairs [n_chunks][n_words][1024] for top-energy columns.
// Grid: n_chunks * 4 blocks x 256 threads (1 pair per thread).
static __global__ void __launch_bounds__(256) q1s_build_v2_q8_0_kernel(
        const block_q8_0 * __restrict__ w,
        const int32_t * __restrict__ d_col_idx,
        uint2 * __restrict__ d_signs_pair,
        float * __restrict__ d_scales,
        int N, int n_blocks_row, int n_words, int K_sketch) {
    const int chunk = (int) blockIdx.x >> 2;
    const int p     = ((int) blockIdx.x & 3) * 256 + (int) threadIdx.x;
    const int r0    = chunk * Q1S_V2_CHUNK_ROWS + 2 * p;
    const int r1    = r0 + 1;
    const bool ok0  = r0 < N;
    const bool ok1  = r1 < N;

    const block_q8_0 * row0 = ok0 ? (w + (size_t) r0 * (size_t) n_blocks_row) : nullptr;
    const block_q8_0 * row1 = ok1 ? (w + (size_t) r1 * (size_t) n_blocks_row) : nullptr;
    uint2 * chunk_out = d_signs_pair + (size_t) chunk * (size_t) n_words * (size_t) Q1S_V2_CHUNK_PAIRS;

    float abs0 = 0.0f, abs1 = 0.0f;
    int last_b = -1;
    float d0 = 0.0f, d1 = 0.0f;
    block_q8_0 blk0, blk1;

    for (int wi = 0; wi < n_words; ++wi) {
        const int cbase = wi * 32;
        uint32_t m0 = 0u, m1 = 0u;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int c = d_col_idx[cbase + j];
            const int b = c >> 5;
            const int q = c & 31;
            if (b != last_b) {
                if (ok0) { blk0 = row0[b]; d0 = fabsf(__half2float(*(const half *) &blk0.d)); }
                if (ok1) { blk1 = row1[b]; d1 = fabsf(__half2float(*(const half *) &blk1.d)); }
                last_b = b;
            }
            if (ok0) {
                const int32_t qv0 = (int32_t) blk0.qs[q];
                if (qv0 >= 0) { m0 |= (1u << j); abs0 += d0 * (float) qv0; }
                else          { abs0 -= d0 * (float) qv0; }
            }
            if (ok1) {
                const int32_t qv1 = (int32_t) blk1.qs[q];
                if (qv1 >= 0) { m1 |= (1u << j); abs1 += d1 * (float) qv1; }
                else          { abs1 -= d1 * (float) qv1; }
            }
        }
        chunk_out[(size_t) wi * (size_t) Q1S_V2_CHUNK_PAIRS + p] = make_uint2(m0, m1);
    }

    const float inv_k = 1.0f / (float) K_sketch;
    if (ok0) d_scales[r0] = abs0 * inv_k;
    if (ok1) d_scales[r1] = abs1 * inv_k;
}

__device__ __forceinline__ void q1s_wave_argmax(float & v, int & idx) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off, 32);
        const int   oi = __shfl_xor(idx, off, 32);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

// V2 shortlist: coalesced 8-byte uint2 loads of adjacent row pairs, 8 scores in registers per thread,
// 16 parallel block-max rounds per 2,048-row chunk (zero wave reductions during dot loop).
template <int N_WORDS>
static __global__ void __launch_bounds__(Q1S_THREADS) q1s_shortlist_v2_kernel(
        const uint2 * __restrict__ d_signs_pair,
        const int32_t * __restrict__ d_col_idx,
        const float * __restrict__ d_scales,
        const float * __restrict__ x,
        int32_t * __restrict__ d_cands,
        int N, int n_chunks) {
    __shared__ _Float16 s_lut[N_WORDS][8][16];
    __shared__ float    s_x_norm_inv;
    __shared__ float    s_wmax[Q1S_WAVES_PER_WG];
    __shared__ float    s_bv[Q1S_WAVES_PER_WG];
    __shared__ int      s_bi[Q1S_WAVES_PER_WG];
    __shared__ int      s_win_i;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int K_s  = N_WORDS * 32;

    // 1. Find max|x[selected]|
    float local_max = 0.0f;
    for (int i = tid; i < K_s; i += Q1S_THREADS) {
        local_max = fmaxf(local_max, fabsf(x[d_col_idx[i]]));
    }
    local_max = q1s_wave_max(local_max);
    if (lane == 0) s_wmax[wave] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < Q1S_WAVES_PER_WG; ++w) m = fmaxf(m, s_wmax[w]);
        s_x_norm_inv = (m > 1e-12f) ? (1.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv_m = s_x_norm_inv;

    // 2. Build 4-bit sign-dot LUT once per block from gathered selected x columns.
    const int total_groups = N_WORDS * 8;
    for (int g = tid; g < total_groups; g += Q1S_THREADS) {
        const int w  = g >> 3;
        const int k  = g & 7;
        const int cb = g * 4;
        const float x0 = x[d_col_idx[cb + 0]] * inv_m;
        const float x1 = x[d_col_idx[cb + 1]] * inv_m;
        const float x2 = x[d_col_idx[cb + 2]] * inv_m;
        const float x3 = x[d_col_idx[cb + 3]] * inv_m;
        const float s0 = x0 + x1;
        const float d0 = x0 - x1;
        const float s1 = x2 + x3;
        const float d1 = x2 - x3;
        s_lut[w][k][ 0] = (_Float16) (-s0 - s1);
        s_lut[w][k][ 1] = (_Float16) ( d0 - s1);
        s_lut[w][k][ 2] = (_Float16) (-d0 - s1);
        s_lut[w][k][ 3] = (_Float16) ( s0 - s1);
        s_lut[w][k][ 4] = (_Float16) (-s0 + d1);
        s_lut[w][k][ 5] = (_Float16) ( d0 + d1);
        s_lut[w][k][ 6] = (_Float16) (-d0 + d1);
        s_lut[w][k][ 7] = (_Float16) ( s0 + d1);
        s_lut[w][k][ 8] = (_Float16) (-s0 - d1);
        s_lut[w][k][ 9] = (_Float16) ( d0 - d1);
        s_lut[w][k][10] = (_Float16) (-d0 - d1);
        s_lut[w][k][11] = (_Float16) ( s0 - d1);
        s_lut[w][k][12] = (_Float16) (-s0 + s1);
        s_lut[w][k][13] = (_Float16) ( d0 + s1);
        s_lut[w][k][14] = (_Float16) (-d0 + s1);
        s_lut[w][k][15] = (_Float16) ( s0 + s1);
    }
    __syncthreads();

    // 3. Process chunks owned by this block.
    for (int chunk = (int) blockIdx.x; chunk < n_chunks; chunk += (int) gridDim.x) {
        const uint2 * chunk_signs = d_signs_pair + (size_t) chunk * (size_t) N_WORDS * (size_t) Q1S_V2_CHUNK_PAIRS;
        const int r_base = chunk * Q1S_V2_CHUNK_ROWS;
        float sc[8];

#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int p = tid + pass * Q1S_THREADS;
            const uint2 * col_ptr = chunk_signs + p;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
#pragma unroll 4
            for (int w = 0; w < N_WORDS; ++w) {
                const uint2 bits = col_ptr[(size_t) w * (size_t) Q1S_V2_CHUNK_PAIRS];
                const uint32_t b0 = bits.x;
                const uint32_t b1 = bits.y;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t sh = k * 4;
                    acc0 += (float) s_lut[w][k][(b0 >> sh) & 0xFu];
                    acc1 += (float) s_lut[w][k][(b1 >> sh) & 0xFu];
                }
            }
            const int r0 = r_base + 2 * p;
            const int r1 = r0 + 1;
            sc[2 * pass + 0] = (r0 < N) ? (acc0 * d_scales[r0]) : -1e30f;
            sc[2 * pass + 1] = (r1 < N) ? (acc1 * d_scales[r1]) : -1e30f;
        }

        // 4. Select top-16 rows from this 2,048-row chunk (8 scores per thread in registers).
        int32_t * out = d_cands + chunk * Q1S_V2_TOP_PER_CHUNK;
        for (int rnd = 0; rnd < Q1S_V2_TOP_PER_CHUNK; ++rnd) {
            float mv = sc[0];
            int   mi = 2 * tid;
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                const int pass = j >> 1;
                const int side = j & 1;
                const int id   = 2 * (tid + pass * Q1S_THREADS) + side;
                const float v  = sc[j];
                if (v > mv || (v == mv && id < mi)) {
                    mv = v;
                    mi = id;
                }
            }
            q1s_wave_argmax(mv, mi);
            if (lane == 0) {
                s_bv[wave] = mv;
                s_bi[wave] = mi;
            }
            __syncthreads();
            if (tid == 0) {
                float gv = s_bv[0];
                int   gi = s_bi[0];
#pragma unroll
                for (int w = 1; w < Q1S_WAVES_PER_WG; ++w) {
                    if (s_bv[w] > gv || (s_bv[w] == gv && s_bi[w] < gi)) {
                        gv = s_bv[w];
                        gi = s_bi[w];
                    }
                }
                s_win_i  = gi;
                out[rnd] = r_base + gi;
            }
            __syncthreads();
            const int wi = s_win_i;
            const int wp = wi >> 1;
            if ((wp & (Q1S_THREADS - 1)) == tid) {
                const int slot = (wp >> 8) * 2 + (wi & 1);
                sc[slot] = -1e30f;
            }
        }
    }
}

// Batched V2 shortlist (TB = 2..4): reads d_signs_pair ONCE per tile across all TB tokens
// using a tiled LDS sign-dot LUT (TB * 4 KB LDS, max 16 KB for TB = 4).
template <int N_WORDS, int TB>
static __global__ void __launch_bounds__(Q1S_THREADS) q1s_shortlist_v2_batched_kernel(
        const uint2 * __restrict__ d_signs_pair,
        const int32_t * __restrict__ d_col_idx,
        const float * __restrict__ d_scales,
        const float * __restrict__ x,
        int32_t * __restrict__ d_cands,
        int N, int n_chunks, int n_cands, int K) {
    static_assert(N_WORDS % Q1S_V2_TILE_W == 0, "N_WORDS must be multiple of Q1S_V2_TILE_W");
    __shared__ _Float16 s_lut[TB][Q1S_V2_TILE_W][8][16];
    __shared__ float    s_x_norm_inv[TB];
    __shared__ float    s_wmax[Q1S_WAVES_PER_WG];
    __shared__ float    s_bv[Q1S_WAVES_PER_WG];
    __shared__ int      s_bi[Q1S_WAVES_PER_WG];
    __shared__ int      s_win_i;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int K_s  = N_WORDS * 32;

    // 1. Compute max|x_t[selected]| once per block for each token t in 0..TB-1.
    for (int t = 0; t < TB; ++t) {
        const float * xt = x + (size_t) t * (size_t) K;
        float local_max = 0.0f;
        for (int i = tid; i < K_s; i += Q1S_THREADS) {
            local_max = fmaxf(local_max, fabsf(xt[d_col_idx[i]]));
        }
        local_max = q1s_wave_max(local_max);
        if (lane == 0) s_wmax[wave] = local_max;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
#pragma unroll
            for (int w = 0; w < Q1S_WAVES_PER_WG; ++w) m = fmaxf(m, s_wmax[w]);
            s_x_norm_inv[t] = (m > 1e-12f) ? (1.0f / m) : 0.0f;
        }
        __syncthreads();
    }

    constexpr int TILE_GROUPS = TB * Q1S_V2_TILE_W * 8;

    // 2. Process chunks owned by this block, reading sign pairs ONCE per tile across TB tokens.
    for (int chunk = (int) blockIdx.x; chunk < n_chunks; chunk += (int) gridDim.x) {
        const uint2 * chunk_signs = d_signs_pair + (size_t) chunk * (size_t) N_WORDS * (size_t) Q1S_V2_CHUNK_PAIRS;
        const int r_base = chunk * Q1S_V2_CHUNK_ROWS;
        float sc[TB][8];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
#pragma unroll
            for (int j = 0; j < 8; ++j) sc[t][j] = 0.0f;
        }

        for (int w0 = 0; w0 < N_WORDS; w0 += Q1S_V2_TILE_W) {
            for (int g = tid; g < TILE_GROUPS; g += Q1S_THREADS) {
                const int k  = g & 7;
                const int lw = (g >> 3) & (Q1S_V2_TILE_W - 1);
                const int t  = g / (Q1S_V2_TILE_W * 8);
                const int cb = (w0 + lw) * 32 + k * 4;
                const float inv_m = s_x_norm_inv[t];
                const float * xt = x + (size_t) t * (size_t) K;
                const float x0 = xt[d_col_idx[cb + 0]] * inv_m;
                const float x1 = xt[d_col_idx[cb + 1]] * inv_m;
                const float x2 = xt[d_col_idx[cb + 2]] * inv_m;
                const float x3 = xt[d_col_idx[cb + 3]] * inv_m;
                const float s0 = x0 + x1;
                const float d0 = x0 - x1;
                const float s1 = x2 + x3;
                const float d1 = x2 - x3;
                s_lut[t][lw][k][ 0] = (_Float16) (-s0 - s1);
                s_lut[t][lw][k][ 1] = (_Float16) ( d0 - s1);
                s_lut[t][lw][k][ 2] = (_Float16) (-d0 - s1);
                s_lut[t][lw][k][ 3] = (_Float16) ( s0 - s1);
                s_lut[t][lw][k][ 4] = (_Float16) (-s0 + d1);
                s_lut[t][lw][k][ 5] = (_Float16) ( d0 + d1);
                s_lut[t][lw][k][ 6] = (_Float16) (-d0 + d1);
                s_lut[t][lw][k][ 7] = (_Float16) ( s0 + d1);
                s_lut[t][lw][k][ 8] = (_Float16) (-s0 - d1);
                s_lut[t][lw][k][ 9] = (_Float16) ( d0 - d1);
                s_lut[t][lw][k][10] = (_Float16) (-d0 - d1);
                s_lut[t][lw][k][11] = (_Float16) ( s0 - d1);
                s_lut[t][lw][k][12] = (_Float16) (-s0 + s1);
                s_lut[t][lw][k][13] = (_Float16) ( d0 + s1);
                s_lut[t][lw][k][14] = (_Float16) (-d0 + s1);
                s_lut[t][lw][k][15] = (_Float16) ( s0 + s1);
            }
            __syncthreads();

#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int p = tid + pass * Q1S_THREADS;
                const uint2 * col_ptr = chunk_signs + (size_t) w0 * (size_t) Q1S_V2_CHUNK_PAIRS + p;
#pragma unroll 4
                for (int lw = 0; lw < Q1S_V2_TILE_W; ++lw) {
                    const uint2 bits = col_ptr[(size_t) lw * (size_t) Q1S_V2_CHUNK_PAIRS];
                    const uint32_t b0 = bits.x;
                    const uint32_t b1 = bits.y;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t sh = k * 4;
                        const uint32_t n0 = (b0 >> sh) & 0xFu;
                        const uint32_t n1 = (b1 >> sh) & 0xFu;
#pragma unroll
                        for (int t = 0; t < TB; ++t) {
                            sc[t][2 * pass + 0] += (float) s_lut[t][lw][k][n0];
                            sc[t][2 * pass + 1] += (float) s_lut[t][lw][k][n1];
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Apply row scales and select top-16 rows per token.
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int p = tid + pass * Q1S_THREADS;
            const int r0 = r_base + 2 * p;
            const int r1 = r0 + 1;
            const float sr0 = (r0 < N) ? d_scales[r0] : 0.0f;
            const float sr1 = (r1 < N) ? d_scales[r1] : 0.0f;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                sc[t][2 * pass + 0] = (r0 < N) ? (sc[t][2 * pass + 0] * sr0) : -1e30f;
                sc[t][2 * pass + 1] = (r1 < N) ? (sc[t][2 * pass + 1] * sr1) : -1e30f;
            }
        }

        for (int t = 0; t < TB; ++t) {
            int32_t * out = d_cands + (size_t) t * (size_t) n_cands + chunk * Q1S_V2_TOP_PER_CHUNK;
            for (int rnd = 0; rnd < Q1S_V2_TOP_PER_CHUNK; ++rnd) {
                float mv = sc[t][0];
                int   mi = 2 * tid;
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    const int pass = j >> 1;
                    const int side = j & 1;
                    const int id   = 2 * (tid + pass * Q1S_THREADS) + side;
                    const float v  = sc[t][j];
                    if (v > mv || (v == mv && id < mi)) {
                        mv = v;
                        mi = id;
                    }
                }
                q1s_wave_argmax(mv, mi);
                if (lane == 0) {
                    s_bv[wave] = mv;
                    s_bi[wave] = mi;
                }
                __syncthreads();
                if (tid == 0) {
                    float gv = s_bv[0];
                    int   gi = s_bi[0];
#pragma unroll
                    for (int w = 1; w < Q1S_WAVES_PER_WG; ++w) {
                        if (s_bv[w] > gv || (s_bv[w] == gv && s_bi[w] < gi)) {
                            gv = s_bv[w];
                            gi = s_bi[w];
                        }
                    }
                    s_win_i  = gi;
                    out[rnd] = r_base + gi;
                }
                __syncthreads();
                const int wi = s_win_i;
                const int wp = wi >> 1;
                if ((wp & (Q1S_THREADS - 1)) == tid) {
                    const int slot = (wp >> 8) * 2 + (wi & 1);
                    sc[t][slot] = -1e30f;
                }
            }
        }
    }
}

// ============================================================================
// 2-Stage MALL-resident Q1S (512 + 1024): Stage 1 is 16 MiB signs + 1 MiB scales
// ============================================================================
static __global__ void __launch_bounds__(256) q1s_build_s2_q8_0_kernel(
        const block_q8_0 * __restrict__ w,
        const int32_t * __restrict__ d_col_idx,
        uint32_t * __restrict__ d_signs_s2,
        float * __restrict__ d_scales_s2,
        int N, int n_blocks_row) {
    const int r = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (r >= N) return;

    const block_q8_0 * row = w + (size_t) r * (size_t) n_blocks_row;
    uint32_t * out_s = d_signs_s2 + (size_t) r * (size_t) Q1S_2S_W2;
    float abs_sum = 0.0f;
    int last_b = -1;
    float d = 0.0f;
    block_q8_0 blk;

    for (int wi = 0; wi < Q1S_2S_W2; ++wi) {
        const int cbase = wi * 32;
        uint32_t m = 0u;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int c = d_col_idx[cbase + j];
            const int b = c >> 5;
            const int q = c & 31;
            if (b != last_b) {
                blk = row[b];
                d = fabsf(__half2float(*(const half *) &blk.d));
                last_b = b;
            }
            const int32_t qv = (int32_t) blk.qs[q];
            if (qv >= 0) { m |= (1u << j); abs_sum += d * (float) qv; }
            else         { abs_sum -= d * (float) qv; }
        }
        out_s[wi] = m;
    }
    d_scales_s2[r] = abs_sum * (1.0f / (float) Q1S_2S_K2);
}

// Helper: populate 4-bit sign-dot LUT for 16 or 32 words from gathered x columns.
template <int NW>
__device__ __forceinline__ void q1s_build_lut(
        _Float16 s_lut[NW][8][16],
        const int32_t * __restrict__ d_col_idx,
        const float * __restrict__ x,
        float inv_m,
        int tid) {
    constexpr int TOTAL_GROUPS = NW * 8;
    for (int g = tid; g < TOTAL_GROUPS; g += Q1S_THREADS) {
        const int w  = g >> 3;
        const int k  = g & 7;
        const int cb = g * 4;
        const float x0 = x[d_col_idx[cb + 0]] * inv_m;
        const float x1 = x[d_col_idx[cb + 1]] * inv_m;
        const float x2 = x[d_col_idx[cb + 2]] * inv_m;
        const float x3 = x[d_col_idx[cb + 3]] * inv_m;
        const float s0 = x0 + x1;
        const float d0 = x0 - x1;
        const float s1 = x2 + x3;
        const float d1 = x2 - x3;
        s_lut[w][k][ 0] = (_Float16) (-s0 - s1);
        s_lut[w][k][ 1] = (_Float16) ( d0 - s1);
        s_lut[w][k][ 2] = (_Float16) (-d0 - s1);
        s_lut[w][k][ 3] = (_Float16) ( s0 - s1);
        s_lut[w][k][ 4] = (_Float16) (-s0 + d1);
        s_lut[w][k][ 5] = (_Float16) ( d0 + d1);
        s_lut[w][k][ 6] = (_Float16) (-d0 + d1);
        s_lut[w][k][ 7] = (_Float16) ( s0 + d1);
        s_lut[w][k][ 8] = (_Float16) (-s0 - d1);
        s_lut[w][k][ 9] = (_Float16) ( d0 - d1);
        s_lut[w][k][10] = (_Float16) (-d0 - d1);
        s_lut[w][k][11] = (_Float16) ( s0 - d1);
        s_lut[w][k][12] = (_Float16) (-s0 + s1);
        s_lut[w][k][13] = (_Float16) ( d0 + s1);
        s_lut[w][k][14] = (_Float16) (-d0 + s1);
        s_lut[w][k][15] = (_Float16) ( s0 + s1);
    }
}

// 2-Stage Stage 1 (T = 1): 16 MiB signs + 1 MiB scales (MALL-resident), zero-syncthreads wave-local top-8.
static __global__ void __launch_bounds__(Q1S_THREADS) q1s_2stage_s1_kernel(
        const uint2 * __restrict__ d_signs_s1,
        const int32_t * __restrict__ d_col_idx_s1,
        const float * __restrict__ d_scales_s1,
        const float * __restrict__ x,
        int32_t * __restrict__ d_cands_s1,
        float * __restrict__ d_scores_s1,
        int N, int n_chunks) {
    __shared__ _Float16 s_lut[Q1S_2S_W1][8][16];
    __shared__ float    s_wmax[Q1S_WAVES_PER_WG];
    __shared__ float    s_m1;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float local_max = 0.0f;
    for (int i = tid; i < Q1S_2S_K1; i += Q1S_THREADS) {
        local_max = fmaxf(local_max, fabsf(x[d_col_idx_s1[i]]));
    }
    local_max = q1s_wave_max(local_max);
    if (lane == 0) s_wmax[wave] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < Q1S_WAVES_PER_WG; ++w) m = fmaxf(m, s_wmax[w]);
        s_m1 = m;
    }
    __syncthreads();
    const float m1     = s_m1;
    const float inv_m1 = (m1 > 1e-12f) ? (1.0f / m1) : 0.0f;
    q1s_build_lut<Q1S_2S_W1>(s_lut, d_col_idx_s1, x, inv_m1, tid);
    __syncthreads();

    for (int chunk = (int) blockIdx.x; chunk < n_chunks; chunk += (int) gridDim.x) {
        const uint2 * chunk_signs = d_signs_s1 + (size_t) chunk * (size_t) Q1S_2S_W1 * (size_t) Q1S_V2_CHUNK_PAIRS;
        const int r_base = chunk * Q1S_V2_CHUNK_ROWS;
        float sc[8];

#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int p = tid + pass * Q1S_THREADS;
            const uint2 * col_ptr = chunk_signs + p;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
#pragma unroll 4
            for (int w = 0; w < Q1S_2S_W1; ++w) {
                const uint2 bits = col_ptr[(size_t) w * (size_t) Q1S_V2_CHUNK_PAIRS];
                const uint32_t b0 = bits.x;
                const uint32_t b1 = bits.y;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t sh = k * 4;
                    acc0 += (float) s_lut[w][k][(b0 >> sh) & 0xFu];
                    acc1 += (float) s_lut[w][k][(b1 >> sh) & 0xFu];
                }
            }
            const int r0 = r_base + 2 * p;
            const int r1 = r0 + 1;
            sc[2 * pass + 0] = (r0 < N) ? (acc0 * (m1 * d_scales_s1[r0])) : -1e30f;
            sc[2 * pass + 1] = (r1 < N) ? (acc1 * (m1 * d_scales_s1[r1])) : -1e30f;
        }

        const int out_base = chunk * (Q1S_WAVES_PER_WG * Q1S_2S_TOP_PER_WAVE) + wave * Q1S_2S_TOP_PER_WAVE;
        for (int rnd = 0; rnd < Q1S_2S_TOP_PER_WAVE; ++rnd) {
            float mv = sc[0];
            int   mi = 2 * tid;
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                const int pass = j >> 1;
                const int side = j & 1;
                const int id   = 2 * (tid + pass * Q1S_THREADS) + side;
                if (sc[j] > mv || (sc[j] == mv && id < mi)) {
                    mv = sc[j];
                    mi = id;
                }
            }
            q1s_wave_argmax(mv, mi);
            if (lane == 0) {
                d_cands_s1[out_base + rnd]  = r_base + mi;
                d_scores_s1[out_base + rnd] = mv;
            }
            const int wp = mi >> 1;
            if ((wp & (Q1S_THREADS - 1)) == tid) {
                const int slot = (wp >> 8) * 2 + (mi & 1);
                sc[slot] = -1e30f;
            }
        }
    }
}

// 2-Stage Stage 1 Batched (TB = 2..4): reads 16 MiB MALL-resident signs ONCE across all TB tokens.
template <int TB>
static __global__ void __launch_bounds__(Q1S_THREADS) q1s_2stage_s1_batched_kernel(
        const uint2 * __restrict__ d_signs_s1,
        const int32_t * __restrict__ d_col_idx_s1,
        const float * __restrict__ d_scales_s1,
        const float * __restrict__ x,
        int32_t * __restrict__ d_cands_s1,
        float * __restrict__ d_scores_s1,
        int N, int n_chunks, int n_cands_s1, int K) {
    __shared__ _Float16 s_lut[TB][Q1S_2S_W1][8][16];
    __shared__ float    s_wmax[Q1S_WAVES_PER_WG];
    __shared__ float    s_m1[TB];

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < TB; ++t) {
        const float * xt = x + (size_t) t * (size_t) K;
        float local_max = 0.0f;
        for (int i = tid; i < Q1S_2S_K1; i += Q1S_THREADS) {
            local_max = fmaxf(local_max, fabsf(xt[d_col_idx_s1[i]]));
        }
        local_max = q1s_wave_max(local_max);
        if (lane == 0) s_wmax[wave] = local_max;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
#pragma unroll
            for (int w = 0; w < Q1S_WAVES_PER_WG; ++w) m = fmaxf(m, s_wmax[w]);
            s_m1[t] = m;
        }
        __syncthreads();
        const float inv_m = (s_m1[t] > 1e-12f) ? (1.0f / s_m1[t]) : 0.0f;
        q1s_build_lut<Q1S_2S_W1>(s_lut[t], d_col_idx_s1, xt, inv_m, tid);
    }
    __syncthreads();

    for (int chunk = (int) blockIdx.x; chunk < n_chunks; chunk += (int) gridDim.x) {
        const uint2 * chunk_signs = d_signs_s1 + (size_t) chunk * (size_t) Q1S_2S_W1 * (size_t) Q1S_V2_CHUNK_PAIRS;
        const int r_base = chunk * Q1S_V2_CHUNK_ROWS;
        float sc[TB][8];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
#pragma unroll
            for (int j = 0; j < 8; ++j) sc[t][j] = 0.0f;
        }

#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int p = tid + pass * Q1S_THREADS;
            const uint2 * col_ptr = chunk_signs + p;
#pragma unroll 4
            for (int w = 0; w < Q1S_2S_W1; ++w) {
                const uint2 bits = col_ptr[(size_t) w * (size_t) Q1S_V2_CHUNK_PAIRS];
                const uint32_t b0 = bits.x;
                const uint32_t b1 = bits.y;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t sh = k * 4;
                    const uint32_t n0 = (b0 >> sh) & 0xFu;
                    const uint32_t n1 = (b1 >> sh) & 0xFu;
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        sc[t][2 * pass + 0] += (float) s_lut[t][w][k][n0];
                        sc[t][2 * pass + 1] += (float) s_lut[t][w][k][n1];
                    }
                }
            }
            const int r0 = r_base + 2 * p;
            const int r1 = r0 + 1;
            const float sr0 = (r0 < N) ? d_scales_s1[r0] : 0.0f;
            const float sr1 = (r1 < N) ? d_scales_s1[r1] : 0.0f;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                sc[t][2 * pass + 0] = (r0 < N) ? (sc[t][2 * pass + 0] * (s_m1[t] * sr0)) : -1e30f;
                sc[t][2 * pass + 1] = (r1 < N) ? (sc[t][2 * pass + 1] * (s_m1[t] * sr1)) : -1e30f;
            }
        }

        const int out_off = chunk * (Q1S_WAVES_PER_WG * Q1S_2S_TOP_PER_WAVE) + wave * Q1S_2S_TOP_PER_WAVE;
        for (int t = 0; t < TB; ++t) {
            int32_t * c_out = d_cands_s1 + (size_t) t * (size_t) n_cands_s1 + out_off;
            float   * s_out = d_scores_s1 + (size_t) t * (size_t) n_cands_s1 + out_off;
            for (int rnd = 0; rnd < Q1S_2S_TOP_PER_WAVE; ++rnd) {
                float mv = sc[t][0];
                int   mi = 2 * tid;
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    const int pass = j >> 1;
                    const int side = j & 1;
                    const int id   = 2 * (tid + pass * Q1S_THREADS) + side;
                    if (sc[t][j] > mv || (sc[t][j] == mv && id < mi)) {
                        mv = sc[t][j];
                        mi = id;
                    }
                }
                q1s_wave_argmax(mv, mi);
                if (lane == 0) {
                    c_out[rnd] = r_base + mi;
                    s_out[rnd] = mv;
                }
                const int wp = mi >> 1;
                if ((wp & (Q1S_THREADS - 1)) == tid) {
                    const int slot = (wp >> 8) * 2 + (mi & 1);
                    sc[t][slot] = -1e30f;
                }
            }
        }
    }
}

// 2-Stage Stage 2: refine 8,192 Stage-1 candidates with 1024 extra columns -> 1,024 final candidates.
static __global__ void __launch_bounds__(Q1S_THREADS) q1s_2stage_s2_kernel(
        const uint32_t * __restrict__ d_signs_s2,
        const int32_t * __restrict__ d_col_idx_s2,
        const float * __restrict__ d_scales_s2,
        const float * __restrict__ x,
        const int32_t * __restrict__ d_cands_s1,
        const float * __restrict__ d_scores_s1,
        int32_t * __restrict__ d_cands,
        int N, int n_cands_s1, int n_cands, int K) {
    __shared__ _Float16 s_lut[Q1S_2S_W2][8][16];
    __shared__ float    s_wmax[Q1S_WAVES_PER_WG];
    __shared__ float    s_m2;

    const int t    = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float * xt = x + (size_t) t * (size_t) K;

    float local_max = 0.0f;
    for (int i = tid; i < Q1S_2S_K2; i += Q1S_THREADS) {
        local_max = fmaxf(local_max, fabsf(xt[d_col_idx_s2[i]]));
    }
    local_max = q1s_wave_max(local_max);
    if (lane == 0) s_wmax[wave] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < Q1S_WAVES_PER_WG; ++w) m = fmaxf(m, s_wmax[w]);
        s_m2 = m;
    }
    __syncthreads();
    const float m2     = s_m2;
    const float inv_m2 = (m2 > 1e-12f) ? (1.0f / m2) : 0.0f;
    q1s_build_lut<Q1S_2S_W2>(s_lut, d_col_idx_s2, xt, inv_m2, tid);
    __syncthreads();

    const int32_t * c_in = d_cands_s1  + (size_t) t * (size_t) n_cands_s1;
    const float   * s_in = d_scores_s1 + (size_t) t * (size_t) n_cands_s1;
    const int stride = (int) gridDim.x * Q1S_THREADS;

    float best_v = -1e30f;
    int   best_r = -1;
    int   best_c = -1;
    // Transpose cid across Stage-2 blocks so hot vocab chunks (e.g. chunk 0) are spread evenly
    // across all 32 blocks x 8 waves instead of starving inside a single top-4 wave.
    for (int base = 0; base < n_cands_s1; base += stride) {
        const int cid = base + tid * (int) gridDim.x + (int) blockIdx.x;
        if (cid >= n_cands_s1) continue;
        const int r = c_in[cid];
        if (r < 0 || r >= N) continue;
        const uint32_t * row_s = d_signs_s2 + (size_t) r * (size_t) Q1S_2S_W2;
        float acc2 = 0.0f;
#pragma unroll 4
        for (int w = 0; w < Q1S_2S_W2; ++w) {
            const uint32_t b = row_s[w];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc2 += (float) s_lut[w][k][(b >> (k * 4)) & 0xFu];
            }
        }
        const float tot = s_in[cid] + acc2 * (m2 * d_scales_s2[r]);
        if (tot > best_v) {
            best_v = tot;
            best_r = r;
            best_c = cid;
        }
    }

    int32_t * out = d_cands + (size_t) t * (size_t) n_cands + ((int) blockIdx.x * Q1S_WAVES_PER_WG + wave) * Q1S_2S_FINAL_PER_WAVE;
    for (int rnd = 0; rnd < Q1S_2S_FINAL_PER_WAVE; ++rnd) {
        float mv = best_v;
        int   mi = lane;
        q1s_wave_argmax(mv, mi);
        const int win_r = __shfl(best_r, mi, 32);
        if (lane == 0) {
            out[rnd] = win_r;
        }
        if (lane == mi) {
            best_v = -1e30f;
            best_r = -1;
        }
        (void) best_c;
    }
}

static __global__ void __launch_bounds__(256) q1s_fill_neginf_kernel(float * __restrict__ dst, int N) {
    const int t = (int) blockIdx.y;
    float * row_dst = dst + (size_t) t * (size_t) N;
    const int idx = ((int) blockIdx.x * 256 + (int) threadIdx.x) * 4;
    if (idx + 4 <= N) {
        *(float4 *) (row_dst + idx) = make_float4(-1e9f, -1e9f, -1e9f, -1e9f);
    } else {
        for (int i = idx; i < N; ++i) row_dst[i] = -1e9f;
    }
}

// Stage 2: exact Q8_0 dot product on shortlisted rows only (1 wave per candidate, blockIdx.y = token).
static __global__ void __launch_bounds__(256) q1s_rescore_q8_0_kernel(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        const int32_t * __restrict__ d_cands,
        float * __restrict__ dst,
        int n_cands, int n_blocks_row, int N, int K) {
    const int t    = (int) blockIdx.y;
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int cid  = (int) blockIdx.x * 8 + wave;
    if (cid >= n_cands) return;

    const int row = d_cands[(size_t) t * (size_t) n_cands + cid];
    if (row < 0 || row >= N) return;

    const float * xt = x + (size_t) t * (size_t) K;
    const block_q8_0 * row_w = w + (size_t) row * (size_t) n_blocks_row;
    float sum = 0.0f;
    for (int b = lane; b < n_blocks_row; b += 32) {
        const block_q8_0 blk = row_w[b];
        const float d = __half2float(*(const half *) &blk.d);
        const float * xb = xt + b * 32;
        float bsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            const float4 xv = *(const float4 *) (xb + j);
            bsum = fmaf((float) blk.qs[j + 0], xv.x, bsum);
            bsum = fmaf((float) blk.qs[j + 1], xv.y, bsum);
            bsum = fmaf((float) blk.qs[j + 2], xv.z, bsum);
            bsum = fmaf((float) blk.qs[j + 3], xv.w, bsum);
        }
        sum = fmaf(d, bsum, sum);
    }
    sum = q1s_wave_sum(sum);
    if (lane == 0) {
        dst[(size_t) t * (size_t) N + row] = sum;
    }
}

// Dev self-check kernel: exact Q8_0 argmax across all N rows (only when STRIX_Q1S_CHECK=1).
static __global__ void __launch_bounds__(256) q1s_check_ref_kernel(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        const float * __restrict__ q1s_dst,
        int * __restrict__ out_stats,
        int N, int n_blocks_row) {
    // Only single wave/block simple check
    __shared__ float s_best_v[8];
    __shared__ int   s_best_i[8];
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    float best_v = -1e30f;
    int best_i = 0;
    for (int r = wave; r < N; r += 8) {
        const block_q8_0 * row_w = w + (size_t) r * (size_t) n_blocks_row;
        float sum = 0.0f;
        for (int b = lane; b < n_blocks_row; b += 32) {
            const block_q8_0 blk = row_w[b];
            const float d = __half2float(*(const half *) &blk.d);
            const float * xb = x + b * 32;
            float bsum = 0.0f;
            for (int j = 0; j < 32; ++j) bsum = fmaf((float) blk.qs[j], xb[j], bsum);
            sum = fmaf(d, bsum, sum);
        }
        sum = q1s_wave_sum(sum);
        if (lane == 0 && sum > best_v) { best_v = sum; best_i = r; }
    }
    if (lane == 0) { s_best_v[wave] = best_v; s_best_i[wave] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float rv = s_best_v[0]; int ri = s_best_i[0];
        for (int i = 1; i < 8; ++i) if (s_best_v[i] > rv) { rv = s_best_v[i]; ri = s_best_i[i]; }
        float qv = -1e30f; int qi = 0;
        for (int r = 0; r < N; ++r) {
            if (q1s_dst[r] > qv) { qv = q1s_dst[r]; qi = r; }
        }
        out_stats[0] = ri;
        out_stats[1] = qi;
        out_stats[2] = (ri == qi) ? 1 : 0;
    }
}

}  // namespace

bool ggml_cuda_q1s_head_enabled() {
    static const bool on = !getenv("STRIX_DRAFT_HEAD_Q1S") || atoi(getenv("STRIX_DRAFT_HEAD_Q1S")) != 0;
    return on;
}

void ggml_cuda_q1s_head_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!ggml_cuda_q1s_head_enabled() || !w || !w->data) return;
    if (w->type != GGML_TYPE_Q8_0 || w->op != GGML_OP_NONE) return;
    if (w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return;
    const int K = (int) w->ne[0];
    const int N = (int) w->ne[1];
    if (K % 32 != 0 || N < 32768) return;

    const int K_sketch = std::min(K, q1s_k_sketch_env());
    if (K_sketch != 1024 && K_sketch != 1536 && K_sketch != 2048 && K_sketch != 3072) return;
    const int n_words = K_sketch / 32;

    {
        std::lock_guard<std::mutex> lock(g_q1s_mutex);
        if (g_q1s_heads.count(w->data) > 0) return;
    }

    ggml_cuda_set_device(ctx.device);
    const bool use_v2 = q1s_v2_env();
    const bool use_2stage = use_v2 && q1s_2stage_env() && K >= (Q1S_2S_K1 + Q1S_2S_K2);
    q1s_head_entry e;
    e.device    = ctx.device;
    e.v2        = use_v2;
    e.two_stage = use_2stage;
    e.N         = N;
    e.K         = K;
    e.K_sketch  = use_2stage ? (Q1S_2S_K1 + Q1S_2S_K2) : K_sketch;
    e.n_words   = use_2stage ? Q1S_2S_W1 : n_words;

    size_t total_bytes = 0;
    const int64_t t0 = ggml_time_us();
    if (use_2stage) {
        const int n_chunks   = (N + Q1S_V2_CHUNK_ROWS - 1) / Q1S_V2_CHUNK_ROWS;
        const int n_cands_s1 = n_chunks * Q1S_WAVES_PER_WG * Q1S_2S_TOP_PER_WAVE;
        const int n_cands    = Q1S_2S_S2_GRID * Q1S_WAVES_PER_WG * Q1S_2S_FINAL_PER_WAVE;
        e.n_chunks   = n_chunks;
        e.n_cands_s1 = n_cands_s1;
        e.n_cands    = n_cands;

        const size_t s1_signs_bytes  = (size_t) n_chunks * (size_t) Q1S_2S_W1 * (size_t) Q1S_V2_CHUNK_PAIRS * sizeof(uint2);
        const size_t s2_signs_bytes  = (size_t) N * (size_t) Q1S_2S_W2 * sizeof(uint32_t);
        const size_t col1_bytes      = (size_t) Q1S_2S_K1 * sizeof(int32_t);
        const size_t col2_bytes      = (size_t) Q1S_2S_K2 * sizeof(int32_t);
        const size_t scales_bytes    = (size_t) N * sizeof(float);
        const size_t cands_s1_bytes  = (size_t) Q1S_MAX_T * (size_t) n_cands_s1 * sizeof(int32_t);
        const size_t scores_s1_bytes = (size_t) Q1S_MAX_T * (size_t) n_cands_s1 * sizeof(float);
        const size_t cands_bytes     = (size_t) Q1S_MAX_T * (size_t) n_cands * sizeof(int32_t);
        total_bytes = s1_signs_bytes + s2_signs_bytes + col1_bytes + col2_bytes + 2 * scales_bytes + cands_s1_bytes + scores_s1_bytes + cands_bytes;

        float * d_energy = nullptr;
        CUDA_CHECK(cudaMalloc(&d_energy, (size_t) K * sizeof(float)));
        q1s_col_energy_q8_0_kernel<<<K / 32, 256, 0, ctx.stream()>>>(
            (const block_q8_0 *) w->data, d_energy, N, K / 32);
        CUDA_CHECK(cudaGetLastError());

        std::vector<float> h_energy(K);
        CUDA_CHECK(cudaMemcpyAsync(h_energy.data(), d_energy, (size_t) K * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaFree(d_energy));

        std::vector<int32_t> order(K);
        for (int i = 0; i < K; ++i) order[i] = i;
        std::nth_element(order.begin(), order.begin() + (Q1S_2S_K1 + Q1S_2S_K2), order.end(),
            [&](int32_t a, int32_t b) {
                return h_energy[a] > h_energy[b] || (h_energy[a] == h_energy[b] && a < b);
            });
        std::nth_element(order.begin(), order.begin() + Q1S_2S_K1, order.begin() + (Q1S_2S_K1 + Q1S_2S_K2),
            [&](int32_t a, int32_t b) {
                return h_energy[a] > h_energy[b] || (h_energy[a] == h_energy[b] && a < b);
            });
        std::vector<int32_t> col1(order.begin(), order.begin() + Q1S_2S_K1);
        std::vector<int32_t> col2(order.begin() + Q1S_2S_K1, order.begin() + (Q1S_2S_K1 + Q1S_2S_K2));
        std::sort(col1.begin(), col1.end());
        std::sort(col2.begin(), col2.end());

        CUDA_CHECK(cudaMalloc(&e.d_col_idx_s1, col1_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_col_idx_s2, col2_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_signs_s1,   s1_signs_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_signs_s2,   s2_signs_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_scales_s1,  scales_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_scales_s2,  scales_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_cands_s1,   cands_s1_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_scores_s1,  scores_s1_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_cands,      cands_bytes));

        CUDA_CHECK(cudaMemcpyAsync(e.d_col_idx_s1, col1.data(), col1_bytes, cudaMemcpyHostToDevice, ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(e.d_col_idx_s2, col2.data(), col2_bytes, cudaMemcpyHostToDevice, ctx.stream()));
        q1s_build_v2_q8_0_kernel<<<n_chunks * 4, 256, 0, ctx.stream()>>>(
            (const block_q8_0 *) w->data, e.d_col_idx_s1, e.d_signs_s1, e.d_scales_s1, N, K / 32, Q1S_2S_W1, Q1S_2S_K1);
        q1s_build_s2_q8_0_kernel<<<(N + 255) / 256, 256, 0, ctx.stream()>>>(
            (const block_q8_0 *) w->data, e.d_col_idx_s2, e.d_signs_s2, e.d_scales_s2, N, K / 32);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    } else if (use_v2) {
        const int n_chunks = (N + Q1S_V2_CHUNK_ROWS - 1) / Q1S_V2_CHUNK_ROWS;
        const int n_cands  = n_chunks * Q1S_V2_TOP_PER_CHUNK;
        e.n_chunks = n_chunks;
        e.n_cands  = n_cands;

        const size_t signs_bytes   = (size_t) n_chunks * (size_t) n_words * (size_t) Q1S_V2_CHUNK_PAIRS * sizeof(uint2);
        const size_t col_idx_bytes = (size_t) K_sketch * sizeof(int32_t);
        const size_t scales_bytes  = (size_t) N * sizeof(float);
        const size_t cands_bytes   = (size_t) Q1S_MAX_T * (size_t) n_cands * sizeof(int32_t);
        total_bytes = signs_bytes + col_idx_bytes + scales_bytes + cands_bytes;

        float * d_energy = nullptr;
        CUDA_CHECK(cudaMalloc(&d_energy, (size_t) K * sizeof(float)));
        q1s_col_energy_q8_0_kernel<<<K / 32, 256, 0, ctx.stream()>>>(
            (const block_q8_0 *) w->data, d_energy, N, K / 32);
        CUDA_CHECK(cudaGetLastError());

        std::vector<float> h_energy(K);
        CUDA_CHECK(cudaMemcpyAsync(h_energy.data(), d_energy, (size_t) K * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaFree(d_energy));

        std::vector<int32_t> order(K);
        for (int i = 0; i < K; ++i) order[i] = i;
        std::nth_element(order.begin(), order.begin() + K_sketch, order.end(),
            [&](int32_t a, int32_t b) {
                return h_energy[a] > h_energy[b] || (h_energy[a] == h_energy[b] && a < b);
            });
        order.resize(K_sketch);
        std::sort(order.begin(), order.end());

        CUDA_CHECK(cudaMalloc(&e.d_col_idx,    col_idx_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_signs_pair, signs_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_scales,     scales_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_cands,      cands_bytes));

        CUDA_CHECK(cudaMemcpyAsync(e.d_col_idx, order.data(), col_idx_bytes, cudaMemcpyHostToDevice, ctx.stream()));
        q1s_build_v2_q8_0_kernel<<<n_chunks * 4, 256, 0, ctx.stream()>>>(
            (const block_q8_0 *) w->data, e.d_col_idx, e.d_signs_pair, e.d_scales, N, K / 32, n_words, K_sketch);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    } else {
        e.n_cands = Q1S_MAX_CANDS;
        const size_t signs_bytes  = (size_t) N * (size_t) n_words * sizeof(uint32_t);
        const size_t scales_bytes = (size_t) N * sizeof(float);
        const size_t cands_bytes  = (size_t) Q1S_MAX_T * (size_t) Q1S_MAX_CANDS * sizeof(int32_t);
        total_bytes = signs_bytes + scales_bytes + cands_bytes;

        CUDA_CHECK(cudaMalloc(&e.d_signs,  signs_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_scales, scales_bytes));
        CUDA_CHECK(cudaMalloc(&e.d_cands,  cands_bytes));

        q1s_build_q8_0_kernel<<<N, 32, 0, ctx.stream()>>>(
            (const block_q8_0 *) w->data, e.d_signs, e.d_scales, N, K / 32, n_words);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    }
    const double ms = (ggml_time_us() - t0) / 1000.0;

    {
        std::lock_guard<std::mutex> lock(g_q1s_mutex);
        g_q1s_heads[w->data] = e;
    }
    if (use_2stage) {
        fprintf(stderr, "Q1S_HEAD built: 2stage N=%d K=%d (s1=%d %.1f MiB, s2=%d %.1f MiB, cands=%d->%d, %.1f ms)\n",
                N, K, Q1S_2S_K1,
                ((size_t) e.n_chunks * Q1S_2S_W1 * Q1S_V2_CHUNK_PAIRS * sizeof(uint2) + (size_t) N * sizeof(float)) / (1024.0 * 1024.0),
                Q1S_2S_K2,
                ((size_t) N * Q1S_2S_W2 * sizeof(uint32_t) + (size_t) N * sizeof(float)) / (1024.0 * 1024.0),
                e.n_cands_s1, e.n_cands, ms);
    } else {
        fprintf(stderr, "Q1S_HEAD built: v%d N=%d K=%d K_sketch=%d (%.1f MiB, cands=%d, %.1f ms)\n",
                use_v2 ? 2 : 1, N, K, K_sketch, total_bytes / (1024.0 * 1024.0), e.n_cands, ms);
    }
}

bool ggml_cuda_mul_mat_q1s_head(ggml_backend_cuda_context & ctx,
                                  const ggml_tensor * src0,
                                  const ggml_tensor * src1,
                                  ggml_tensor * dst) {
    if (!ggml_cuda_q1s_head_enabled() || !src0 || !src1 || !dst) return false;
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const int T = (int) src1->ne[1];
    if (T < 1 || T > Q1S_MAX_T || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;

    q1s_head_entry e;
    {
        std::lock_guard<std::mutex> lock(g_q1s_mutex);
        const auto it = g_q1s_heads.find(src0->data);
        if (it == g_q1s_heads.end()) return false;
        e = it->second;
    }
    if (e.device != ctx.device || e.N != (int) src0->ne[1] || e.K != (int) src0->ne[0]) return false;
    if (T >= 2 && !e.v2) return false;

    cudaStream_t stream = ctx.stream();
    const float * x = (const float *) src1->data;
    float * out = (float *) dst->data;

    if (e.two_stage) {
        const int grid = std::min(Q1S_V2_GRID, e.n_chunks);
        if (T == 1) {
            q1s_2stage_s1_kernel<<<grid, Q1S_THREADS, 0, stream>>>(
                e.d_signs_s1, e.d_col_idx_s1, e.d_scales_s1, x, e.d_cands_s1, e.d_scores_s1, e.N, e.n_chunks);
        } else {
            for (int t_off = 0; t_off < T; ) {
                const int tb = std::min(4, T - t_off);
                const float * xt = x + (size_t) t_off * (size_t) e.K;
                int32_t * dc1 = e.d_cands_s1  + (size_t) t_off * (size_t) e.n_cands_s1;
                float   * ds1 = e.d_scores_s1 + (size_t) t_off * (size_t) e.n_cands_s1;
                switch (tb) {
                    case 1: q1s_2stage_s1_kernel<<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_s1, e.d_col_idx_s1, e.d_scales_s1, xt, dc1, ds1, e.N, e.n_chunks); break;
                    case 2: q1s_2stage_s1_batched_kernel<2><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_s1, e.d_col_idx_s1, e.d_scales_s1, xt, dc1, ds1, e.N, e.n_chunks, e.n_cands_s1, e.K); break;
                    case 3: q1s_2stage_s1_batched_kernel<3><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_s1, e.d_col_idx_s1, e.d_scales_s1, xt, dc1, ds1, e.N, e.n_chunks, e.n_cands_s1, e.K); break;
                    case 4: q1s_2stage_s1_batched_kernel<4><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_s1, e.d_col_idx_s1, e.d_scales_s1, xt, dc1, ds1, e.N, e.n_chunks, e.n_cands_s1, e.K); break;
                }
                t_off += tb;
            }
        }
        q1s_2stage_s2_kernel<<<dim3(Q1S_2S_S2_GRID, T), Q1S_THREADS, 0, stream>>>(
            e.d_signs_s2, e.d_col_idx_s2, e.d_scales_s2, x, e.d_cands_s1, e.d_scores_s1, e.d_cands, e.N, e.n_cands_s1, e.n_cands, e.K);
    } else if (e.v2) {
        const int grid = std::min(Q1S_V2_GRID, e.n_chunks);
        auto launch_v2_1 = [&](const float * xt, int32_t * dc) {
            switch (e.n_words) {
                case 32: q1s_shortlist_v2_kernel<32><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks); return true;
                case 48: q1s_shortlist_v2_kernel<48><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks); return true;
                case 64: q1s_shortlist_v2_kernel<64><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks); return true;
                case 96: q1s_shortlist_v2_kernel<96><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks); return true;
                default: return false;
            }
        };
        auto launch_v2_b = [&](int tb, const float * xt, int32_t * dc) {
            if (tb == 2) {
                switch (e.n_words) {
                    case 32: q1s_shortlist_v2_batched_kernel<32, 2><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 48: q1s_shortlist_v2_batched_kernel<48, 2><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 64: q1s_shortlist_v2_batched_kernel<64, 2><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 96: q1s_shortlist_v2_batched_kernel<96, 2><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    default: return false;
                }
            } else if (tb == 3) {
                switch (e.n_words) {
                    case 32: q1s_shortlist_v2_batched_kernel<32, 3><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 48: q1s_shortlist_v2_batched_kernel<48, 3><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 64: q1s_shortlist_v2_batched_kernel<64, 3><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 96: q1s_shortlist_v2_batched_kernel<96, 3><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    default: return false;
                }
            } else {
                switch (e.n_words) {
                    case 32: q1s_shortlist_v2_batched_kernel<32, 4><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 48: q1s_shortlist_v2_batched_kernel<48, 4><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 64: q1s_shortlist_v2_batched_kernel<64, 4><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    case 96: q1s_shortlist_v2_batched_kernel<96, 4><<<grid, Q1S_THREADS, 0, stream>>>(e.d_signs_pair, e.d_col_idx, e.d_scales, xt, dc, e.N, e.n_chunks, e.n_cands, e.K); return true;
                    default: return false;
                }
            }
        };
        if (T == 1) {
            if (!launch_v2_1(x, e.d_cands)) return false;
        } else {
            for (int t_off = 0; t_off < T; ) {
                const int tb = std::min(4, T - t_off);
                const float * xt = x + (size_t) t_off * (size_t) e.K;
                int32_t * dc = e.d_cands + (size_t) t_off * (size_t) e.n_cands;
                if (tb == 1) {
                    if (!launch_v2_1(xt, dc)) return false;
                } else {
                    if (!launch_v2_b(tb, xt, dc)) return false;
                }
                t_off += tb;
            }
        }
    } else {
        switch (e.n_words) {
            case 32: q1s_shortlist_kernel<32><<<Q1S_SHORTLIST_WGS, Q1S_THREADS, 0, stream>>>(e.d_signs, e.d_scales, x, e.d_cands, e.N); break;
            case 48: q1s_shortlist_kernel<48><<<Q1S_SHORTLIST_WGS, Q1S_THREADS, 0, stream>>>(e.d_signs, e.d_scales, x, e.d_cands, e.N); break;
            case 64: q1s_shortlist_kernel<64><<<Q1S_SHORTLIST_WGS, Q1S_THREADS, 0, stream>>>(e.d_signs, e.d_scales, x, e.d_cands, e.N); break;
            case 96: q1s_shortlist_kernel<96><<<Q1S_SHORTLIST_WGS, Q1S_THREADS, 0, stream>>>(e.d_signs, e.d_scales, x, e.d_cands, e.N); break;
            default: return false;
        }
    }
    q1s_fill_neginf_kernel<<<dim3(((e.N + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(out, e.N);
    q1s_rescore_q8_0_kernel<<<dim3((e.n_cands + 7) / 8, T), 256, 0, stream>>>(
        (const block_q8_0 *) src0->data, x, e.d_cands, out, e.n_cands, e.K / 32, e.N, e.K);
    CUDA_CHECK(cudaGetLastError());

    static const bool do_check = getenv("STRIX_Q1S_CHECK") && atoi(getenv("STRIX_Q1S_CHECK")) != 0;
    static int checked = 0;
    if (do_check && T == 1 && checked < 16) {
#ifdef GGML_USE_HIP
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
            return true;
        }
#else
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            return true;
        }
#endif
        checked++;
        int * d_stats = nullptr;
        if (cudaMalloc(&d_stats, 3 * sizeof(int)) == cudaSuccess) {
            q1s_check_ref_kernel<<<1, 256, 0, stream>>>(
                (const block_q8_0 *) src0->data, x, out, d_stats, e.N, e.K / 32);
            int h_stats[3] = {};
            CUDA_CHECK(cudaMemcpyAsync(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(d_stats));
            fprintf(stderr, "Q1S_CHECK call=%d ref_top1=%d q1s_top1=%d match=%d\n",
                    checked, h_stats[0], h_stats[1], h_stats[2]);
        }
    }
    return true;
}

void ggml_cuda_q1s_head_release_buffer(const void * base, size_t size) {
    if (!base || size == 0) return;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_q1s_mutex);
    for (auto it = g_q1s_heads.begin(); it != g_q1s_heads.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= lo && p < hi) {
            const q1s_head_entry & e = it->second;
            if (e.device >= 0) {
                ggml_cuda_set_device(e.device);
                if (e.d_signs)      cudaFree(e.d_signs);
                if (e.d_signs_pair) cudaFree(e.d_signs_pair);
                if (e.d_col_idx)    cudaFree(e.d_col_idx);
                if (e.d_scales)     cudaFree(e.d_scales);
                if (e.d_cands)      cudaFree(e.d_cands);
                if (e.d_signs_s1)   cudaFree(e.d_signs_s1);
                if (e.d_signs_s2)   cudaFree(e.d_signs_s2);
                if (e.d_col_idx_s1) cudaFree(e.d_col_idx_s1);
                if (e.d_col_idx_s2) cudaFree(e.d_col_idx_s2);
                if (e.d_scales_s1)  cudaFree(e.d_scales_s1);
                if (e.d_scales_s2)  cudaFree(e.d_scales_s2);
                if (e.d_cands_s1)   cudaFree(e.d_cands_s1);
                if (e.d_scores_s1)  cudaFree(e.d_scores_s1);
            }
            it = g_q1s_heads.erase(it);
        } else {
            ++it;
        }
    }
}

void ggml_cuda_q1s_head_release_all() {
    std::lock_guard<std::mutex> lock(g_q1s_mutex);
    for (auto & [k, e] : g_q1s_heads) {
        if (e.device >= 0) {
            ggml_cuda_set_device(e.device);
            if (e.d_signs)      cudaFree(e.d_signs);
            if (e.d_signs_pair) cudaFree(e.d_signs_pair);
            if (e.d_col_idx)    cudaFree(e.d_col_idx);
            if (e.d_scales)     cudaFree(e.d_scales);
            if (e.d_cands)      cudaFree(e.d_cands);
            if (e.d_signs_s1)   cudaFree(e.d_signs_s1);
            if (e.d_signs_s2)   cudaFree(e.d_signs_s2);
            if (e.d_col_idx_s1) cudaFree(e.d_col_idx_s1);
            if (e.d_col_idx_s2) cudaFree(e.d_col_idx_s2);
            if (e.d_scales_s1)  cudaFree(e.d_scales_s1);
            if (e.d_scales_s2)  cudaFree(e.d_scales_s2);
            if (e.d_cands_s1)   cudaFree(e.d_cands_s1);
            if (e.d_scores_s1)  cudaFree(e.d_scores_s1);
        }
    }
    g_q1s_heads.clear();
}
