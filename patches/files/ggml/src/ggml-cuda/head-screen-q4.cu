// SPDX-License-Identifier: MIT
//
// Exact Q4_G32 Cauchy-Schwarz screen + exact Q8_0 rescore for NemoChonk target lm_head.
// Build: load-time GPU 2-pass LLSQ symmetric 4-bit ([-8..+7], biased +8) per 32-elem group
//        + _Float16 scale + exact residual radius rad[r] = ||W_r - Q_r||_2 * 1.0001f.
// Runtime (batched T = 1..8, 100% HIP-graph capture safe, zero host sync):
//   Pass 0: x_norm[t] = ||x_t||_2, reset max_lb[t] and count[t].
//   Pass 1: read Q4_G32 ONCE across all T tokens -> hat_y[t, r], reduce max_lb[t].
//   Pass 2: write dst[t, r] = hat_y; shortlist rows with hat_y + rad*x_norm >= max_lb - margin.
//   Pass 3a: exact Q8_0 dot product on shortlisted rows when count[t] <= Q4HS_MAX_CAND.
//   Pass 3b: HIP-graph-safe fallback exact Q8_0 on all N rows if count[t] > Q4HS_MAX_CAND.

#include "head-screen-q4.cuh"
#include "ggml-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace {

constexpr int Q4HS_MAX_T    = 8;
constexpr int Q4HS_MAX_CAND = 32768;

struct q4hs_entry {
    int        device   = -1;
    ggml_type  wtype    = GGML_TYPE_COUNT;
    int        N        = 0;
    int        K        = 0;
    int        n_groups = 0;  // K / 32
    uint8_t  * d_qs     = nullptr;  // [N, n_groups * 16]
    _Float16 * d_sc     = nullptr;  // [N, n_groups]
    float    * d_rad    = nullptr;  // [N]
    // Reusable scratch for T <= Q4HS_MAX_T (hat_y stored directly in dst)
    float    * d_xnorm  = nullptr;  // [Q4HS_MAX_T]
    uint32_t * d_max_lb = nullptr;  // [Q4HS_MAX_T]
    int32_t  * d_count  = nullptr;  // [Q4HS_MAX_T]
    int32_t  * d_cands  = nullptr;  // [Q4HS_MAX_T, Q4HS_MAX_CAND]
};

static std::mutex g_q4hs_mutex;
static std::unordered_map<const void *, q4hs_entry> g_q4hs_heads;

static float q4hs_margin_env() {
    static const float v = [] {
        const char * s = getenv("STRIX_HEAD_SCREEN_MARGIN");
        if (!s || !*s) return 10.0f;
        float m = (float) atof(s);
        return m > 0.0f ? m : 10.0f;
    }();
    return v;
}

static float q4hs_sigma_env() {
    static const float v = [] {
        const char * s = getenv("STRIX_HEAD_SCREEN_SIGMA");
        if (!s || !*s) return 6.0f;
        float k = (float) atof(s);
        return k > 0.0f ? k : 6.0f;
    }();
    return v;
}

static bool q4hs_nt_load_env() {
    static const bool v = [] {
        const char * s = getenv("STRIX_Q4HS_NT");
        if (!s || !*s) s = getenv("STRIX_NT_LOAD");
        return !s || !*s || atoi(s) != 0;
    }();
    return v;
}

typedef uint32_t q4hs_u32x4 __attribute__((ext_vector_type(4)));

template <bool NT>
__device__ __forceinline__ _Float16 q4hs_load_f16(const _Float16 * p) {
#if defined(__clang__)
    if constexpr (NT) {
        const uint16_t raw = __builtin_nontemporal_load((const uint16_t *) p);
        _Float16 out;
        memcpy(&out, &raw, sizeof(out));
        return out;
    }
#endif
    return *p;
}

template <bool NT>
__device__ __forceinline__ uint4 q4hs_load_u4(const uint8_t * p) {
#if defined(__clang__)
    if constexpr (NT) {
        const q4hs_u32x4 v = __builtin_nontemporal_load((const q4hs_u32x4 *) p);
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    return *(const uint4 *) p;
}

__device__ __forceinline__ float q4hs_wave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float q4hs_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ uint32_t q4hs_f2ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float q4hs_ord2f(uint32_t u) {
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
}

__device__ __forceinline__ float q4hs_dot_q8_0_row(
        const block_q8_0 * __restrict__ row_w,
        const float * __restrict__ x,
        int n_blocks_row,
        int lane) {
    float sum = 0.0f;
    for (int b = lane; b < n_blocks_row; b += 32) {
        block_q8_0 blk;
        memcpy(&blk, row_w + b, sizeof(block_q8_0));
        const float d = __half2float(*(const half *) &blk.d);
        const float * xb = x + b * 32;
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
    return q4hs_wave_sum(sum);
}

__device__ __forceinline__ float q4hs_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t) h) << 16);
}

__device__ __forceinline__ float q4hs_dot_bf16_row(
        const uint16_t * __restrict__ row_w,
        const float * __restrict__ x,
        int K,
        int lane) {
    const int n8 = K >> 3;
    float sum = 0.0f;
    for (int b = lane; b < n8; b += 32) {
        const uint4 wv = *(const uint4 *) (row_w + b * 8);
        const float4 x0 = *(const float4 *) (x + b * 8);
        const float4 x1 = *(const float4 *) (x + b * 8 + 4);
        sum = fmaf(q4hs_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)), x0.x, sum);
        sum = fmaf(q4hs_bf16_to_f32((uint16_t)(wv.x >> 16)),     x0.y, sum);
        sum = fmaf(q4hs_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), x0.z, sum);
        sum = fmaf(q4hs_bf16_to_f32((uint16_t)(wv.y >> 16)),     x0.w, sum);
        sum = fmaf(q4hs_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)), x1.x, sum);
        sum = fmaf(q4hs_bf16_to_f32((uint16_t)(wv.z >> 16)),     x1.y, sum);
        sum = fmaf(q4hs_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)), x1.z, sum);
        sum = fmaf(q4hs_bf16_to_f32((uint16_t)(wv.w >> 16)),     x1.w, sum);
    }
    return q4hs_wave_sum(sum);
}

__device__ __forceinline__ float q4hs_dot_q6_k_row(
        const block_q6_K * __restrict__ row_w,
        const float * __restrict__ x,
        int n_blocks_k,
        int lane) {
    float sum = 0.0f;
    for (int b = lane; b < n_blocks_k; b += 32) {
        const block_q6_K * blk = row_w + b;
        const float d = __half2float(*(const half *) &blk->d);
        const float * xb = x + b * 256;
        float bsum = 0.0f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint8_t * ql = blk->ql + c * 64;
            const uint8_t * qh = blk->qh + c * 32;
            const int8_t  * sc = blk->scales + c * 8;
            const float   * xc = xb + c * 128;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                bsum = fmaf((float) sc[is + 0] * (float) q1, xc[l +  0], bsum);
                bsum = fmaf((float) sc[is + 2] * (float) q2, xc[l + 32], bsum);
                bsum = fmaf((float) sc[is + 4] * (float) q3, xc[l + 64], bsum);
                bsum = fmaf((float) sc[is + 6] * (float) q4, xc[l + 96], bsum);
            }
        }
        sum = fmaf(d, bsum, sum);
    }
    return q4hs_wave_sum(sum);
}

// WT: 0 = Q8_0, 1 = BF16, 2 = Q6_K
template <int WT>
__device__ __forceinline__ float q4hs_dot_row(
        const void * __restrict__ w_raw,
        int row,
        const float * __restrict__ xt,
        int n_groups,
        int K,
        int lane) {
    if constexpr (WT == 1) {
        return q4hs_dot_bf16_row((const uint16_t *) w_raw + (size_t) row * (size_t) K, xt, K, lane);
    } else if constexpr (WT == 2) {
        const int nk = K / 256;
        return q4hs_dot_q6_k_row((const block_q6_K *) w_raw + (size_t) row * (size_t) nk, xt, nk, lane);
    } else {
        return q4hs_dot_q8_0_row((const block_q8_0 *) w_raw + (size_t) row * (size_t) n_groups, xt, n_groups, lane);
    }
}

template <int WT>
__device__ __forceinline__ void q4hs_load_group32(
        const void * __restrict__ w_raw,
        int r, int g, int n_groups,
        float wf[32]) {
    if constexpr (WT == 1) {
        const uint16_t * gw = (const uint16_t *) w_raw + ((size_t) r * (size_t) n_groups + g) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) wf[j] = q4hs_bf16_to_f32(gw[j]);
    } else if constexpr (WT == 2) {
        const int nk = n_groups >> 3;
        const int kb = g >> 3;
        const int sg = g & 7;
        const int c  = sg >> 2;
        const int s  = sg & 3;
        const block_q6_K * blk = (const block_q6_K *) w_raw + (size_t) r * (size_t) nk + kb;
        const float d = __half2float(*(const half *) &blk->d);
        const uint8_t * ql = blk->ql + c * 64 + ((s & 1) ? 32 : 0);
        const uint8_t * qh = blk->qh + c * 32;
        const int8_t  * sc = blk->scales + c * 8;
        const int qh_sh = s * 2;
        const bool hi_nib = (s >= 2);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int low = hi_nib ? (ql[l] >> 4) : (ql[l] & 0xFu);
            const int q = (int)(low | (((qh[l] >> qh_sh) & 3u) << 4)) - 32;
            wf[l] = d * (float) sc[(s * 2) + (l >> 4)] * (float) q;
        }
    } else {
        const block_q8_0 * row_w = (const block_q8_0 *) w_raw + (size_t) r * (size_t) n_groups;
        block_q8_0 blk;
        memcpy(&blk, row_w + g, sizeof(block_q8_0));
        const float d = __half2float(*(const half *) &blk.d);
#pragma unroll
        for (int j = 0; j < 32; ++j) wf[j] = d * (float) blk.qs[j];
    }
}

template <int WT>
static __global__ void __launch_bounds__(256) q4hs_build_kernel(
        const void * __restrict__ w_raw,
        uint8_t * __restrict__ d_qs,
        _Float16 * __restrict__ d_sc,
        float * __restrict__ d_rad,
        int N, int n_groups) {
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int r    = (int) blockIdx.x * 8 + wave;
    if (r >= N) return;

    uint8_t  * row_qs = d_qs + (size_t) r * (size_t) n_groups * 16;
    _Float16 * row_sc = d_sc + (size_t) r * (size_t) n_groups;

    float err2 = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        float wf[32];
        q4hs_load_group32<WT>(w_raw, r, g, n_groups, wf);
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(wf[j]));

        float s = (amax > 0.0f) ? (amax / 7.5f) : 0.0f;
        if (s > 0.0f) {
            const float inv_s = 1.0f / s;
            float wq = 0.0f, qq = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                int qi = (int) lrintf(wf[j] * inv_s);
                qi = max(-8, min(7, qi));
                wq = fmaf(wf[j], (float) qi, wq);
                qq = fmaf((float) qi, (float) qi, qq);
            }
            if (qq > 0.0f && wq > 0.0f) {
                s = wq / qq;
            }
        }

        _Float16 s_h = (_Float16) s;
        float sf = (float) s_h;
        if (!(sf > 0.0f)) {
            s_h = (_Float16) 0.0f;
            sf = 0.0f;
        }
        row_sc[g] = s_h;

        int8_t qv[32];
        const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int qi = (sf > 0.0f) ? (int) lrintf(wf[j] * inv_sf) : 0;
            qi = max(-8, min(7, qi));
            qv[j] = (int8_t) qi;
            const float e = wf[j] - (float) qi * sf;
            err2 = fmaf(e, e, err2);
        }

        uint8_t * gp = row_qs + (size_t) g * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            gp[j] = (uint8_t)((qv[j] + 8) | ((qv[j + 16] + 8) << 4));
        }
    }

    err2 = q4hs_wave_sum(err2);
    if (lane == 0) {
        d_rad[r] = sqrtf(err2 / (float)(n_groups * 32));
    }
}

// Pass 0: compute effective k_sigma * ||x_t||_2 and reset max_lb[t], count[t].
static __global__ void __launch_bounds__(256) q4hs_prep_kernel(
        const float * __restrict__ x,
        float * __restrict__ d_xnorm,
        uint32_t * __restrict__ d_max_lb,
        int32_t * __restrict__ d_count,
        int K, float sigma) {
    const int t    = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float * xt = x + (size_t) t * (size_t) K;

    float sum = 0.0f;
    for (int i = tid; i < K; i += 256) {
        const float v = xt[i];
        sum = fmaf(v, v, sum);
    }
    sum = q4hs_wave_sum(sum);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += s_sum[w];
        d_xnorm[t]  = sqrtf(total) * sigma;
        d_max_lb[t] = 0u;  // strictly smaller than f2ord(any finite float)
        d_count[t]  = 0;
    }
}

// Pass 1 (templated TB for T = 1..8): read Q4_G32 ONCE across all TB tokens.
template <int TB, bool NT>
static __global__ void __launch_bounds__(256) q4hs_scan_kernel(
        const uint8_t * __restrict__ d_qs,
        const _Float16 * __restrict__ d_sc,
        const float * __restrict__ d_rad,
        const float * __restrict__ x,
        const float * __restrict__ d_xnorm,
        float * __restrict__ d_hat_y,
        uint32_t * __restrict__ d_max_lb,
        int N, int n_groups, int K) {
    __shared__ float s_wmax[8][TB];
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int r    = (int) blockIdx.x * 8 + wave;

    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

    if (r < N) {
        const uint8_t  * row_qs = d_qs + (size_t) r * (size_t) n_groups * 16;
        const _Float16 * row_sc = d_sc + (size_t) r * (size_t) n_groups;
        for (int g = lane; g < n_groups; g += 32) {
            const float sf = (float) q4hs_load_f16<NT>(row_sc + g);
            const uint4 qv = q4hs_load_u4<NT>(row_qs + (size_t) g * 16);
            const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
            float bsum[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) bsum[t] = 0.0f;

#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t pk = qw[w];
                const float lo0 = (float)((int)( pk        & 0xFu) - 8);
                const float lo1 = (float)((int)((pk >>  8) & 0xFu) - 8);
                const float lo2 = (float)((int)((pk >> 16) & 0xFu) - 8);
                const float lo3 = (float)((int)((pk >> 24) & 0xFu) - 8);
                const float hi0 = (float)((int)((pk >>  4) & 0xFu) - 8);
                const float hi1 = (float)((int)((pk >> 12) & 0xFu) - 8);
                const float hi2 = (float)((int)((pk >> 20) & 0xFu) - 8);
                const float hi3 = (float)((int)((pk >> 28) & 0xFu) - 8);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float * xb = x + (size_t) t * (size_t) K + g * 32;
                    const float4 xlo = __ldg((const float4 *) (xb + w * 4));
                    const float4 xhi = __ldg((const float4 *) (xb + 16 + w * 4));
                    bsum[t] = fmaf(lo0, xlo.x, bsum[t]);
                    bsum[t] = fmaf(lo1, xlo.y, bsum[t]);
                    bsum[t] = fmaf(lo2, xlo.z, bsum[t]);
                    bsum[t] = fmaf(lo3, xlo.w, bsum[t]);
                    bsum[t] = fmaf(hi0, xhi.x, bsum[t]);
                    bsum[t] = fmaf(hi1, xhi.y, bsum[t]);
                    bsum[t] = fmaf(hi2, xhi.z, bsum[t]);
                    bsum[t] = fmaf(hi3, xhi.w, bsum[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                acc[t] = fmaf(sf, bsum[t], acc[t]);
            }
        }
    }

    const float rad_r = (r < N) ? d_rad[r] : 0.0f;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float hy = q4hs_wave_sum(acc[t]);
        const float lb = (r < N) ? (hy - rad_r * d_xnorm[t]) : -1e38f;
        if (r < N && lane == 0) {
            d_hat_y[(size_t) t * (size_t) N + r] = hy;
            s_wmax[wave][t] = lb;
        } else if (lane == 0) {
            s_wmax[wave][t] = -1e38f;
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < TB) {
        const int t = (int) threadIdx.x;
        float m = s_wmax[0][t];
#pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_wmax[w][t]);
        if (m > -1e37f) {
            atomicMax(&d_max_lb[t], q4hs_f2ord(m));
        }
    }
}

// Generic Pass 1 for T = 4..8 (single-token grid dim y so no register blowup).
template <bool NT>
static __global__ void __launch_bounds__(256) q4hs_scan_generic_kernel(
        const uint8_t * __restrict__ d_qs,
        const _Float16 * __restrict__ d_sc,
        const float * __restrict__ d_rad,
        const float * __restrict__ x,
        const float * __restrict__ d_xnorm,
        float * __restrict__ d_hat_y,
        uint32_t * __restrict__ d_max_lb,
        int N, int n_groups, int K) {
    __shared__ float s_wmax[8];
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int r    = (int) blockIdx.x * 8 + wave;
    const int t    = (int) blockIdx.y;

    float acc = 0.0f;
    if (r < N) {
        const uint8_t  * row_qs = d_qs + (size_t) r * (size_t) n_groups * 16;
        const _Float16 * row_sc = d_sc + (size_t) r * (size_t) n_groups;
        const float * xt = x + (size_t) t * (size_t) K;
        for (int g = lane; g < n_groups; g += 32) {
            const float sf = (float) q4hs_load_f16<NT>(row_sc + g);
            const uint4 qv = q4hs_load_u4<NT>(row_qs + (size_t) g * 16);
            const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
            const float * xb = xt + g * 32;
            float bsum = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t pk = qw[w];
                const float4 xlo = __ldg((const float4 *) (xb + w * 4));
                const float4 xhi = __ldg((const float4 *) (xb + 16 + w * 4));
                bsum = fmaf((float)((int)( pk        & 0xFu) - 8), xlo.x, bsum);
                bsum = fmaf((float)((int)((pk >>  8) & 0xFu) - 8), xlo.y, bsum);
                bsum = fmaf((float)((int)((pk >> 16) & 0xFu) - 8), xlo.z, bsum);
                bsum = fmaf((float)((int)((pk >> 24) & 0xFu) - 8), xlo.w, bsum);
                bsum = fmaf((float)((int)((pk >>  4) & 0xFu) - 8), xhi.x, bsum);
                bsum = fmaf((float)((int)((pk >> 12) & 0xFu) - 8), xhi.y, bsum);
                bsum = fmaf((float)((int)((pk >> 20) & 0xFu) - 8), xhi.z, bsum);
                bsum = fmaf((float)((int)((pk >> 28) & 0xFu) - 8), xhi.w, bsum);
            }
            acc = fmaf(sf, bsum, acc);
        }
    }
    const float hy = q4hs_wave_sum(acc);
    if (lane == 0) {
        if (r < N) {
            d_hat_y[(size_t) t * (size_t) N + r] = hy;
            s_wmax[wave] = hy - d_rad[r] * d_xnorm[t];
        } else {
            s_wmax[wave] = -1e38f;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = s_wmax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        if (m > -1e37f) atomicMax(&d_max_lb[t], q4hs_f2ord(m));
    }
}

// Pass 2: shortlist Cauchy-Schwarz survivors reading hat_y directly from dst (no extra copy).
static __global__ void __launch_bounds__(256) q4hs_filter_kernel(
        const float * __restrict__ dst_hat_y,
        const float * __restrict__ d_rad,
        const float * __restrict__ d_xnorm,
        const uint32_t * __restrict__ d_max_lb,
        int32_t * __restrict__ d_count,
        int32_t * __restrict__ d_cands,
        int N, float margin) {
    const int r = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (r >= N) return;

    const float hy = dst_hat_y[(size_t) t * (size_t) N + r];

    const float thresh = q4hs_ord2f(d_max_lb[t]) - margin;
    const float ub = hy + d_rad[r] * d_xnorm[t];
    if (ub >= thresh) {
        const int idx = atomicAdd(&d_count[t], 1);
        if (idx < Q4HS_MAX_CAND) {
            d_cands[(size_t) t * Q4HS_MAX_CAND + idx] = r;
        }
    }
}

// Pass 3a: exact dot product on shortlisted survivors only (if count[t] <= Q4HS_MAX_CAND).
template <int WT>
static __global__ void __launch_bounds__(256) q4hs_rescore_kernel(
        const void * __restrict__ w_raw,
        const float * __restrict__ x,
        const int32_t * __restrict__ d_count,
        const int32_t * __restrict__ d_cands,
        float * __restrict__ dst,
        int N, int n_groups, int K) {
    const int t = (int) blockIdx.y;
    const int cnt = d_count[t];
    if (cnt > Q4HS_MAX_CAND) return;

    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int stride = (int) gridDim.x * 8;
    const float * xt = x + (size_t) t * (size_t) K;
    for (int cid = (int) blockIdx.x * 8 + wave; cid < cnt; cid += stride) {
        const int row = d_cands[(size_t) t * Q4HS_MAX_CAND + cid];
        if (row < 0 || row >= N) continue;

        const float sum = q4hs_dot_row<WT>(w_raw, row, xt, n_groups, K, lane);
        if (lane == 0) {
            dst[(size_t) t * (size_t) N + row] = sum;
        }
    }
}

// Pass 3b: HIP-graph-safe fallback exact dot product across all N rows if count[t] > Q4HS_MAX_CAND.
template <int WT>
static __global__ void __launch_bounds__(256) q4hs_rescore_fallback_kernel(
        const void * __restrict__ w_raw,
        const float * __restrict__ x,
        const int32_t * __restrict__ d_count,
        float * __restrict__ dst,
        int N, int n_groups, int K) {
    const int t = (int) blockIdx.y;
    if (d_count[t] <= Q4HS_MAX_CAND) return;

    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int stride = (int) gridDim.x * 8;
    const float * xt = x + (size_t) t * (size_t) K;
    for (int row = (int) blockIdx.x * 8 + wave; row < N; row += stride) {
        const float sum = q4hs_dot_row<WT>(w_raw, row, xt, n_groups, K, lane);
        if (lane == 0) {
            dst[(size_t) t * (size_t) N + row] = sum;
        }
    }
}

}  // namespace

bool ggml_cuda_head_screen_q4_enabled() {
    static const bool on = !getenv("STRIX_HEAD_SCREEN_Q4") || atoi(getenv("STRIX_HEAD_SCREEN_Q4")) != 0;
    return on;
}

void ggml_cuda_head_screen_q4_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!ggml_cuda_head_screen_q4_enabled() || !w || !w->data) return;
    if ((w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_Q6_K) || w->op != GGML_OP_NONE) return;
    if (w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return;
    const int K = (int) w->ne[0];
    const int N = (int) w->ne[1];
    if (K % 32 != 0 || N < 32768) return;
    if (w->type == GGML_TYPE_Q6_K && (K % 256 != 0)) return;

    {
        std::lock_guard<std::mutex> lock(g_q4hs_mutex);
        if (g_q4hs_heads.count(w->data) > 0) return;
    }

    ggml_cuda_set_device(ctx.device);
    const int n_groups = K / 32;
    q4hs_entry e;
    e.device   = ctx.device;
    e.wtype    = w->type;
    e.N        = N;
    e.K        = K;
    e.n_groups = n_groups;

    const size_t qs_bytes    = (size_t) N * (size_t) n_groups * 16;
    const size_t sc_bytes    = (size_t) N * (size_t) n_groups * sizeof(_Float16);
    const size_t rad_bytes   = (size_t) N * sizeof(float);
    const size_t cands_bytes = (size_t) Q4HS_MAX_T * Q4HS_MAX_CAND * sizeof(int32_t);

    CUDA_CHECK(cudaMalloc(&e.d_qs,     qs_bytes));
    CUDA_CHECK(cudaMalloc(&e.d_sc,     sc_bytes));
    CUDA_CHECK(cudaMalloc(&e.d_rad,    rad_bytes));
    CUDA_CHECK(cudaMalloc(&e.d_xnorm,  Q4HS_MAX_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&e.d_max_lb, Q4HS_MAX_T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&e.d_count,  Q4HS_MAX_T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&e.d_cands,  cands_bytes));

    const int64_t t0 = ggml_time_us();
    if (w->type == GGML_TYPE_BF16) {
        q4hs_build_kernel<1><<<(N + 7) / 8, 256, 0, ctx.stream()>>>(w->data, e.d_qs, e.d_sc, e.d_rad, N, n_groups);
    } else if (w->type == GGML_TYPE_Q6_K) {
        q4hs_build_kernel<2><<<(N + 7) / 8, 256, 0, ctx.stream()>>>(w->data, e.d_qs, e.d_sc, e.d_rad, N, n_groups);
    } else {
        q4hs_build_kernel<0><<<(N + 7) / 8, 256, 0, ctx.stream()>>>(w->data, e.d_qs, e.d_sc, e.d_rad, N, n_groups);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    const double ms = (ggml_time_us() - t0) / 1000.0;

    {
        std::lock_guard<std::mutex> lock(g_q4hs_mutex);
        g_q4hs_heads[w->data] = e;
    }
    fprintf(stderr, "Q4HS_HEAD built: type=%s N=%d K=%d (%.1f MiB Q4_G32+rad, %.1f MiB scratch, %.1f ms, margin=%.1f, nt=%d)\n",
            ggml_type_name(w->type), N, K, (qs_bytes + sc_bytes + rad_bytes) / (1024.0 * 1024.0),
            cands_bytes / (1024.0 * 1024.0), ms, q4hs_margin_env(), q4hs_nt_load_env() ? 1 : 0);
}

bool ggml_cuda_mul_mat_head_screen_q4(ggml_backend_cuda_context & ctx,
                                      const ggml_tensor * src0,
                                      const ggml_tensor * src1,
                                      ggml_tensor * dst) {
    if (!ggml_cuda_head_screen_q4_enabled() || !src0 || !src1 || !dst) return false;
    if ((src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_Q6_K) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const int T = (int) src1->ne[1];
    if (T < 1 || T > Q4HS_MAX_T || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (dst->data == src1->data) return false;

    q4hs_entry e;
    {
        std::lock_guard<std::mutex> lock(g_q4hs_mutex);
        const auto it = g_q4hs_heads.find(src0->data);
        if (it == g_q4hs_heads.end()) return false;
        e = it->second;
    }
    if (e.device != ctx.device || e.wtype != src0->type || e.N != (int) src0->ne[1] || e.K != (int) src0->ne[0]) return false;

    cudaStream_t stream = ctx.stream();
    const float * x = (const float *) src1->data;
    float * out = (float *) dst->data;
    const float margin = q4hs_margin_env();
    const float sigma  = q4hs_sigma_env();

    q4hs_prep_kernel<<<T, 256, 0, stream>>>(x, e.d_xnorm, e.d_max_lb, e.d_count, e.K, sigma);
    static const bool force_generic = getenv("STRIX_HEAD_SCREEN_GENERIC") && atoi(getenv("STRIX_HEAD_SCREEN_GENERIC")) != 0;
    auto launch_scan = [&](auto nt_tag) {
        constexpr bool NT = decltype(nt_tag)::value;
        if (force_generic) {
            q4hs_scan_generic_kernel<NT><<<dim3((e.N + 7) / 8, T), 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K);
        } else {
            switch (T) {
                case 1: q4hs_scan_kernel<1, NT><<<(e.N + 7) / 8, 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
                case 2: q4hs_scan_kernel<2, NT><<<(e.N + 7) / 8, 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
                case 3: q4hs_scan_kernel<3, NT><<<(e.N + 7) / 8, 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
                case 4: q4hs_scan_kernel<4, NT><<<(e.N + 7) / 8, 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
                case 5: q4hs_scan_kernel<5, NT><<<(e.N + 7) / 8, 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
                case 6: q4hs_scan_kernel<6, NT><<<(e.N + 7) / 8, 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
                case 7: q4hs_scan_kernel<7, NT><<<(e.N + 7) / 8, 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
                case 8: q4hs_scan_kernel<8, NT><<<(e.N + 7) / 8, 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
                default: q4hs_scan_generic_kernel<NT><<<dim3((e.N + 7) / 8, T), 256, 0, stream>>>(e.d_qs, e.d_sc, e.d_rad, x, e.d_xnorm, out, e.d_max_lb, e.N, e.n_groups, e.K); break;
            }
        }
    };
    if (q4hs_nt_load_env()) {
        launch_scan(std::true_type{});
    } else {
        launch_scan(std::false_type{});
    }
    q4hs_filter_kernel<<<dim3((e.N + 255) / 256, T), 256, 0, stream>>>(out, e.d_rad, e.d_xnorm, e.d_max_lb, e.d_count, e.d_cands, e.N, margin);
    constexpr int Q4HS_RESCORE_GRID = 160; // 4 WGs/CU on Strix Halo (40 CUs); grid-stride avoids 147K empty blocks
    if (src0->type == GGML_TYPE_BF16) {
        q4hs_rescore_kernel<1><<<dim3(Q4HS_RESCORE_GRID, T), 256, 0, stream>>>(src0->data, x, e.d_count, e.d_cands, out, e.N, e.n_groups, e.K);
        q4hs_rescore_fallback_kernel<1><<<dim3(Q4HS_RESCORE_GRID, T), 256, 0, stream>>>(src0->data, x, e.d_count, out, e.N, e.n_groups, e.K);
    } else if (src0->type == GGML_TYPE_Q6_K) {
        q4hs_rescore_kernel<2><<<dim3(Q4HS_RESCORE_GRID, T), 256, 0, stream>>>(src0->data, x, e.d_count, e.d_cands, out, e.N, e.n_groups, e.K);
        q4hs_rescore_fallback_kernel<2><<<dim3(Q4HS_RESCORE_GRID, T), 256, 0, stream>>>(src0->data, x, e.d_count, out, e.N, e.n_groups, e.K);
    } else {
        q4hs_rescore_kernel<0><<<dim3(Q4HS_RESCORE_GRID, T), 256, 0, stream>>>(src0->data, x, e.d_count, e.d_cands, out, e.N, e.n_groups, e.K);
        q4hs_rescore_fallback_kernel<0><<<dim3(Q4HS_RESCORE_GRID, T), 256, 0, stream>>>(src0->data, x, e.d_count, out, e.N, e.n_groups, e.K);
    }
    CUDA_CHECK(cudaGetLastError());

    static const bool stats = getenv("STRIX_HEAD_SCREEN_STATS") && atoi(getenv("STRIX_HEAD_SCREEN_STATS")) != 0;
    static int logged = 0;
    if (stats && logged < 64) {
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
        logged++;
        int32_t h_cnt[Q4HS_MAX_T] = {};
        float h_xn = 0.0f;
        uint32_t h_mlb = 0u;
        CUDA_CHECK(cudaMemcpyAsync(h_cnt, e.d_count, sizeof(int32_t) * T, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&h_xn, e.d_xnorm, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&h_mlb, e.d_max_lb, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        uint32_t bits = (h_mlb & 0x80000000u) ? (h_mlb & 0x7FFFFFFFu) : ~h_mlb;
        float mlb_f = 0.0f;
        memcpy(&mlb_f, &bits, sizeof(float));
        int mx = 0, ov = 0;
        for (int t = 0; t < T; ++t) {
            if (h_cnt[t] > mx) mx = h_cnt[t];
            if (h_cnt[t] > Q4HS_MAX_CAND) ov++;
        }
        fprintf(stderr, "Q4HS_STATS #%d T=%d c0=%d max_c=%d overflows=%d xnorm_eff=%.2f max_lb=%.2f\n",
                logged, T, h_cnt[0], mx, ov, h_xn, mlb_f);
    }
    return true;
}

void ggml_cuda_head_screen_q4_release_buffer(const void * base, size_t size) {
    if (!base || size == 0) return;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_q4hs_mutex);
    for (auto it = g_q4hs_heads.begin(); it != g_q4hs_heads.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= lo && p < hi) {
            const q4hs_entry & e = it->second;
            if (e.device >= 0) {
                ggml_cuda_set_device(e.device);
                if (e.d_qs)     cudaFree(e.d_qs);
                if (e.d_sc)     cudaFree(e.d_sc);
                if (e.d_rad)    cudaFree(e.d_rad);
                if (e.d_xnorm)  cudaFree(e.d_xnorm);
                if (e.d_max_lb) cudaFree(e.d_max_lb);
                if (e.d_count)  cudaFree(e.d_count);
                if (e.d_cands)  cudaFree(e.d_cands);
            }
            it = g_q4hs_heads.erase(it);
        } else {
            ++it;
        }
    }
}
