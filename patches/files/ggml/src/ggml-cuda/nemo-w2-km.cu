// SPDX-License-Identifier: MIT
//
// Unified in-place K-major layout for NemoChonk ffn_down_exps (MXFP4 [4096, 768, 512]).
// Exact same byte count per layer (855,638,016 B = 512 experts * 128 kblks * 13,056 B):
//   per (e, kblk):
//     uint8_t scales[768]      (offset 0..767: exact E8M0 scale byte per output row m)
//     uint8_t q[32][384]       (offset 768..13055: channel l in 0..31, byte p = m>>1,
//                               low nibble = row 2p, high nibble = row 2p+1)
//
// Steady-state extra VRAM: 0 bytes (repacked in-place using a ~102 MiB temp scratch).
// Decode (T=1..16): exact ReLU^2 zero-skipping via __ballot(h_lane != 0.0f) per 32-ch kblk.

#include "nemo-w2-km.cuh"
#include "ggml-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace {

constexpr int    W2_KM_K             = 4096;
constexpr int    W2_KM_M             = 768;
constexpr int    W2_KM_E             = 512;
constexpr int    W2_KM_KBLKS         = W2_KM_K / 32;            // 128
constexpr size_t W2_KM_KBLK_BYTES    = 768 + 32 * 384;          // 13,056
constexpr size_t W2_KM_EXPERT_BYTES  = (size_t) W2_KM_KBLKS * W2_KM_KBLK_BYTES; // 1,671,168
constexpr size_t W2_KM_ROW_BYTES     = (size_t) W2_KM_KBLKS * 17;               // 2,176
constexpr int    W2_KM_CHUNK_EXPERTS = 64;                      // 106,954,752 B (~102 MiB)

static std::mutex g_w2_km_mutex;
static std::unordered_set<const void *> g_w2_km_repacked;

__device__ __forceinline__ float w2_km_e8m0_half(uint8_t x) {
    const uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    return __uint_as_float(bits);
}

// One block per (kblk, expert_in_chunk). Zero atomics, deterministic, 100% coalesced writes.
static __global__ void __launch_bounds__(256) w2_km_repack_chunk_kernel(
        const uint8_t * __restrict__ src_chunk,
        uint8_t * __restrict__ dst_chunk) {
    const int kblk = (int) blockIdx.x;
    const int ce   = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;

    const uint8_t * src_exp = src_chunk + (size_t) ce * W2_KM_EXPERT_BYTES;
    uint8_t * dst_kblk = dst_chunk + ((size_t) ce * W2_KM_KBLKS + (size_t) kblk) * W2_KM_KBLK_BYTES;

    // 1. Copy E8M0 scale byte for every output row m in 0..767.
    for (int m = tid; m < W2_KM_M; m += 256) {
        dst_kblk[m] = src_exp[(size_t) m * W2_KM_ROW_BYTES + (size_t) kblk * 17];
    }

    // 2. Transpose 2 adjacent rows (2p, 2p+1) across all 32 channels into q[l][p].
    uint8_t * dst_q = dst_kblk + W2_KM_M;
    for (int p = tid; p < W2_KM_M / 2; p += 256) {
        const uint8_t * qs0 = src_exp + (size_t)(2 * p + 0) * W2_KM_ROW_BYTES + (size_t) kblk * 17 + 1;
        const uint8_t * qs1 = src_exp + (size_t)(2 * p + 1) * W2_KM_ROW_BYTES + (size_t) kblk * 17 + 1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t b0 = qs0[j];
            const uint8_t b1 = qs1[j];
            dst_q[(size_t) j * 384 + p]        = (uint8_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
            dst_q[(size_t)(j + 16) * 384 + p]  = (uint8_t)((b0 >> 4)    | (b1 & 0xF0u));
        }
    }
}

static bool w2_km_nt_load_env() {
    static const bool v = getenv("STRIX_W2_KM_NT") && atoi(getenv("STRIX_W2_KM_NT")) != 0;
    return v;
}

template <bool NT>
__device__ __forceinline__ uint16_t w2_km_load_u16(const void * p) {
#if defined(__clang__)
    if constexpr (NT) return __builtin_nontemporal_load((const uint16_t *) p);
#endif
    return *(const uint16_t *) p;
}

template <bool NT>
__device__ __forceinline__ uint32_t w2_km_load_u32(const void * p) {
#if defined(__clang__)
    if constexpr (NT) return __builtin_nontemporal_load((const uint32_t *) p);
#endif
    return *(const uint32_t *) p;
}

// Deterministic, zero-atomic, zero-memset decode kernel with exact ReLU^2 zero-skipping.
// Grid: (6, n_used, T). Each wave owns 128 output rows (32 lanes * 4 rows = 64 B exact L2 sector per active channel).
// At T=1, 6 * 10 = 60 WGs fill all 40 Strix Halo CUs cleanly.
template <int NWAVES, int BATCH = 0, bool NT = false>
static __global__ void __launch_bounds__(NWAVES * 32) w2_km_decode_kernel(
        const uint8_t * __restrict__ w,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        int64_t ids_s1,
        int64_t x_ne1, int64_t x_s1, int64_t x_s2,
        int64_t d_s1, int64_t d_s2) {
    const int mb   = (int) blockIdx.x;   // 0..5 (128 rows each)
    const int es   = (int) blockIdx.y;   // 0..n_used-1
    const int t    = (int) blockIdx.z;   // 0..T-1
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int expert_id = ids[(int64_t) t * ids_s1 + es];
    if (expert_id < 0 || expert_id >= W2_KM_E) return;

    const uint8_t * expert_base = w + (size_t) expert_id * W2_KM_EXPERT_BYTES;
    const float * h_row = src1 + (int64_t) t * x_s2 + (x_ne1 == 1 ? 0 : (int64_t) es * x_s1);
    float * dst_row = dst + (int64_t) t * d_s2 + (int64_t) es * d_s1;

    float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t L0 = 0x03020100u, L1 = 0x0c080604u;

    auto accum_p = [&](uint32_t p, float hl, float bacc[4]) {
        const uint32_t n4 = (p & 0x0Fu)
                          | (((p >> 4)  & 0x0Fu) << 8)
                          | (((p >> 8)  & 0x0Fu) << 16)
                          | (((p >> 12) & 0x0Fu) << 24);
        const uint32_t m4 = __builtin_amdgcn_perm(L1, L0, n4 & 0x07070707u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = __uint_as_float(__float_as_uint((float)((m4 >> (8 * k)) & 0xFFu)) ^ (((n4 >> (8 * k + 3)) & 1u) << 31));
            bacc[k] = fmaf(v, hl, bacc[k]);
        }
    };

    for (int kblk = wave; kblk < W2_KM_KBLKS; kblk += NWAVES) {
        const float h_lane = h_row[kblk * 32 + lane];
        uint32_t nz = (uint32_t) __ballot(h_lane != 0.0f);
        if (nz == 0u) continue;

        float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t * kblk_ptr = expert_base + (size_t) kblk * W2_KM_KBLK_BYTES;
        const uint8_t * q_base   = kblk_ptr + W2_KM_M + mb * 64 + lane * 2;
        const uint32_t sc4       = (BATCH > 0) ? w2_km_load_u32<NT>(kblk_ptr + mb * 128 + lane * 4) : 0u;

        if constexpr (BATCH >= 2) {
            while (__popc(nz) >= 8) {
                int l[8];
                float hl[8];
                uint32_t p[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    l[i] = __ffs(nz) - 1;
                    nz &= nz - 1;
                    hl[i] = __shfl(h_lane, l[i], 32);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p[i] = w2_km_load_u16<NT>(q_base + (size_t) l[i] * 384);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    accum_p(p[i], hl[i], bacc);
                }
            }
        }
        if constexpr (BATCH >= 1) {
            while (__popc(nz) >= 4) {
                const int l0 = __ffs(nz) - 1; nz &= nz - 1;
                const int l1 = __ffs(nz) - 1; nz &= nz - 1;
                const int l2 = __ffs(nz) - 1; nz &= nz - 1;
                const int l3 = __ffs(nz) - 1; nz &= nz - 1;
                const float hl0 = __shfl(h_lane, l0, 32);
                const float hl1 = __shfl(h_lane, l1, 32);
                const float hl2 = __shfl(h_lane, l2, 32);
                const float hl3 = __shfl(h_lane, l3, 32);
                const uint32_t p0 = w2_km_load_u16<NT>(q_base + (size_t) l0 * 384);
                const uint32_t p1 = w2_km_load_u16<NT>(q_base + (size_t) l1 * 384);
                const uint32_t p2 = w2_km_load_u16<NT>(q_base + (size_t) l2 * 384);
                const uint32_t p3 = w2_km_load_u16<NT>(q_base + (size_t) l3 * 384);
                accum_p(p0, hl0, bacc);
                accum_p(p1, hl1, bacc);
                accum_p(p2, hl2, bacc);
                accum_p(p3, hl3, bacc);
            }
        }
        while (nz) {
            const int l = __ffs(nz) - 1;
            nz &= nz - 1;
            const float hl = __shfl(h_lane, l, 32);
            const uint32_t p  = w2_km_load_u16<NT>(q_base + (size_t) l * 384);
            accum_p(p, hl, bacc);
        }

        const uint32_t sc = (BATCH > 0) ? sc4 : w2_km_load_u32<NT>(kblk_ptr + mb * 128 + lane * 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out_acc[k] = fmaf(bacc[k], w2_km_e8m0_half((uint8_t)((sc >> (8 * k)) & 0xFFu)), out_acc[k]);
        }
    }

    if constexpr (NWAVES > 1) {
        __shared__ float s_red[NWAVES - 1][128];
        if (wave > 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) s_red[wave - 1][lane * 4 + j] = out_acc[j];
        }
        __syncthreads();
        if (wave == 0) {
#pragma unroll
            for (int w_i = 1; w_i < NWAVES; ++w_i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) out_acc[j] += s_red[w_i - 1][lane * 4 + j];
            }
        }
    }

    if (wave == 0) {
        *(float4 *)(dst_row + mb * 128 + lane * 4) = make_float4(out_acc[0], out_acc[1], out_acc[2], out_acc[3]);
    }
}

}  // namespace

bool ggml_cuda_nemo_w2_km_enabled() {
    static const bool on = !getenv("STRIX_NEMO_W2_KM") || atoi(getenv("STRIX_NEMO_W2_KM")) != 0;
    return on;
}

void ggml_cuda_nemo_w2_km_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!ggml_cuda_nemo_w2_km_enabled() || !w || !w->data) return;
    if (w->type != GGML_TYPE_MXFP4 || w->op != GGML_OP_NONE) return;
    if (w->ne[0] != W2_KM_K || w->ne[1] != W2_KM_M || w->ne[2] != W2_KM_E || w->ne[3] != 1) return;
    if (!ggml_is_contiguous(w)) return;

    {
        std::lock_guard<std::mutex> lock(g_w2_km_mutex);
        if (g_w2_km_repacked.count(w->data) > 0) return;
    }

    ggml_cuda_set_device(ctx.device);
    const size_t chunk_bytes = (size_t) W2_KM_CHUNK_EXPERTS * W2_KM_EXPERT_BYTES;
    uint8_t * scratch = nullptr;
    if (cudaMalloc(&scratch, chunk_bytes) != cudaSuccess) {
        fprintf(stderr, "W2_KM scratch alloc failed (%zu B) for %s; staying row-major\n", chunk_bytes, w->name);
        return;
    }

    const int64_t t0 = ggml_time_us();
    uint8_t * base = (uint8_t *) w->data;
    cudaStream_t stream = ctx.stream();
    for (int e0 = 0; e0 < W2_KM_E; e0 += W2_KM_CHUNK_EXPERTS) {
        uint8_t * chunk_ptr = base + (size_t) e0 * W2_KM_EXPERT_BYTES;
        dim3 grid(W2_KM_KBLKS, W2_KM_CHUNK_EXPERTS);
        w2_km_repack_chunk_kernel<<<grid, 256, 0, stream>>>(chunk_ptr, scratch);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(chunk_ptr, scratch, chunk_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(scratch));
    const double ms = (ggml_time_us() - t0) / 1000.0;

    static int logged_count = 0;
    {
        std::lock_guard<std::mutex> lock(g_w2_km_mutex);
        g_w2_km_repacked.insert(w->data);
        logged_count++;
    }
    if (logged_count <= 2 || logged_count == 32) {
        fprintf(stderr, "W2_KM repacked %s (%d layers so far, last=%.1f ms, 0 B steady VRAM)\n",
                w->name, logged_count, ms);
    }
}

bool ggml_cuda_nemo_w2_km_is_repacked(const ggml_tensor * w) {
    if (!w || !w->data) return false;
    std::lock_guard<std::mutex> lock(g_w2_km_mutex);
    return g_w2_km_repacked.count(w->data) > 0;
}

bool ggml_cuda_nemo_w2_km_decode(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    if (!src0 || !src1 || !ids || !dst) return false;
    if (src0->type != GGML_TYPE_MXFP4 || src1->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[0] != W2_KM_K || src0->ne[1] != W2_KM_M || src0->ne[2] != W2_KM_E || src0->ne[3] != 1) return false;
    if (src1->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) || dst->nb[0] != sizeof(float)) return false;

    const int n_used = (int) ids->ne[0];
    const int T      = (int) ids->ne[1];
    if (T < 1 || T > 16 || n_used < 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
    if (src1->ne[0] != W2_KM_K || src1->ne[2] != T || src1->ne[3] != 1) return false;
    if (src1->ne[1] != 1 && src1->ne[1] != n_used) return false;
    if (dst->ne[0] != W2_KM_M || dst->ne[1] != n_used || dst->ne[2] != T || dst->ne[3] != 1) return false;

    dim3 grid(6, n_used, T);
    cudaStream_t stream = ctx.stream();
    const int64_t ids_s1 = (int64_t)(ids->nb[1] / sizeof(int32_t));
    const int64_t x_s1   = (int64_t)(src1->nb[1] / sizeof(float));
    const int64_t x_s2   = (int64_t)(src1->nb[2] / sizeof(float));
    const int64_t d_s1   = (int64_t)(dst->nb[1] / sizeof(float));
    const int64_t d_s2   = (int64_t)(dst->nb[2] / sizeof(float));

    static const int force_nw = getenv("STRIX_W2_KM_NWAVES") ? atoi(getenv("STRIX_W2_KM_NWAVES")) : 0;
    static const int batch_lv = getenv("STRIX_W2_KM_BATCH") ? atoi(getenv("STRIX_W2_KM_BATCH")) : 1;
    const int nw = (force_nw == 1 || force_nw == 2 || force_nw == 4 || force_nw == 8) ? force_nw : (T <= 4 ? 4 : (T <= 8 ? 2 : 1));
    const bool use_nt = w2_km_nt_load_env();
    auto launch_nt = [&](auto nw_tag, auto nt_tag) {
        constexpr int NW = decltype(nw_tag)::value;
        constexpr bool NT = decltype(nt_tag)::value;
        if (batch_lv >= 2) {
            w2_km_decode_kernel<NW, 2, NT><<<grid, NW * 32, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data, (float *) dst->data,
                ids_s1, src1->ne[1], x_s1, x_s2, d_s1, d_s2);
        } else if (batch_lv == 1) {
            w2_km_decode_kernel<NW, 1, NT><<<grid, NW * 32, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data, (float *) dst->data,
                ids_s1, src1->ne[1], x_s1, x_s2, d_s1, d_s2);
        } else {
            w2_km_decode_kernel<NW, 0, NT><<<grid, NW * 32, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data, (float *) dst->data,
                ids_s1, src1->ne[1], x_s1, x_s2, d_s1, d_s2);
        }
    };
    auto launch = [&](auto nw_tag) {
        if (use_nt) launch_nt(nw_tag, std::true_type{});
        else        launch_nt(nw_tag, std::false_type{});
    };
    switch (nw) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
    }
    CUDA_CHECK(cudaGetLastError());
    static const bool dbg = getenv("STRIX_W2_KM_CHECK") && atoi(getenv("STRIX_W2_KM_CHECK")) != 0;
    static int dbg_n = 0;
    if (dbg && dbg_n < 12) {
        dbg_n++;
        const int t_chk = T - 1;
        int32_t e0 = 0, et = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(&e0, (const int32_t *) ids->data, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&et, (const int32_t *) ids->data + (int64_t) t_chk * ids_s1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> h_exp(W2_KM_EXPERT_BYTES);
        std::vector<float> h_x(W2_KM_K);
        std::vector<float> h_dt(8, 0.0f);
        CUDA_CHECK(cudaMemcpy(&h_exp[0], (const uint8_t *)src0->data + (size_t)et * W2_KM_EXPERT_BYTES, W2_KM_EXPERT_BYTES, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_x[0], (const float *)src1->data + (int64_t)t_chk * x_s2, W2_KM_K * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_dt[0], (const float *)dst->data + (int64_t)t_chk * d_s2, 8 * sizeof(float), cudaMemcpyDeviceToHost));
        static const int8_t kv[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        float max_err = 0.0f, ref0 = 0.0f;
        int nz_blks = 0;
        for (int kblk = 0; kblk < W2_KM_KBLKS; ++kblk) {
            bool any = false;
            for (int l = 0; l < 32; ++l) if (h_x[kblk * 32 + l] != 0.0f) any = true;
            if (any) nz_blks++;
        }
        for (int m = 0; m < 8; ++m) {
            float s = 0.0f;
            for (int kblk = 0; kblk < W2_KM_KBLKS; ++kblk) {
                const uint8_t * kp = &h_exp[(size_t)kblk * W2_KM_KBLK_BYTES];
                const uint8_t eb = kp[m];
                const uint32_t bits = (eb < 2) ? (0x00200000u << eb) : ((uint32_t)(eb - 1) << 23);
                float sc = 0.0f; memcpy(&sc, &bits, 4);
                float bs = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t byte = kp[W2_KM_M + l * 384 + (m >> 1)];
                    const int nib = (m & 1) ? (byte >> 4) : (byte & 0xF);
                    bs += (float)kv[nib] * h_x[kblk * 32 + l];
                }
                s += bs * sc;
            }
            if (m == 0) ref0 = s;
            const float err = fabsf(h_dt[m] - s);
            if (err > max_err) max_err = err;
        }
        fprintf(stderr, "W2_KM_CHK #%d %s T=%d n_used=%d nz_kblks=%d/128 ref0=%.5f gpu0=%.5f max_err=%.6g (e0=%d et=%d)\n",
                dbg_n, src0->name, T, n_used, nz_blks, ref0, h_dt[0], max_err, e0, et);
    }
    return true;
}

void ggml_cuda_nemo_w2_km_release_buffer(const void * base, size_t size) {
    if (!base || size == 0) return;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_w2_km_mutex);
    for (auto it = g_w2_km_repacked.begin(); it != g_w2_km_repacked.end(); ) {
        const uintptr_t p = (uintptr_t) *it;
        if (p >= lo && p < hi) it = g_w2_km_repacked.erase(it);
        else ++it;
    }
}
