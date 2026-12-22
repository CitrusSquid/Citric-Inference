#pragma once
#include "common.cuh"
struct ggml_cuda_norm_gated_match { const ggml_tensor * x; const ggml_tensor * w; const ggml_tensor * z; ggml_tensor * dst; float eps; int pre = -1; /* node index of the gate MUL_MAT to compute first (or -1) */ };
bool ggml_cuda_norm_gated_enabled();
int  ggml_cuda_norm_gated_match_at(const ggml_cgraph * cgraph, int i, ggml_cuda_norm_gated_match & m);
void ggml_cuda_op_norm_gated(ggml_backend_cuda_context & ctx, const ggml_cuda_norm_gated_match & m);
int  ggml_cuda_norm_rows_match_at(const ggml_cgraph * cgraph, int i, ggml_cuda_norm_gated_match & m);
struct ggml_cuda_norm_scale_match { const ggml_tensor * x; ggml_tensor * dst; float eps, scale, bias; };
int  ggml_cuda_norm_scale_match_at(const ggml_cgraph * cgraph, int i, ggml_cuda_norm_scale_match & m, int64_t min_rows = 4096);
void ggml_cuda_op_norm_scale(ggml_backend_cuda_context & ctx, const ggml_cuda_norm_scale_match & m);
bool ggml_cuda_rms_rows_plain(const float * x, float * dst, int ncols, int64_t nrows, int64_t nchannels, int64_t nsamples,
        int64_t stride_row, int64_t stride_channel, int64_t stride_sample, float eps, cudaStream_t stream);

// G4: fused Gemma 4 triple RMSNorm on attn_out (shared MLP, expert FFN, and MoE router)
void ggml_cuda_op_gemma4_triple_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * x, const ggml_tensor * w1, const ggml_tensor * w2, const ggml_tensor * w3,
        ggml_tensor * dst1, ggml_tensor * dst2, ggml_tensor * dst3, float eps, float scale3);

// G4: fused Gemma 4 post-FFN chain:
//   t = rms_norm(cur_moe, eps) * w_post2 + cur_mlp
//   out = rms_norm(t, eps) * w_post + attn_out
//   (optional) out *= out_scale
void ggml_cuda_op_gemma4_post_ffn(ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur_moe, const ggml_tensor * cur_mlp, const ggml_tensor * attn_out,
        const ggml_tensor * w_post2, const ggml_tensor * w_post, const ggml_tensor * out_scale,
        ggml_tensor * dst, float eps);
