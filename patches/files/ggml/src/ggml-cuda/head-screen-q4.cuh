#pragma once

#include "common.cuh"

// Magic stored in dst->op_params[2] by nemochonk.cpp to route target lm_head
// (Q8_0, n_tokens in 1..8) through the exact Q4_G32 Cauchy-Schwarz screen +
// exact Q8_0 rescore (100% HIP-graph safe, zero host sync).
#define GGML_CUDA_HEAD_SCREEN_Q4_MAGIC 0x51344853  // 'Q4HS'

bool ggml_cuda_head_screen_q4_enabled();
void ggml_cuda_head_screen_q4_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
bool ggml_cuda_mul_mat_head_screen_q4(ggml_backend_cuda_context & ctx,
                                      const ggml_tensor * src0,
                                      const ggml_tensor * src1,
                                      ggml_tensor * dst);
void ggml_cuda_head_screen_q4_release_buffer(const void * base, size_t size);
