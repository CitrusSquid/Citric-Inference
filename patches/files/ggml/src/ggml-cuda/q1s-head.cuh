#pragma once

#include "common.cuh"

// Magic stored in dst->op_params[2] by nemochonk.cpp to route draft lm_head
// (Q8_0, n_tokens == 1) through the GPU-built 1-bit sign sketch + exact Q8_0 rescore.
#define GGML_CUDA_Q1S_HEAD_MAGIC 0x51315331  // 'Q1S1'

bool ggml_cuda_q1s_head_enabled();
void ggml_cuda_q1s_head_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
bool ggml_cuda_mul_mat_q1s_head(ggml_backend_cuda_context & ctx,
                                  const ggml_tensor * src0,
                                  const ggml_tensor * src1,
                                  ggml_tensor * dst);
void ggml_cuda_q1s_head_release_buffer(const void * base, size_t size);
void ggml_cuda_q1s_head_release_all();
