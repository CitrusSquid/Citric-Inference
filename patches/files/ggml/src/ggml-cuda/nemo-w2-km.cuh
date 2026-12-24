#pragma once

#include "common.cuh"

// In-place K-major repack of NemoChonk ffn_down_exps (MXFP4 [4096, 768, 512])
// with exact clamped-ReLU^2 zero-skipping decode (T=1..16) and bit-identical
// K-major MMQ tile loading for prefill (preserving NEMO_MMQ_PAIR).
// Controlled by STRIX_NEMO_W2_KM (default 1).

bool ggml_cuda_nemo_w2_km_enabled();
void ggml_cuda_nemo_w2_km_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
bool ggml_cuda_nemo_w2_km_is_repacked(const ggml_tensor * w);
bool ggml_cuda_nemo_w2_km_decode(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst);
void ggml_cuda_nemo_w2_km_release_buffer(const void * base, size_t size);
