// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Fused BF16 -> INT8 per-token quantization + row-sum (for U1_OFFSET_BIN)
// + topk_idx/topk_weights staging into the active W4A8 MLS slot.
//
// Numerically matches kernels/w4a8/mega_moe_preprocess_int8.cuh:
//   scale = fmaxf(amax, 1.0e-4f) / 127.0f
//   q = clamp(nearbyintf(x / scale), -127, 127)
// while additionally reducing int32_t row_sum = sum_k q[k] in-register at zero
// extra HBM traffic and storing packed uint64_t {float scale, int32_t row_sum}.

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>

namespace deep_gemm::mega::w4a8_mls {

__device__ static inline float mls_bf16_to_f32(uint16_t x) {
#if defined(__gfx938__)
    return __builtin_hcu_cvt_f32_bf16(x, false, 0, false);
#else
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
#endif
}

__device__ static inline float mls_wave_reduce_max_64(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const int32_t r = __builtin_amdgcn_ds_bpermute(
            (__lane_id() + off) << 2, __builtin_bit_cast(int32_t, v));
        v = fmaxf(v, __builtin_bit_cast(float, r));
    }
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int32_t, v)));
}

__device__ static inline int32_t mls_wave_reduce_sum_64(int32_t v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    return v;
}

__device__ static inline int8_t mls_quantize_i8(float x) {
    float q = nearbyintf(x);
    q = fminf(127.0f, fmaxf(-127.0f, q));
    return static_cast<int8_t>(q);
}

template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16>
__global__ __launch_bounds__(Threads)
void w4a8_mls_preprocess_int8_kernel(
    const uint16_t* __restrict__ x_bf16,
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    int8_t* __restrict__ out_int8,
    uint64_t* __restrict__ out_sfrsum,
    float* __restrict__ out_scale,
    int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights,
    const int rows,
    const int hidden,
    const int topk)
{
    __shared__ float wave_maxes[Threads / 64];
    __shared__ int32_t wave_sums[Threads / 64];
    __shared__ float row_scale;

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t x_row_offset = static_cast<int64_t>(row) * hidden;
    const int64_t topk_row_offset = static_cast<int64_t>(row) * topk;

    if (tid < topk) {
        const int64_t roff = topk_row_offset + tid;
        if constexpr (TopkIdxI64) {
            out_topk_idx[roff] = static_cast<const int64_t*>(topk_idx)[roff];
        } else {
            out_topk_idx[roff] = static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[roff]);
        }
        if constexpr (TopkWeightsBf16) {
            out_topk_weights[roff] = mls_bf16_to_f32(static_cast<const uint16_t*>(topk_weights)[roff]);
        } else {
            out_topk_weights[roff] = static_cast<const float*>(topk_weights)[roff];
        }
    }

    float local_max = 0.0f;
    for (int col = tid * 8; col < hidden; col += Threads * 8) {
        const uint64_t p0 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
        const uint64_t p1 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col + 4);
        const float x0 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0)));
        const float x1 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 16)));
        const float x2 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 32)));
        const float x3 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 48)));
        const float x4 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1)));
        const float x5 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 16)));
        const float x6 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 32)));
        const float x7 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 48)));
        local_max = fmaxf(local_max,
                          fmaxf(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)),
                                fmaxf(fmaxf(x4, x5), fmaxf(x6, x7))));
    }

    const float wave_max = mls_wave_reduce_max_64(local_max);
    if ((tid & 63) == 0) wave_maxes[tid >> 6] = wave_max;
    __syncthreads();

    float block_max = tid < (Threads / 64) ? wave_maxes[tid] : 0.0f;
    if (tid < 64) block_max = mls_wave_reduce_max_64(block_max);
    if (tid == 0) {
        row_scale = fmaxf(block_max, 1.0e-4f) / 127.0f;
        if (out_scale != nullptr) out_scale[row] = row_scale;
    }
    __syncthreads();

    const float inv_scale = 1.0f / row_scale;
    int32_t local_sum = 0;
    for (int col = tid * 8; col < hidden; col += Threads * 8) {
        const uint64_t p0 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
        const uint64_t p1 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col + 4);
        const int8_t q0 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p0)) * inv_scale);
        const int8_t q1 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 16)) * inv_scale);
        const int8_t q2 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 32)) * inv_scale);
        const int8_t q3 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 48)) * inv_scale);
        const int8_t q4 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p1)) * inv_scale);
        const int8_t q5 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 16)) * inv_scale);
        const int8_t q6 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 32)) * inv_scale);
        const int8_t q7 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 48)) * inv_scale);
        local_sum += (int32_t(q0) + int32_t(q1)) + (int32_t(q2) + int32_t(q3))
                   + (int32_t(q4) + int32_t(q5)) + (int32_t(q6) + int32_t(q7));
        const uint64_t packed =
            (uint64_t(uint8_t(q0)) << 0)  | (uint64_t(uint8_t(q1)) << 8)  |
            (uint64_t(uint8_t(q2)) << 16) | (uint64_t(uint8_t(q3)) << 24) |
            (uint64_t(uint8_t(q4)) << 32) | (uint64_t(uint8_t(q5)) << 40) |
            (uint64_t(uint8_t(q6)) << 48) | (uint64_t(uint8_t(q7)) << 56);
        *reinterpret_cast<uint64_t*>(out_int8 + x_row_offset + col) = packed;
    }

    const int32_t wsum = mls_wave_reduce_sum_64(local_sum);
    if ((tid & 63) == 0) wave_sums[tid >> 6] = wsum;
    __syncthreads();
    if (tid == 0) {
        int32_t bsum = 0;
        #pragma unroll
        for (int w = 0; w < Threads / 64; ++w) bsum += wave_sums[w];
        out_sfrsum[row] = uint64_t(__float_as_uint(row_scale)) | (uint64_t(uint32_t(bsum)) << 32);
    }
}

static inline void launch_w4a8_mls_preprocess_int8(
    const void* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    int8_t* out_int8,
    uint64_t* out_sfrsum,
    float* out_scale,
    int64_t* out_topk_idx,
    float* out_topk_weights,
    const int rows,
    const int hidden,
    const int topk,
    const bool topk_idx_i64,
    const bool topk_weights_bf16,
    hipStream_t stream)
{
    if (rows <= 0) return;
    constexpr int kThreads = 256;
    const dim3 grid(rows);
    const dim3 block(kThreads);

#define LAUNCH_MLS_PREPROCESS(I64, BF16) \
    hipLaunchKernelGGL( \
        (w4a8_mls_preprocess_int8_kernel<kThreads, I64, BF16>), \
        grid, block, 0, stream, \
        static_cast<const uint16_t*>(x_bf16), topk_idx, topk_weights, \
        out_int8, out_sfrsum, out_scale, out_topk_idx, out_topk_weights, \
        rows, hidden, topk)

    if (topk_idx_i64) {
        if (topk_weights_bf16) LAUNCH_MLS_PREPROCESS(true, true);
        else                   LAUNCH_MLS_PREPROCESS(true, false);
    } else {
        if (topk_weights_bf16) LAUNCH_MLS_PREPROCESS(false, true);
        else                   LAUNCH_MLS_PREPROCESS(false, false);
    }
#undef LAUNCH_MLS_PREPROCESS
}

}  // namespace deep_gemm::mega::w4a8_mls
