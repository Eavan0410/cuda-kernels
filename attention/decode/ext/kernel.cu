#include <cuda_runtime.h>
#include <math_constants.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"

namespace {
constexpr int kDim = DECODE_HEAD_DIM;
constexpr int kWarps = 4;
constexpr int kTileTokens = 64;
constexpr int kStride = kDim + 2;
constexpr float kScale = 0.08838834764831845f;

template <bool Split>
__global__ void decode_warps(const __nv_bfloat16* q, const __nv_bfloat16* k,
                             const __nv_bfloat16* v, __nv_bfloat16* out,
                             float* partial, int rows, int hq, int hkv, int tokens, int splits) {
    const int work = blockIdx.x * kWarps + threadIdx.x / 32;
    if (work >= rows * splits) return;
    const int row = work / splits;
    const int split = work % splits;
    const int lane = threadIdx.x % 32;
    const size_t head = static_cast<size_t>(row / hq) * hkv + (row % hq) / (hq / hkv);
    const size_t kv_offset = head * tokens * kDim;

    float query[4], acc[4] = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        query[i] = __bfloat162float(q[static_cast<size_t>(row) * kDim + lane + 32 * i]);

    float maximum = -CUDART_INF_F, sum = 0.0f;
    // Split s handles tiles s, s + splits, and so on.
    for (long long tile = split * kTileTokens; tile < tokens; tile += splits * kTileTokens) {
        const int first = static_cast<int>(tile);
        const int count = min(kTileTokens, tokens - first);
        for (int t = first; t < first + count; ++t) {
            const size_t offset = kv_offset + static_cast<size_t>(t) * kDim + lane;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                dot = fmaf(query[i], __bfloat162float(k[offset + 32 * i]), dot);
            for (int hop = 16; hop > 0; hop /= 2)
                dot += __shfl_down_sync(0xffffffffu, dot, hop);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * kScale;
            const float next_max = fmaxf(maximum, score);
            const float alpha = expf(maximum - next_max), p = expf(score - next_max);
            sum = fmaf(sum, alpha, p);
            maximum = next_max;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[i] = fmaf(p, __bfloat162float(v[offset + 32 * i]), alpha * acc[i]);
        }
    }
    if constexpr (Split) {
        float* dst = partial + static_cast<size_t>(work) * kStride;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = acc[i];
        if (lane == 0) {
            dst[kDim] = maximum;
            dst[kDim + 1] = sum;
        }
    } else {
        auto* dst = out + static_cast<size_t>(row) * kDim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = __float2bfloat16(acc[i] / sum);
    }
}

__global__ void merge_splits(const float* partial, __nv_bfloat16* out, int rows, int splits) {
    const int row = blockIdx.x * kWarps + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const float* state = partial + static_cast<size_t>(row) * splits * kStride;
    float maximum = -CUDART_INF_F;
    for (int s = lane; s < splits; s += 32)
        maximum = fmaxf(maximum, state[s * kStride + kDim]);
    for (int hop = 16; hop > 0; hop /= 2)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, hop));
    maximum = __shfl_sync(0xffffffffu, maximum, 0);

    float sum = 0.0f, acc[4] = {};
    for (int s = 0; s < splits; ++s) {
        const float* src = state + s * kStride;
        const float alpha = src[kDim + 1] > 0.0f ? expf(src[kDim] - maximum) : 0.0f;
        sum = fmaf(src[kDim + 1], alpha, sum);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(src[lane + 32 * i], alpha, acc[i]);
    }
    auto* dst = out + static_cast<size_t>(row) * kDim;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = __float2bfloat16(acc[i] / sum);
}
} // namespace

void launch_flash_decoding(const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, __nv_bfloat16* out,
                           float* partial, int rows, int hq, int hkv, int tokens, int splits) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int threads = 32 * kWarps;
    if (splits == 1) {
        decode_warps<false><<<(rows + kWarps - 1) / kWarps, threads, 0, stream>>>(
            q, k, v, out, partial, rows, hq, hkv, tokens, splits);
    } else {
        decode_warps<true><<<(rows * splits + kWarps - 1) / kWarps, threads, 0, stream>>>(
            q, k, v, out, partial, rows, hq, hkv, tokens, splits);
        merge_splits<<<(rows + kWarps - 1) / kWarps, threads, 0, stream>>>(partial, out, rows, splits);
    }
}
