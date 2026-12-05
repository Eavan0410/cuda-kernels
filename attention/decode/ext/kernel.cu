// 单 token 的 BF16 GQA decode，head dim 为 128，softmax 和输出累加使用 FP32。
//
// 迭代路线
//   V0        单 split，每个 warp 处理一个 query head，逐 token 更新 online softmax，直接写回。
//   V1        每个 split 轮转处理 64-token KV tile，独立 kernel 合并各段的 max、sum 和部分输出。
//   V2        8-token tile 更新 online softmax，对齐时每个 lane 向量化读取四个 BF16。
//   V3        同组 query heads 复用 CTA 内的 K/V，使用 cp.async 双缓冲；未对齐时使用标量搬运。
//   V4（计划）用 BF16 MMA 打包同组 query heads，并在寄存器中转置概率片段以计算 PV。

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

namespace
{
    constexpr int kDim = DECODE_HEAD_DIM;
    constexpr int kWarps = 4;
    constexpr int kTileTokens = 64;
    constexpr int kStride = kDim + 2;
    constexpr float kScale = 0.08838834764831845f;

    __device__ __forceinline__ void accumulate_tokens(
        const __nv_bfloat16 *k, const __nv_bfloat16 *v, int lane, int first, int end,
        const float (&query)[4], float (&acc)[4], float &maximum, float &sum)
    {
        for (int t = first; t < end; ++t)
        {
            const size_t offset = static_cast<size_t>(t) * kDim + lane;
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

    // V0: one warp reads the full KV prefix and writes the normalized output.
    __global__ void decode_v0_kernel(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                                     const __nv_bfloat16 *v, __nv_bfloat16 *out,
                                     int rows, int hq, int hkv, int tokens)
    {
        const int row = blockIdx.x * kWarps + threadIdx.x / 32;
        if (row >= rows)
            return;

        const int lane = threadIdx.x % 32;
        const size_t head = static_cast<size_t>(row / hq) * hkv + (row % hq) / (hq / hkv);
        const size_t kv_offset = head * tokens * kDim;
        const size_t q_offset = static_cast<size_t>(row) * kDim + lane;
        float query[4], acc[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            query[i] = __bfloat162float(q[q_offset + 32 * i]);

        float maximum = -CUDART_INF_F, sum = 0.0f;
        accumulate_tokens(k + kv_offset, v + kv_offset, lane, 0, tokens,
                          query, acc, maximum, sum);

#pragma unroll
        for (int i = 0; i < 4; ++i)
            out[q_offset + 32 * i] = __float2bfloat16(acc[i] / sum);
    }

    // V1: each warp saves the unnormalized state for its assigned KV tiles.
    __global__ void decode_v1_kernel(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                                     const __nv_bfloat16 *v, float *partial,
                                     int rows, int hq, int hkv, int tokens, int splits)
    {
        const int work = blockIdx.x * kWarps + threadIdx.x / 32;
        if (work >= rows * splits)
            return;

        const int row = work / splits;
        const int split = work % splits;
        const int lane = threadIdx.x % 32;
        const size_t head = static_cast<size_t>(row / hq) * hkv + (row % hq) / (hq / hkv);
        const size_t kv_offset = head * tokens * kDim;
        const size_t q_offset = static_cast<size_t>(row) * kDim + lane;
        float query[4], acc[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            query[i] = __bfloat162float(q[q_offset + 32 * i]);

        float maximum = -CUDART_INF_F, sum = 0.0f;
        // Split s handles tiles s, s + splits, and so on.
        for (long long tile = split * kTileTokens; tile < tokens; tile += splits * kTileTokens)
        {
            const int first = static_cast<int>(tile);
            const int end = first + min(kTileTokens, tokens - first);
            accumulate_tokens(k + kv_offset, v + kv_offset, lane, first, end,
                              query, acc, maximum, sum);
        }

        float *dst = partial + static_cast<size_t>(work) * kStride;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst[lane + 32 * i] = acc[i];
        if (lane == 0)
        {
            dst[kDim] = maximum;
            dst[kDim + 1] = sum;
        }
    }

    constexpr int kMathTile = 8;
    constexpr int kChunksPerTile = kTileTokens / kMathTile;
    constexpr int kSharedWarps = 8;

    __device__ __forceinline__ void load_four(const __nv_bfloat16 *src, bool aligned, float (&data)[4])
    {
        if (aligned)
        {
            const uint2 packed = *reinterpret_cast<const uint2 *>(src);
            data[0] = __bfloat162float(__ushort_as_bfloat16(packed.x & 0xffff));
            data[1] = __bfloat162float(__ushort_as_bfloat16(packed.x >> 16));
            data[2] = __bfloat162float(__ushort_as_bfloat16(packed.y & 0xffff));
            data[3] = __bfloat162float(__ushort_as_bfloat16(packed.y >> 16));
        }
        else
        {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                data[i] = __bfloat162float(src[i]);
        }
    }

    __device__ __forceinline__ void accumulate_tile(
        const __nv_bfloat16 *k, const __nv_bfloat16 *v, int col, int count, bool aligned,
        const float (&query)[4], float (&acc)[4], float &maximum, float &sum)
    {
        float scores[kMathTile];
        float tile_max = -CUDART_INF_F;
#pragma unroll
        for (int t = 0; t < kMathTile; ++t)
        {
            if (t < count)
            {
                float key[4];
                load_four(k + t * kDim + col, aligned, key);
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    dot = fmaf(query[i], key[i], dot);
                for (int hop = 16; hop > 0; hop /= 2)
                    dot += __shfl_down_sync(0xffffffffu, dot, hop);
                scores[t] = __shfl_sync(0xffffffffu, dot, 0) * kScale;
                tile_max = fmaxf(tile_max, scores[t]);
            }
        }
        const float next_max = fmaxf(maximum, tile_max);
        const float alpha = expf(maximum - next_max);
        maximum = next_max;
        sum *= alpha;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            acc[i] *= alpha;
#pragma unroll
        for (int t = 0; t < kMathTile; ++t)
        {
            if (t < count)
            {
                const float p = expf(scores[t] - maximum);
                sum += p;
                float value[4];
                load_four(v + t * kDim + col, aligned, value);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[i] = fmaf(p, value[i], acc[i]);
            }
        }
    }

    __device__ __forceinline__ long long next_chunk(long long token, int splits)
    {
        const bool end_of_tile = (token / kMathTile) % kChunksPerTile == kChunksPerTile - 1;
        return token + kMathTile + (end_of_tile ? (splits - 1) * kTileTokens : 0);
    }

    __device__ __forceinline__ void store_tile_result(
        __nv_bfloat16 *out, float *partial, int row, int split, int splits, int col,
        const float (&acc)[4], float maximum, float sum)
    {
        if (splits == 1)
        {
            auto *dst = out + static_cast<size_t>(row) * kDim + col;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dst[i] = __float2bfloat16(acc[i] / sum);
        }
        else
        {
            float *dst = partial + (static_cast<size_t>(row) * splits + split) * kStride;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dst[col + i] = acc[i];
            if (col == 0)
            {
                dst[kDim] = maximum;
                dst[kDim + 1] = sum;
            }
        }
    }

    // V2: warp-private tiles with one update of the running softmax scale per tile.
    __global__ void decode_v2_kernel(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                                     const __nv_bfloat16 *v, __nv_bfloat16 *out, float *partial,
                                     int rows, int hq, int hkv, int tokens, int splits)
    {
        const int work = blockIdx.x * kWarps + threadIdx.x / 32;
        if (work >= rows * splits)
            return;
        const int row = work / splits;
        const int split = work % splits;
        const int col = (threadIdx.x % 32) * 4;
        const size_t head = static_cast<size_t>(row / hq) * hkv + (row % hq) / (hq / hkv);
        const size_t kv_offset = head * tokens * kDim;
        const auto *query_ptr = q + static_cast<size_t>(row) * kDim + col;

        float query[4], acc[4] = {};
        load_four(query_ptr, (reinterpret_cast<std::uintptr_t>(query_ptr) & 7u) == 0, query);
        const bool aligned = ((reinterpret_cast<std::uintptr_t>(k) | reinterpret_cast<std::uintptr_t>(v)) & 7u) == 0;
        float maximum = -CUDART_INF_F, sum = 0.0f;
        for (long long t = split * kTileTokens; t < tokens; t = next_chunk(t, splits))
        {
            const size_t offset = kv_offset + static_cast<size_t>(t) * kDim;
            accumulate_tile(k + offset, v + offset, col, min(kMathTile, tokens - static_cast<int>(t)),
                            aligned, query, acc, maximum, sum);
        }
        store_tile_result(out, partial, row, split, splits, col, acc, maximum, sum);
    }

    __device__ __forceinline__ void stage_kv(const __nv_bfloat16 *k, const __nv_bfloat16 *v,
                                             __nv_bfloat16 *sk, __nv_bfloat16 *sv,
                                             int count, bool aligned)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (aligned)
        {
            constexpr int kElemsPerCopy = 8;
            const int copies = count * kDim / kElemsPerCopy;
            for (int i = threadIdx.x; i < 2 * copies; i += blockDim.x)
            {
                const bool is_key = i < copies;
                const int offset = (is_key ? i : i - copies) * kElemsPerCopy;
                const auto *src = (is_key ? k : v) + offset;
                const auto dst = static_cast<unsigned>(__cvta_generic_to_shared((is_key ? sk : sv) + offset));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            return;
        }
#endif
        for (int i = threadIdx.x; i < count * kDim; i += blockDim.x)
        {
            sk[i] = k[i];
            sv[i] = v[i];
        }
    }

    __device__ __forceinline__ void wait_for_kv()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
    }

    // V3: the CTA stages K and V once for up to eight query heads.
    __global__ void decode_v3_kernel(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                                     const __nv_bfloat16 *v, __nv_bfloat16 *out, float *partial,
                                     int hq, int hkv, int tokens, int splits)
    {
        const int group = hq / hkv;
        const int groups_per_head = 1 + (group - 1) / kSharedWarps;
        const int split = blockIdx.x % splits;
        const int query_group = blockIdx.x / splits;
        const int head = query_group / groups_per_head;
        const int group_lane = (query_group % groups_per_head) * kSharedWarps + threadIdx.x / 32;
        const int col = (threadIdx.x % 32) * 4;
        const bool active = group_lane < group;
        const size_t kv_offset = static_cast<size_t>(head) * tokens * kDim;

        __shared__ __align__(16) __nv_bfloat16 sk[2][kMathTile * kDim];
        __shared__ __align__(16) __nv_bfloat16 sv[2][kMathTile * kDim];
        const bool aligned = ((reinterpret_cast<std::uintptr_t>(k) | reinterpret_cast<std::uintptr_t>(v)) & 15u) == 0;

        int row = 0;
        float query[4], acc[4] = {};
        if (active)
        {
            row = head * group + group_lane;
            const auto *query_ptr = q + static_cast<size_t>(row) * kDim + col;
            load_four(query_ptr, (reinterpret_cast<std::uintptr_t>(query_ptr) & 7u) == 0, query);
        }

        float maximum = -CUDART_INF_F, sum = 0.0f;
        const long long first = split * kTileTokens;
        if (first < tokens)
        {
            const size_t offset = kv_offset + static_cast<size_t>(first) * kDim;
            stage_kv(k + offset, v + offset, sk[0], sv[0], min(kMathTile, tokens - static_cast<int>(first)), aligned);
            wait_for_kv();
        }
        int stage = 0;
        for (long long t = first; t < tokens; stage ^= 1)
        {
            const long long next = next_chunk(t, splits);
            if (next < tokens)
            {
                const size_t offset = kv_offset + static_cast<size_t>(next) * kDim;
                stage_kv(k + offset, v + offset, sk[stage ^ 1], sv[stage ^ 1],
                         min(kMathTile, tokens - static_cast<int>(next)), aligned);
            }
            if (active)
            {
                accumulate_tile(sk[stage], sv[stage], col, min(kMathTile, tokens - static_cast<int>(t)),
                                true, query, acc, maximum, sum);
            }
            wait_for_kv();
            t = next;
        }
        if (active)
            store_tile_result(out, partial, row, split, splits, col, acc, maximum, sum);
    }

    __global__ void decode_merge_kernel(const float *partial, __nv_bfloat16 *out, int rows, int splits)
    {
        const int row = blockIdx.x * kWarps + threadIdx.x / 32;
        if (row >= rows)
            return;
        const int lane = threadIdx.x % 32;
        const float *state = partial + static_cast<size_t>(row) * splits * kStride;
        float maximum = -CUDART_INF_F;
        for (int s = lane; s < splits; s += 32)
            maximum = fmaxf(maximum, state[s * kStride + kDim]);
        for (int hop = 16; hop > 0; hop /= 2)
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, hop));
        maximum = __shfl_sync(0xffffffffu, maximum, 0);

        float sum = 0.0f, acc[4] = {};
        for (int s = 0; s < splits; ++s)
        {
            const float *src = state + s * kStride;
            const float alpha = src[kDim + 1] > 0.0f ? expf(src[kDim] - maximum) : 0.0f;
            sum = fmaf(src[kDim + 1], alpha, sum);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[i] = fmaf(src[lane + 32 * i], alpha, acc[i]);
        }
        auto *dst = out + static_cast<size_t>(row) * kDim;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst[lane + 32 * i] = __float2bfloat16(acc[i] / sum);
    }
} // namespace

void launch_flash_decoding(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                           const __nv_bfloat16 *v, __nv_bfloat16 *out,
                           float *partial, int rows, int hq, int hkv, int tokens, int splits,
                           int version)
{
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int threads = 32 * kWarps;
    switch (version)
    {
    case 0:
        decode_v0_kernel<<<(rows + kWarps - 1) / kWarps, threads, 0, stream>>>(
            q, k, v, out, rows, hq, hkv, tokens);
        break;
    case 1:
        decode_v1_kernel<<<(rows * splits + kWarps - 1) / kWarps, threads, 0, stream>>>(
            q, k, v, partial, rows, hq, hkv, tokens, splits);
        decode_merge_kernel<<<(rows + kWarps - 1) / kWarps, threads, 0, stream>>>(partial, out, rows, splits);
        break;
    case 2:
        decode_v2_kernel<<<(rows * splits + kWarps - 1) / kWarps, threads, 0, stream>>>(
            q, k, v, out, partial, rows, hq, hkv, tokens, splits);
        if (splits > 1)
            decode_merge_kernel<<<(rows + kWarps - 1) / kWarps, threads, 0, stream>>>(partial, out, rows, splits);
        break;
    case 3:
    {
        const int group = hq / hkv;
        const int groups_per_head = 1 + (group - 1) / kSharedWarps;
        const int blocks = (rows / group) * groups_per_head * splits;
        decode_v3_kernel<<<blocks, kSharedWarps * 32, 0, stream>>>(
            q, k, v, out, partial, hq, hkv, tokens, splits);
        if (splits > 1)
            decode_merge_kernel<<<(rows + kWarps - 1) / kWarps, threads, 0, stream>>>(partial, out, rows, splits);
        break;
    }
    default:
        TORCH_CHECK(false, "unsupported decode version");
    }
}
