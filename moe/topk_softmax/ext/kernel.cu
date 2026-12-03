// MoE 路由：softmax + top-k（+ 可选的权重归一化）
// 语义（和 test_topk_softmax.py 的参考实现一致）：
//   logits: [T, E] fp32 或 bf16，T = token 数，E = 专家数，每个 token 独立：
//     p[e]       = softmax(logits[t])[e]
//     ids[t]     = p 最大的 K 个专家编号，按 p 从大到小排；p 相同时编号小的在前
//     weights[t] = 对应的 p；renormalize 时再除以这 K 个 p 的和
//
// 迭代路线：
//   v0  一个 warp 一个 token，寄存器存整行；softmax 用 warp 归约，top-k 做 K 轮 warp argmax
//   v1  16 字节向量化读；E % VEC != 0 或地址未对齐时退回 v0

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <climits>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 4;

__device__ __forceinline__ float warp_max(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFF, v, offset));
    return v;
}

__device__ __forceinline__ float warp_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
    return v;
}

__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename Tin>
__global__ void topk_softmax_v0(const Tin *logits, float *weights, int *ids,
                                int T, int E, int K, bool renormalize)
{
    const int lane = threadIdx.x % WARP;
    const int t = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (t >= T)
        return;
    const Tin *row = logits + (size_t)t * E;

    // ---- 1. 读进寄存器 + softmax ----
    float v[TOPK_MAX_VPT];
#pragma unroll
    for (int i = 0; i < TOPK_MAX_VPT; ++i)
    {
        int e = i * WARP + lane;
        v[i] = (e < E) ? to_float(row[e]) : -INFINITY;
    }

    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < TOPK_MAX_VPT; ++i)
        m = fmaxf(m, v[i]);
    m = warp_max(m);

    float s = 0.f;
#pragma unroll
    for (int i = 0; i < TOPK_MAX_VPT; ++i)
    {
        v[i] = expf(v[i] - m);
        s += v[i];
    }
    s = warp_sum(s);
#pragma unroll
    for (int i = 0; i < TOPK_MAX_VPT; ++i)
        v[i] /= s;

    // ---- 2. top-k：K 轮 warp argmax，并列取小编号 ----
    float topk_sum = 0.f;
    float my_w = 0.f;
    int my_e = 0;
    for (int j = 0; j < K; ++j)
    {
        // 2a. lane 内最大
        float best_v = -INFINITY;
        int best_e = INT_MAX;
#pragma unroll
        for (int i = 0; i < TOPK_MAX_VPT; ++i)
        {
            int e = i * WARP + lane;
            if (best_v < v[i]) // 严格 >：并列保留小编号
            {
                best_v = v[i];
                best_e = e;
            }
        }

        // 2b. warp 内 xor 蝴蝶交换 (值, 编号)
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other_v = __shfl_xor_sync(0xFFFFFFFF, best_v, offset);
            int other_e = __shfl_xor_sync(0xFFFFFFFF, best_e, offset);
            if (best_v < other_v || (best_v == other_v && best_e > other_e))
            {
                best_v = other_v;
                best_e = other_e;
            }
        }

        // 2c. 屏蔽本轮选中的专家（逐个 i 比较，避免运行时下标）
#pragma unroll
        for (int i = 0; i < TOPK_MAX_VPT; ++i)
            if (best_e == i * WARP + lane)
                v[i] = -INFINITY;

        // 2d. lane j 保管第 j 名
        topk_sum += best_v;
        if (j == lane)
        {
            my_w = best_v;
            my_e = best_e;
        }
    }

    // ---- 3. 归一化 + 写回 ----
    if (lane < K)
    {
        float w = (renormalize == true) ? my_w / topk_sum : my_w;
        weights[(size_t)t * K + lane] = w;
        ids[(size_t)t * K + lane] = my_e;
    }
}

// ================= v1：向量化读 =================
// 第 c 次读：lane 读专家 [(c·WARP + lane)·VEC, +VEC)，寄存器下标 i = c·VEC + k

// v[i] 对应的专家编号
template <typename Tin>
__device__ __forceinline__ int v1_expert(int i, int lane)
{
    constexpr int VEC = 16 / sizeof(Tin);
    return (i / VEC * WARP + lane) * VEC + i % VEC;
}

template <typename Tin>
__global__ void topk_softmax_v1(const Tin *logits, float *weights, int *ids,
                                int T, int E, int K, bool renormalize)
{
    const int lane = threadIdx.x % WARP;
    const int t = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (t >= T)
        return;
    const Tin *row = logits + (size_t)t * E;

    // ---- 1. 向量化读进寄存器 + softmax ----
    constexpr int VEC = 16 / sizeof(Tin);
    float v[TOPK_MAX_VPT];
#pragma unroll
    for (int c = 0; c < TOPK_MAX_VPT / VEC; ++c)
    {
        int e0 = (c * WARP + lane) * VEC;
        if (e0 < E) // E % VEC == 0：整包要么全在界内，要么全在界外
        {
            uint4 pack = *reinterpret_cast<const uint4 *>(row + e0);
            const Tin *elems = reinterpret_cast<const Tin *>(&pack);
#pragma unroll
            for (int k = 0; k < VEC; ++k)
                v[c * VEC + k] = to_float(elems[k]);
        }
        else
        {
#pragma unroll
            for (int k = 0; k < VEC; ++k)
                v[c * VEC + k] = -INFINITY;
        }
    }

    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < TOPK_MAX_VPT; ++i)
        m = fmaxf(m, v[i]);
    m = warp_max(m);

    float s = 0.f;
#pragma unroll
    for (int i = 0; i < TOPK_MAX_VPT; ++i)
    {
        v[i] = expf(v[i] - m);
        s += v[i];
    }
    s = warp_sum(s);
#pragma unroll
    for (int i = 0; i < TOPK_MAX_VPT; ++i)
        v[i] /= s;

    // ---- 2. top-k：K 轮 warp argmax，并列取小编号 ----
    float topk_sum = 0.f;
    float my_w = 0.f;
    int my_e = 0;
    for (int j = 0; j < K; ++j)
    {
        // 2a. lane 内最大
        float best_v = -INFINITY;
        int best_e = INT_MAX;
#pragma unroll
        for (int i = 0; i < TOPK_MAX_VPT; ++i)
        {
            int e = v1_expert<Tin>(i, lane);
            if (best_v < v[i]) // 严格 >：并列保留小编号
            {
                best_v = v[i];
                best_e = e;
            }
        }

        // 2b. warp 内 xor 蝴蝶交换 (值, 编号)
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other_v = __shfl_xor_sync(0xFFFFFFFF, best_v, offset);
            int other_e = __shfl_xor_sync(0xFFFFFFFF, best_e, offset);
            if (best_v < other_v || (best_v == other_v && best_e > other_e))
            {
                best_v = other_v;
                best_e = other_e;
            }
        }

        // 2c. 屏蔽本轮选中的专家（逐个 i 比较，避免运行时下标）
#pragma unroll
        for (int i = 0; i < TOPK_MAX_VPT; ++i)
            if (best_e == v1_expert<Tin>(i, lane))
                v[i] = -INFINITY;

        // 2d. lane j 保管第 j 名
        topk_sum += best_v;
        if (j == lane)
        {
            my_w = best_v;
            my_e = best_e;
        }
    }

    // ---- 3. 归一化 + 写回 ----
    if (lane < K)
    {
        float w = (renormalize == true) ? my_w / topk_sum : my_w;
        weights[(size_t)t * K + lane] = w;
        ids[(size_t)t * K + lane] = my_e;
    }
}

// ---------------- host 端发射：按版本分发 ----------------
void launch_topk_softmax(const void *logits, bool logits_bf16, float *weights, int *ids,
                         int T, int E, int K, bool renormalize, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
    {
        const dim3 grid((T + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        if (logits_bf16)
            topk_softmax_v0<__nv_bfloat16><<<grid, WARPS_PER_BLOCK * WARP, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(logits), weights, ids, T, E, K, renormalize);
        else
            topk_softmax_v0<float><<<grid, WARPS_PER_BLOCK * WARP, 0, stream>>>(
                reinterpret_cast<const float *>(logits), weights, ids, T, E, K, renormalize);
        break;
    }
    case 1:
    {
        const dim3 grid((T + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        const int vec = logits_bf16 ? 8 : 4;
        const bool can_vec = reinterpret_cast<uintptr_t>(logits) % 16 == 0 && E % vec == 0;
        if (!can_vec)
            return launch_topk_softmax(logits, logits_bf16, weights, ids, T, E, K, renormalize, 0);
        if (logits_bf16)
            topk_softmax_v1<__nv_bfloat16><<<grid, WARPS_PER_BLOCK * WARP, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(logits), weights, ids, T, E, K, renormalize);
        else
            topk_softmax_v1<float><<<grid, WARPS_PER_BLOCK * WARP, 0, stream>>>(
                reinterpret_cast<const float *>(logits), weights, ids, T, E, K, renormalize);
        break;
    }
    default:
        TORCH_CHECK(false, "topk_softmax version ", version, " not implemented yet");
    }
}
