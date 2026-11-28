// MoE 路由：softmax + top-k（+ 可选的权重归一化）
// 语义（和 test_topk_softmax.py 的参考实现一致）：
//   logits: [T, E] fp32 或 bf16，T = token 数，E = 专家数，每个 token 独立：
//     p[e]       = softmax(logits[t])[e]
//     ids[t]     = p 最大的 K 个专家编号，按 p 从大到小排；p 相同时编号小的在前
//     weights[t] = 对应的 p；renormalize 时再除以这 K 个 p 的和
//
// 迭代路线：
//   v0  一个 warp 负责一个 token；每个 lane 在寄存器里存 E/32 个值；
//       softmax 用 warp 归约，top-k 做 K 轮「warp 内求最大值 + 划掉」
//       （输入类型是模板参数：fp32 / bf16 两种都支持，寄存器里一律 float）
//   v1  向量化读：一次读 16 字节（bf16 一次 8 个），lane 和专家的对应关系要重排
// 对照笔记：15 混合精度与MoE §B.1；08 Chapter5 §3.3.6.3；09 Chapter6 §7.1 Safe Softmax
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

// 输入类型 → float（重载：按参数类型自动选）
__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

// Tin = float / __nv_bfloat16；寄存器里一律 float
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

    // ---- 2. 选 top-k：做 K 轮「warp 内找冠军 + 把冠军划掉」----
    // 每一轮都选出当前剩下的最大 p；并列时编号小的赢（测试 "ties -> smallest ids" 查这个）
    float topk_sum = 0.f; // 选中的 K 个 p 之和，第 3 步归一化要用
    float my_w = 0.f;     // 本 lane 保管的那一名的权重（lane j 保管第 j 名）
    int my_e = 0;
    for (int j = 0; j < K; ++j)
    {
        // 2a. lane 内：在自己手里的 TOPK_MAX_VPT 个值里找最大
        float best_v = -INFINITY;
        int best_e = INT_MAX; // 专家编号；INT_MAX = 「还没找到」
#pragma unroll
        for (int i = 0; i < TOPK_MAX_VPT; ++i)
        {
            int e = i * WARP + lane;
            if (best_v < v[i]) // 严格 >：e 递增，并列时保留先见到的小编号
            {
                best_v = v[i];
                best_e = e;
            }
        }

        // 2b. warp 内：蝴蝶交换，(值, 编号) 两个一起换、一起比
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

        // 2c. 冠军的主人把它划掉（逐个 i 比较，避免运行时下标）
#pragma unroll
        for (int i = 0; i < TOPK_MAX_VPT; ++i)
            if (best_e == i * WARP + lane)
                v[i] = -INFINITY;

        // 2d. 记账：第 j 名交给 lane j 保管（K ≤ 32，所以一人最多保管一个）
        //     不再让 lane 0 每轮写一次显存：K 轮串行写 → 最后 K 个 lane 一次并行写
        topk_sum += best_v;
        if (j == lane)
        {
            my_w = best_v;
            my_e = best_e;
        }
    }

    // ---- 3. 归一化 + 写回 ----
    // topk_sum 在 32 个 lane 上相同（2b 用 xor，每轮人人拿到同一个 best_v）
    if (lane < K)
    {
        float w = (renormalize == true) ? my_w / topk_sum : my_w;
        weights[(size_t) t*K+lane] = w;
        ids[(size_t) t*K+lane] = my_e;
    }
}

// ================= v1：向量化读 =================
// 和 v0 只差两处：第 1 步怎么读、v[i] 对应哪个专家。第 2、3 步原样照搬。
// 以 bf16（VEC = 8）为例：
//   v0: lane 0 拿 e = 0, 32, 64, ...  （跨着拿，每次 2 字节，要 8 条读指令）
//   v1: lane 0 拿 e = 0..7，lane 1 拿 8..15 ...（连着拿，1 条 16 字节读指令）
// 第 c 次读：lane 读 [(c·WARP + lane)·VEC, +VEC) → 32 个 lane 合起来仍是连续的 512 字节（合并访存）
// 寄存器下标 i = c·VEC + k（第 c 包里的第 k 个）

// v[i] 对应的专家编号；i 在 #pragma unroll 后是常数，这个函数会被编译器算成常数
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
    constexpr int VEC = 16 / sizeof(Tin); // 一次读 16 字节：fp32 → 4 个，bf16 → 8 个
    float v[TOPK_MAX_VPT];
#pragma unroll
    for (int c = 0; c < TOPK_MAX_VPT / VEC; ++c) // 第 c 次读
    {
        int e0 =(c*WARP + lane)*VEC; // 这次读的 VEC 个专家里第一个的编号
        if (e0 < E)       // E % VEC == 0（host 端保证）→ 这一包要么全在 E 里，要么全在外面
        {
            uint4 pack =*reinterpret_cast<const uint4 *>(row+e0); // 一条指令读 16 字节（uint4 = 4 个 uint32）
            const Tin *elems = reinterpret_cast<const Tin *>(&pack);
#pragma unroll
            for (int k = 0; k < VEC; ++k)
                v[c*VEC+k] = to_float(elems[k]);
        }
        else
        {
#pragma unroll
            for (int k = 0; k < VEC; ++k)
                v[c*VEC+k] = -INFINITY;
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

    // ---- 2. 选 top-k：做 K 轮「warp 内找冠军 + 把冠军划掉」----
    float topk_sum = 0.f; // 选中的 K 个 p 之和，第 3 步归一化要用
    float my_w = 0.f;     // 本 lane 保管的那一名的权重（lane j 保管第 j 名）
    int my_e = 0;
    for (int j = 0; j < K; ++j)
    {
        // 2a. lane 内：在自己手里的 TOPK_MAX_VPT 个值里找最大
        float best_v = -INFINITY;
        int best_e = INT_MAX; // 专家编号；INT_MAX = 「还没找到」
#pragma unroll
        for (int i = 0; i < TOPK_MAX_VPT; ++i)
        {
            int e = v1_expert<Tin>(i, lane);
            if (best_v < v[i]) // 严格 >：e 递增，并列时保留先见到的小编号
            {
                best_v = v[i];
                best_e = e;
            }
        }

        // 2b. warp 内：蝴蝶交换，(值, 编号) 两个一起换、一起比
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

        // 2c. 冠军的主人把它划掉（逐个 i 比较，避免运行时下标）
#pragma unroll
        for (int i = 0; i < TOPK_MAX_VPT; ++i)
            if (best_e == v1_expert<Tin>(i, lane))
                v[i] = -INFINITY;

        // 2d. 第 j 名交给 lane j 保管
        topk_sum += best_v;
        if (j == lane)
        {
            my_w = best_v;
            my_e = best_e;
        }
    }

    // ---- 3. 归一化 + 写回 ----
    // topk_sum 在 32 个 lane 上相同（2b 用 xor，每轮人人拿到同一个 best_v）
    if (lane < K)
    {
        float w = (renormalize == true) ? my_w / topk_sum : my_w;
        weights[(size_t) t*K+lane] = w;
        ids[(size_t) t*K+lane] = my_e;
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
        const int vec = logits_bf16 ? 8 : 4; // 和 kernel 里的 VEC 一致
        // 16 字节读要求地址是 16 的倍数：不满足就退回 v0（逐个读，没有对齐要求）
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
