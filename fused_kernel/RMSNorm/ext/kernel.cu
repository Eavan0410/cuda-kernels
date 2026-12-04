// RMSNorm 前向
// 语义（和 test_rmsnorm.py 的参考实现一致，同 LLaMA / Qwen 的 RMSNorm）：
//   x, out: [M, N] 行优先连续；weight: [N]。每一行独立：
//     ms_i      = (1/N) Σ_j x[i][j]^2                 ← 一次 sum 归约（没有减均值）
//     out[i][j] = x[i][j] * rsqrt(ms_i + eps) * weight[j]
//
// 版本：
//   v0  一个 block 一行，shared memory 树形归约，两遍（求 Σx² → 写回）
//   v1  warp shuffle 归约；
//   v2  一个 warp 一行，float4 向量化读写（注意尾部）
//   v3  对齐的 128 列输入使用寄存器缓存，其余输入走 v2
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"
#include <cstdint>

__global__ void rmsnorm_v0_kernel(const float *x, const float *weight, float *out,
                                  int M, int N, float eps)
{
    int tid = threadIdx.x;
    __shared__ float t_sum[256];
    float sum = 0.0f;
    for (unsigned int t = tid; t < static_cast<unsigned int>(N); t += blockDim.x)
    {
        sum += x[blockIdx.x * N + t] * x[blockIdx.x * N + t];
    }
    t_sum[tid] = sum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1)
    {
        if (tid < offset)
        {
            t_sum[tid] += t_sum[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        t_sum[0] = t_sum[0] / N;
    }
    __syncthreads();
    for (unsigned int t = tid; t < static_cast<unsigned int>(N); t += blockDim.x)
    {
        out[blockIdx.x * N + t] = x[blockIdx.x * N + t] * rsqrt(t_sum[0] + eps) * weight[t];
    }
}

__global__ void rmsnorm_v1_kernel(const float *x, const float *weight, float *out,
                                  int M, int N, float eps)
{
    int tid = threadIdx.x;
    __shared__ float t_sum[256];
    float sum = 0.0f;
    for (unsigned int t = tid; t < static_cast<unsigned int>(N); t += blockDim.x)
    {
        sum += x[blockIdx.x * N + t] * x[blockIdx.x * N + t];
    }
    t_sum[tid] = sum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1)
    {
        if (tid < offset)
        {
            t_sum[tid] += t_sum[tid + offset];
        }
        __syncthreads();
    }
    if (tid < 32)
    {
        float val = t_sum[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
        if (tid == 0)
        {
            t_sum[0] = val / N;
        }
    }
    __syncthreads();
    for (unsigned int t = tid; t < static_cast<unsigned int>(N); t += blockDim.x)
    {
        out[blockIdx.x * N + t] = x[blockIdx.x * N + t] * rsqrt(t_sum[0] + eps) * weight[t];
    }
}

__global__ void rmsnorm_v2_kernel(const float *x, const float *weight, float *out,
                                  int M, int N, float eps)
{
    int tid = threadIdx.x;
    int laneid = tid % 32;
    int warpid = blockIdx.x * (blockDim.x / 32) + tid / 32;
    if (warpid >= M)
        return;
    float sum = 0.0f;
    const float *row = x + warpid * N;
    if (reinterpret_cast<std::uintptr_t>(row) % 16 == 0)
    {
        for (unsigned int t = laneid * 4; t + 3 < static_cast<unsigned int>(N); t += 4 * 32)
        {
            const float4 val = *reinterpret_cast<const float4 *>(row + t);
            sum += val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
        }
        int count = N % 4;
        int tail_start = N - count;
        if (laneid < count)
        {
            float value = row[tail_start + laneid];
            sum += value * value;
        }
    }
    else
    {
        for (unsigned int t = laneid; t < static_cast<unsigned int>(N); t += 32)
        {
            sum += row[t] * row[t];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }
    float scale = 0.0f;
    if (laneid == 0)
        scale = rsqrtf(sum / N + eps);
    scale = __shfl_sync(0xFFFFFFFF, scale, 0);
    float *out_row = out + warpid * N;
    if ((reinterpret_cast<std::uintptr_t>(row) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(out_row) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(weight) % 16 == 0))
    {
        for (unsigned int t = laneid * 4; t + 3 < static_cast<unsigned int>(N); t += 32 * 4)
        {
            const float4 vals = *reinterpret_cast<const float4 *>(row + t);
            const float4 w = *reinterpret_cast<const float4 *>(weight + t);
            float4 outcome;
            outcome.x = vals.x * scale * w.x;
            outcome.y = vals.y * scale * w.y;
            outcome.z = vals.z * scale * w.z;
            outcome.w = vals.w * scale * w.w;
            *reinterpret_cast<float4 *>(out_row + t) = outcome;
        }
        int count = N % 4;
        int tail_start = N - count;
        if (laneid < count)
        {
            out[warpid * N + tail_start + laneid] = row[tail_start + laneid] * scale * weight[tail_start + laneid];
        }
    }
    else
    {
        for (unsigned int t = laneid; t < static_cast<unsigned int>(N); t += 32)
        {
            out[N * warpid + t] = row[t] * scale * weight[t];
        }
    }
}

__global__ void rmsnorm_v3_kernel(const float *x, const float *weight, float *out,
                                  int M, int N, float eps)
{
    int tid = threadIdx.x;
    int laneid = tid % 32;
    int warpid = blockIdx.x * (blockDim.x / 32) + tid / 32;

    if (warpid >= M)
        return;
    int t = laneid * 4;
    float sum = 0.0f;
    const float *row = x + warpid * N;
    const float4 vals = *reinterpret_cast<const float4 *>(row + t);
    sum = vals.x * vals.x + vals.y * vals.y + vals.z * vals.z + vals.w * vals.w;

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }
    float scale = 0.0f;
    if (laneid == 0)
        scale = rsqrtf(sum / N + eps);
    scale = __shfl_sync(0xFFFFFFFF, scale, 0);
    float *out_row = out + warpid * N;

    float4 outcome;
    outcome.x = vals.x * scale * weight[t];
    outcome.y = vals.y * scale * weight[t + 1];
    outcome.z = vals.z * scale * weight[t + 2];
    outcome.w = vals.w * scale * weight[t + 3];
    *reinterpret_cast<float4 *>(out_row + t) = outcome;
}

// ---------------- host 端发射 ----------------
void launch_rmsnorm(const float *x, const float *weight, float *out, int M, int N, float eps, int version)
{
    const int threads = 256;
    const dim3 grid(M);
    const dim3 warp_grid(1 + (M - 1) / (threads / 32));
    const auto stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
        rmsnorm_v0_kernel<<<grid, threads, 0, stream>>>(x, weight, out, M, N, eps);
        break;
    case 1:
        rmsnorm_v1_kernel<<<grid, threads, 0, stream>>>(x, weight, out, M, N, eps);
        break;
    case 2:
        rmsnorm_v2_kernel<<<warp_grid, threads, 0, stream>>>(x, weight, out, M, N, eps);
        break;
    case 3:
        if ((N == 128) && (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
            (reinterpret_cast<std::uintptr_t>(out) % 16 == 0))
            rmsnorm_v3_kernel<<<warp_grid, threads, 0, stream>>>(x, weight, out, M, N, eps);
        else
        {
            rmsnorm_v2_kernel<<<warp_grid, threads, 0, stream>>>(x, weight, out, M, N, eps);
        }
        break;
    default:
        TORCH_CHECK(false, "RMSNorm version ", version, " is not implemented");
    }
}
