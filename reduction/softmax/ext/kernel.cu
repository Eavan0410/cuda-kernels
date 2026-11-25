// Softmax（沿最后一维)
// 语义（和 test_softmax.py 的参考实现一致）：
//   x, out: [M, N] 行优先连续，每一行独立：
//     m_i      = max_j x[i][j]                       ← 一次 max 归约
//     s_i      = Σ_j exp(x[i][j] - m_i)              ← 一次 sum 归约
//     out[i][j] = exp(x[i][j] - m_i) / s_i
//   减去 m_i 是为了数值安全：测试里有 x ≈ 1e4 的行，不减会 exp 溢出成 inf
//
// 迭代路线：
//   v0  一个 block 一行，shared memory 归约，三遍扫描（max → sum → 写回）
//   v1  warp shuffle 归约；N 小（≤1024）时改成一个 warp 一行
//   v2  online softmax：一遍同时算 max 和 sum（扫描次数 3 → 2）
//   v3  float4 向量化、一行缓存在寄存器里
// 对照笔记：08 Chapter5 §3.1；09 Chapter6 §7.1 Safe Softmax、§7.2 Online Softmax
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

constexpr int BLOCK = 256;

__global__ void softmax_v0(const float *x, float *out, int M, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    float sum_exp = 0.0;
    __shared__ float sh_x[BLOCK];
    __shared__ float row_max;
    __shared__ float sh_sum_x[BLOCK];
    __shared__ float row_sum;
    float t_max = -INFINITY;
    float t_sum = 0.0;
    for (int t = tid; t < N; t = t + blockDim.x)
        t_max = fmaxf(t_max, x[blockIdx.x * N + t]);
    sh_x[tid] = t_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
            sh_x[tid] = fmaxf(sh_x[tid + stride], sh_x[tid]);
        __syncthreads();
    }
    if (tid < 32)
    {
        float val = sh_x[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
        }
        if (tid == 0)
            row_max = val;
    }
    __syncthreads();

    for (int t = tid; t < N; t = t + blockDim.x)
    {
        t_sum += expf(x[blockIdx.x * N + t] - row_max);
    }
    sh_sum_x[tid] = t_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
            sh_sum_x[tid] += sh_sum_x[tid + stride];
        __syncthreads();
    }
    if (tid < 32)
    {
        float value = sh_sum_x[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            value += __shfl_down_sync(0xFFFFFFFF, value, offset);
        }
        if (tid == 0)
            row_sum = value;
    }
    __syncthreads();
    for (int t = tid; t < N; t = t + blockDim.x)
    {
        out[blockIdx.x * N + t] = expf(x[blockIdx.x * N + t] - row_max) / row_sum;
    }
}

__global__ void softmax_v1(const float *x, float *out, int M, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    float sum_exp = 0.0;
    __shared__ float sh_x[BLOCK];
    __shared__ float row_max;
    __shared__ float sh_sum_x[BLOCK];
    __shared__ float row_sum;
    float t_max = -INFINITY;
    float t_sum = 0.0;
    for (int t = tid; t < N; t = t + 32)
        t_max = fmaxf(t_max, x[blockIdx.x * N + t]);
    sh_x[tid] = t_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
            sh_x[tid] = fmaxf(sh_x[tid + stride], sh_x[tid]);
        __syncthreads();
    }
    if (tid < 32)
    {
        float val = sh_x[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
        }
        if (tid == 0)
            row_max = val;
    }
    __syncthreads();

    for (int t = tid; t < N; t = t + blockDim.x)
    {
        t_sum += expf(x[blockIdx.x * N + t] - row_max);
    }
    sh_sum_x[tid] = t_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
            sh_sum_x[tid] += sh_sum_x[tid + stride];
        __syncthreads();
    }
    if (tid < 32)
    {
        float value = sh_sum_x[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            value += __shfl_down_sync(0xFFFFFFFF, value, offset);
        }
        if (tid == 0)
            row_sum = value;
    }
    __syncthreads();
    for (int t = tid; t < N; t = t + blockDim.x)
    {
        out[blockIdx.x * N + t] = expf(x[blockIdx.x * N + t] - row_max) / row_sum;
    }
}
// ---------------- host 端发射：按版本分发 ----------------
void launch_softmax(const float *x, float *out, int M, int N, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
    {
        const dim3 grid(M);
        softmax_v0<<<grid, BLOCK, 0, stream>>>(x, out, M, N);
        break;
    }
    default:
        TORCH_CHECK(false, "softmax version ", version, " not implemented yet");
    }
}
