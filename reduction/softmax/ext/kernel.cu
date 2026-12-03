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
//   v1  一个 warp 一行，用 warp shuffle 分别归约 max 和 sum
//   v2  online softmax：一遍同时算 max 和 sum（扫描次数 3 → 2）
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
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int warps_per_block = blockDim.x / 32;
    int row = blockIdx.x * warps_per_block + warp_id;
    float t_max = -INFINITY;
    float t_sum = 0.0f;
    if (row >= M)
        return;
    for (int t = lane_id; t < N; t = t + 32)
    {
        t_max = fmaxf(t_max, x[row * N + t]);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        t_max = fmaxf(t_max, __shfl_down_sync(0xFFFFFFFF, t_max, offset));
    }
    float row_max = __shfl_sync(0xFFFFFFFF, t_max, 0);
    for (int t = lane_id; t < N; t = t + 32)
    {
        t_sum += exp(x[row * N + t] - row_max);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        t_sum += __shfl_down_sync(0xFFFFFFFF, t_sum, offset);
    }
    float row_sum = __shfl_sync(0xFFFFFFFF, t_sum, 0);
    for (int t = lane_id; t < N; t = t + 32)
    {
        out[row * N + t] = exp(x[row * N + t] - row_max) / row_sum;
    }
}

__global__ void softmax_v2(const float *x, float *out, int M, int N)
{
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int warps_per_block = blockDim.x / 32;
    int row = blockIdx.x * warps_per_block + warp_id;
    float t_max_old = -INFINITY;
    float t_max_new = -INFINITY;
    float t_sum_old = 0.0f;
    float t_sum_new = 0.0f;
    if (row >= M)
        return;
    for (unsigned int t = lane_id; t < static_cast<unsigned int>(N); t += 32)
    {
        float value = x[row * N + t];
        if (value == -INFINITY)
            continue;
        t_max_new = fmaxf(t_max_old, value);
        t_sum_new = t_sum_old * exp(t_max_old - t_max_new) + exp(value - t_max_new);
        t_max_old = t_max_new;
        t_sum_old = t_sum_new;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float other_max = __shfl_down_sync(0xFFFFFFFF, t_max_old, offset);
        float other_sum = __shfl_down_sync(0xFFFFFFFF, t_sum_old, offset);
        t_max_new = fmaxf(t_max_old, other_max);
        if (t_max_new == -INFINITY) // 两侧的lane都是空的，直接相加即可，和依旧为0
            t_sum_new = t_sum_old + other_sum;
        else
            t_sum_new = t_sum_old * exp(t_max_old - t_max_new) + other_sum * exp(other_max - t_max_new);
        t_max_old = t_max_new;
        t_sum_old = t_sum_new;
    }
    float row_max_old = __shfl_sync(0xFFFFFFFF, t_max_old, 0);
    float row_sum_old = __shfl_sync(0xFFFFFFFF, t_sum_old, 0);
    for (unsigned int t = lane_id; t < static_cast<unsigned int>(N); t += 32)
    {
        out[row * N + t] = exp(x[row * N + t] - row_max_old) / row_sum_old;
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
    case 1:
    {
        const dim3 grid(M);
        softmax_v1<<<(M + 7) / 8, BLOCK, 0, stream>>>(x, out, M, N);
        break;
    }
    case 2:
    {
        const dim3 grid(M);
        softmax_v2<<<(M + 7) / 8, BLOCK, 0, stream>>>(x, out, M, N);
        break;
    }
    default:
        TORCH_CHECK(false, "softmax version ", version, " not implemented yet");
    }
}
