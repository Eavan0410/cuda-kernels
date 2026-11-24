#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include "kernel.h"

// 基础版 LayerNorm Kernel：每个 Block 负责一行
__global__ void layernorm_kernel(const float *x, const float *weight, const float *bias, float *out, int M, int N, float eps) {
    int row = blockIdx.x;
    if (row >= M) return;

    const float *row_x = x + row * N;
    float *row_out = out + row * N;

    __shared__ float s_mean;
    __shared__ float s_var;
    if (threadIdx.x == 0) {
        s_mean = 0.0f;
        s_var = 0.0f;
    }
    __syncthreads();

    // 1. 求均值 mean
    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        local_sum += row_x[col];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&s_mean, local_sum);
    }
    __syncthreads();
    float mean = s_mean / N;

    // 2. 求方差 var
    float local_sq_diff = 0.0f;
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        float diff = row_x[col] - mean;
        local_sq_diff += diff * diff;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sq_diff += __shfl_down_sync(0xffffffff, local_sq_diff, offset);
    }
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&s_var, local_sq_diff);
    }
    __syncthreads();
    float rstd = rsqrtf(s_var / N + eps);

    // 3. 归一化仿射变换写回
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        row_out[col] = (row_x[col] - mean) * rstd * weight[col] + bias[col];
    }
}

void launch_layernorm(const float *x, const float *weight, const float *bias, float *out, int M, int N, float eps) {
    int threads = (N < 256) ? 32 : ((N < 1024) ? 256 : 512);
    dim3 blocks(M);
    layernorm_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x, weight, bias, out, M, N, eps);
}
