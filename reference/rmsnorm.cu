#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include "kernel.h"

// 基础版 RMSNorm Kernel：每个 Block 处理一行输入 (M 个 Block，每个 Block 处理维度 N)
__global__ void rmsnorm_kernel(const float *x, const float *weight, float *out, int M, int N, float eps) {
    int row = blockIdx.x;
    if (row >= M) return;

    const float *row_x = x + row * N;
    float *row_out = out + row * N;

    // 1. 规约计算 sum(x^2)
    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = 0.0f;
    __syncthreads();

    float local_sum_sq = 0.0f;
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        float val = row_x[col];
        local_sum_sq += val * val;
    }

    // Warp 内洗牌规约
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum_sq += __shfl_down_sync(0xffffffff, local_sum_sq, offset);
    }

    if (threadIdx.x % 32 == 0) {
        atomicAdd(&s_sum, local_sum_sq);
    }
    __syncthreads();

    // 2. 计算均方根倒数 rrms = 1 / sqrt(mean(x^2) + eps)
    float rrms = rsqrtf(s_sum / N + eps);

    // 3. 归一化并乘 weight 写回全局显存
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        row_out[col] = row_x[col] * rrms * weight[col];
    }
}

void launch_rmsnorm(const float *x, const float *weight, float *out, int M, int N, float eps) {
    int threads = (N < 256) ? 32 : ((N < 1024) ? 256 : 512);
    dim3 blocks(M);
    rmsnorm_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x, weight, out, M, N, eps);
}
