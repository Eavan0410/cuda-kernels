#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cfloat>
#include "kernel.h"

// Safe Softmax Kernel：每个 Block 负责一行
__global__ void softmax_kernel(const float *x, float *out, int M, int N) {
    int row = blockIdx.x;
    if (row >= M) return;

    const float *row_x = x + row * N;
    float *row_out = out + row * N;

    __shared__ float s_max;
    __shared__ float s_sum;
    __shared__ float warp_buffer[32];

    int tid = threadIdx.x;
    int laneId = tid % 32;
    int warpId = tid / 32;

    // 1. 求全局最大值 max_val (Safe Softmax)
    float local_max = -FLT_MAX;
    for (int col = tid; col < N; col += blockDim.x) {
        local_max = fmaxf(local_max, row_x[col]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (laneId == 0) {
        warp_buffer[warpId] = local_max;
    }
    __syncthreads();

    if (warpId == 0) {
        float b_max = (laneId < (blockDim.x + 31) / 32) ? warp_buffer[laneId] : -FLT_MAX;
        for (int offset = 16; offset > 0; offset >>= 1) {
            b_max = fmaxf(b_max, __shfl_down_sync(0xffffffff, b_max, offset));
        }
        if (laneId == 0) s_max = b_max;
    }
    __syncthreads();
    float max_val = s_max;

    // 2. 算指数和 sum(exp(x - max_val))
    float local_sum = 0.0f;
    for (int col = tid; col < N; col += blockDim.x) {
        local_sum += expf(row_x[col] - max_val);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }
    if (laneId == 0) {
        warp_buffer[warpId] = local_sum;
    }
    __syncthreads();

    if (warpId == 0) {
        float b_sum = (laneId < (blockDim.x + 31) / 32) ? warp_buffer[laneId] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            b_sum += __shfl_down_sync(0xffffffff, b_sum, offset);
        }
        if (laneId == 0) s_sum = b_sum;
    }
    __syncthreads();
    float inv_sum = 1.0f / s_sum;

    // 3. 归一化写回
    for (int col = tid; col < N; col += blockDim.x) {
        row_out[col] = expf(row_x[col] - max_val) * inv_sum;
    }
}

void launch_softmax(const float *x, float *out, int M, int N) {
    int threads = (N < 256) ? 32 : ((N < 1024) ? 256 : 512);
    dim3 blocks(M);
    softmax_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x, out, M, N);
}
