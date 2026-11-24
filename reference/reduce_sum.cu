#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"

__global__ void reduce_sum_kernel(const float *x, float *out, int n) {
    float sum = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // Grid-stride loop 累加
    for (int i = idx; i < n; i += stride) {
        sum += x[i];
    }

    // Warp 内二分洗牌归约
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    // 每个 Warp 的 Lane 0 汇总到 Block Shared Memory
    __shared__ float s_block_sum;
    if (threadIdx.x == 0) s_block_sum = 0.0f;
    __syncthreads();

    if (threadIdx.x % 32 == 0) {
        atomicAdd(&s_block_sum, sum);
    }
    __syncthreads();

    // 每个 Block 的 Thread 0 最终原子累加到全局输出
    if (threadIdx.x == 0) {
        atomicAdd(out, s_block_sum);
    }
}

void launch_reduce_sum(const float *x, float *out, int n) {
    int threads = 256;
    int blocks = 128; // 固定 Block 数做 Grid-Stride
    cudaMemsetAsync(out, 0, sizeof(float), at::cuda::getCurrentCUDAStream());
    reduce_sum_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x, out, n);
}
