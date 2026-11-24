#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include "kernel.h"

// 融合算子：残差相加 (Residual Add) + RMSNorm 融合在同一个 Kernel 内完成！
// 一步省去一次向全局内存写回与重新读出的巨额访存开销！
__global__ void fused_add_rmsnorm_kernel(
    const float *x, const float *residual, const float *weight,
    float *out, float *residual_out,
    int M, int N, float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;

    const float *row_x = x + row * N;
    const float *row_res = residual + row * N;
    float *row_out = out + row * N;
    float *row_res_out = residual_out + row * N;

    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = 0.0f;
    __syncthreads();

    // 1. 边做残差相加，边累加平方和，并写回更新后的残差张量
    float local_sum_sq = 0.0f;
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        float val = row_x[col] + row_res[col];
        row_res_out[col] = val; // 更新残差供后续层使用
        local_sum_sq += val * val;
    }

    // Warp 内洗牌求和
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum_sq += __shfl_down_sync(0xffffffff, local_sum_sq, offset);
    }
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&s_sum, local_sum_sq);
    }
    __syncthreads();

    // 2. 均方根倒数
    float rrms = rsqrtf(s_sum / N + eps);

    // 3. 归一化并乘权重写回输出
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        float val = row_res_out[col];
        row_out[col] = val * rrms * weight[col];
    }
}

void launch_fused_add_rmsnorm(
    const float *x, const float *residual, const float *weight,
    float *out, float *residual_out,
    int M, int N, float eps
) {
    int threads = (N < 256) ? 32 : ((N < 1024) ? 256 : 512);
    dim3 blocks(M);
    fused_add_rmsnorm_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x, residual, weight, out, residual_out, M, N, eps
    );
}
