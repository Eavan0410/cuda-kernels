#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"

#define TILE 16

// 经典 Shared Memory 分块矩阵乘法 C[M, N] = A[M, K] * B[K, N]
__global__ void sgemm_tiled_kernel(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float s_a[TILE][TILE];
    __shared__ float s_b[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;
    int numTiles = (K + TILE - 1) / TILE;

    for (int t = 0; t < numTiles; ++t) {
        // 协作加载 A 到 shared memory (带边界检查)
        int a_col = t * TILE + threadIdx.x;
        if (row < M && a_col < K) {
            s_a[threadIdx.y][threadIdx.x] = A[row * K + a_col];
        } else {
            s_a[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // 协作加载 B 到 shared memory (带边界检查)
        int b_row = t * TILE + threadIdx.y;
        if (b_row < K && col < N) {
            s_b[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        } else {
            s_b[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads(); // 保证数据搬运完毕

        // 在片上做局部内积累加
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += s_a[threadIdx.y][k] * s_b[k][threadIdx.x];
        }

        __syncthreads(); // 保证计算完毕，防止下一轮搬运提前踩踏
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

void launch_sgemm(const float *A, const float *B, float *C, int M, int N, int K) {
    dim3 threads(TILE, TILE);
    dim3 blocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    sgemm_tiled_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(A, B, C, M, N, K);
}
