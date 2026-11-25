// SGEMM（FP32 矩阵乘）：C[M,N] = A[M,K] @ B[K,N]，全部行优先，A[i][k] 在 A[i * K + k]
//
// 版本：
//   v0  朴素版：一个线程算一个 C 元素，直接读全局内存
//   v1  16×16 shared memory tiling，一个线程一个输出
//   v2  32×32 tile、16×16 线程，每线程 2×2 寄存器分块
//   v3  （之后）float4 / 双缓冲 / 换 shape 调参
// HW3 原代码：HPML 仓库 HW Answer/HW3/HPML_HW3_starter/src/parta/matmultKernel0{0,1}.cu
//   保留了 HW3 的 Matrix / GetSubMatrix / GetElement / SetElement 写法，扩展成 M、N、K 三个维度（不再是方阵）
//
// 形状限制：v1 / v2 和 HW3 一样不处理边界，launch 里会检查 M、N、K 是否是 tile 的整数倍，
//   不满足就报 "unsupported shape"，测试会把这个形状记成 SKIP（不算 FAIL）。
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

// ---------------- 子矩阵工具 ----------------
// Matrix 结构体「左上角指针 + 行宽 stride」：
//   A 的视图 stride = K，B 和 C 的视图 stride = N（不再是方阵，三者行宽可以不同）。
// 模板参数 T 是 const float（只读的 A、B）或 float（要写的 C）。
template <typename T>
struct Matrix
{
    T *elements; // 视图左上角
    int stride;  // 原矩阵的行宽
};

template <typename T>
__device__ __forceinline__ Matrix<T> GetSubMatrix(Matrix<T> m, int row, int col, int size)
{
    // 第 row 行、第 col 列的 size×size 子块（row、col 以子块为单位）
    return {m.elements + m.stride * size * row + size * col, m.stride};
}
template <typename T>
__device__ __forceinline__ float GetElement(Matrix<T> m, int row, int col)
{
    return m.elements[row * m.stride + col];
}
__device__ __forceinline__ void SetElement(Matrix<float> m, int row, int col, float value)
{
    m.elements[row * m.stride + col] = value;
}

__global__ void sgemm_v0(const float *A, const float *B, float *C, int M, int N, int K)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    float value = 0.0;
    if (row < M && col < N)
    {
        for (int i = 0; i < K; ++i)
        {
            value += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = value;
    }
}
// v1：移植自 HW3 matmultKernel00（FOOTPRINT_SIZE = BLOCK_SIZE = 16）
// 一个 block 算 C 的一个 16×16 tile，256 个线程每人一个输出；沿 K 方向每次把 A、B 各一个
// 16×16 tile 搬进 shared memory，每个元素被复用 16 次。
__global__ void sgemm_v1(const float *A_ptr, const float *B_ptr, float *C_ptr, int M, int N, int K)
{
    constexpr int TS = 16;
    const Matrix<const float> A{A_ptr, K};
    const Matrix<const float> B{B_ptr, N};
    const Matrix<float> C{C_ptr, N};

    const int blockRow = blockIdx.y;
    const int blockCol = blockIdx.x;
    const Matrix<float> Csub = GetSubMatrix(C, blockRow, blockCol, TS);

    const int row = threadIdx.y;
    const int col = threadIdx.x;
    float Cvalue = 0.0f;

    __shared__ float As[TS][TS];
    __shared__ float Bs[TS][TS];

    const int numTiles = K / TS;
    for (int m = 0; m < numTiles; ++m)
    {
        const Matrix<const float> Asub = GetSubMatrix(A, blockRow, m, TS);
        const Matrix<const float> Bsub = GetSubMatrix(B, m, blockCol, TS);
        As[row][col] = GetElement(Asub, row, col);
        Bs[row][col] = GetElement(Bsub, row, col);
        __syncthreads();

#pragma unroll
        for (int e = 0; e < TS; ++e)
            Cvalue += As[row][e] * Bs[e][col];
        __syncthreads();
    }
    SetElement(Csub, row, col, Cvalue);
}

// v2：移植自 HW3 matmultKernel01（FOOTPRINT_SIZE = 32，BLOCK_SIZE = 16）
// block 仍是 16×16 线程，但算 C 的 32×32 tile，每个线程 4 个输出：
// (row, col)、(row, col+16)、(row+16, col)、(row+16, col+16)，即四个 16×16 象限里的同一位置，
// 所以 warp 内相邻线程仍访问相邻列，全局读写保持合并。4 个累加器留在寄存器里。
// shared tile 每行多 16 个 float（行宽 48），让 warp 里两行线程错开 16 个 bank。
__global__ void sgemm_v2(const float *A_ptr, const float *B_ptr, float *C_ptr, int M, int N, int K)
{
    constexpr int FS = 32; // FOOTPRINT_SIZE
    constexpr int BS = 16; // BLOCK_SIZE
    const Matrix<const float> A{A_ptr, K};
    const Matrix<const float> B{B_ptr, N};
    const Matrix<float> C{C_ptr, N};

    const int blockRow = blockIdx.y;
    const int blockCol = blockIdx.x;
    const Matrix<float> Csub = GetSubMatrix(C, blockRow, blockCol, FS);

    const int row = threadIdx.y;
    const int col = threadIdx.x;
    float Cvalue_1 = 0.0f;
    float Cvalue_2 = 0.0f;
    float Cvalue_3 = 0.0f;
    float Cvalue_4 = 0.0f;

    __shared__ float As[FS][FS + BS];
    __shared__ float Bs[FS][FS + BS];

    const int numTiles = K / FS;
    for (int m = 0; m < numTiles; ++m)
    {
        const Matrix<const float> Asub = GetSubMatrix(A, blockRow, m, FS);
        const Matrix<const float> Bsub = GetSubMatrix(B, m, blockCol, FS);

        As[row][col] = GetElement(Asub, row, col);
        As[row][col + BS] = GetElement(Asub, row, col + BS);
        As[row + BS][col] = GetElement(Asub, row + BS, col);
        As[row + BS][col + BS] = GetElement(Asub, row + BS, col + BS);

        Bs[row][col] = GetElement(Bsub, row, col);
        Bs[row + BS][col] = GetElement(Bsub, row + BS, col);
        Bs[row][col + BS] = GetElement(Bsub, row, col + BS);
        Bs[row + BS][col + BS] = GetElement(Bsub, row + BS, col + BS);
        __syncthreads();

#pragma unroll
        for (int e = 0; e < FS; ++e)
        {
            Cvalue_1 += As[row][e] * Bs[e][col];
            Cvalue_2 += As[row][e] * Bs[e][col + BS];
            Cvalue_3 += As[row + BS][e] * Bs[e][col];
            Cvalue_4 += As[row + BS][e] * Bs[e][col + BS];
        }
        __syncthreads();
    }
    SetElement(Csub, row, col, Cvalue_1);
    SetElement(Csub, row, col + BS, Cvalue_2);
    SetElement(Csub, row + BS, col, Cvalue_3);
    SetElement(Csub, row + BS, col + BS, Cvalue_4);
}

static void require_multiple(int M, int N, int K, int tile, int version)
{
    TORCH_CHECK(M % tile == 0 && N % tile == 0 && K % tile == 0,
                "unsupported shape for v", version, ": M, N, K must be multiples of ", tile,
                " (got ", M, ", ", N, ", ", K, ")");
}

// ---------------- host 端发射：按版本分发 ----------------
void launch_sgemm(const float *A, const float *B, float *C, int M, int N, int K, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
    {
        const dim3 threads(16, 16);
        const dim3 grid((N + 15) / 16, (M + 15) / 16);
        sgemm_v0<<<grid, threads, 0, stream>>>(A, B, C, M, N, K);
        break;
    }
    case 1:
    {
        require_multiple(M, N, K, 16, 1);
        const dim3 threads(16, 16);
        const dim3 grid(N / 16, M / 16);
        sgemm_v1<<<grid, threads, 0, stream>>>(A, B, C, M, N, K);
        break;
    }
    case 2:
    {
        require_multiple(M, N, K, 32, 2);
        const dim3 threads(16, 16);
        const dim3 grid(N / 32, M / 32);
        sgemm_v2<<<grid, threads, 0, stream>>>(A, B, C, M, N, K);
        break;
    }
    default:
        TORCH_CHECK(false, "sgemm version ", version, " not implemented yet");
    }
}
