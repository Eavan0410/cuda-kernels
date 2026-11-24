// Name: Eavan Chen   UNI: yc4941
// SGEMM（FP32 矩阵乘）—— kernel 和发射配置由你自己写；bindings / setup / test 已备好。
//
// 语义（和 test_sgemm.py 的参考实现一致）：
//   A: [M, K], B: [K, N], C: [M, N]，全部行优先：A[i][k] 在 A[i * K + k]
//   C[i][j] = Σ_k A[i][k] * B[k][j]
//   M、N、K 都可能不是 tile 大小的倍数（测试有 33×65×129、127×255×63）
//
// 建议迭代路线（每版记录 TFLOPS 和占 cuBLAS 的百分比）：
//   v0  一个线程算一个 C 元素，直接读全局内存（2D grid，16×16 线程/block）
//   v1  shared memory tiling：A、B 各搬一块 tile 进来反复用
//   v2  thread tiling：每个线程算 TM×TN 个 C（寄存器外积）
//   v3  float4 向量化 + A tile 转置存放
//   v4  双缓冲：算这一块的同时搬下一块
//   v5  换 shape（M=16 窄 M、K=32 浅 K）重新调 tile 参数
//   matmul/sgemm/sgemm.cu 是参考仓库的 7 个版本，卡住时对照着读，不要直接抄
// 对照笔记：06 C.4；09 Chapter6 §6.4；11 项目实践 §1；陪跑/项目/项目一 两篇 GEMM 切分
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"

__global__ void sgemm_kernel(const float *A, const float *B, float *C, int M, int N, int K)
{
    // TODO: 你的实现
}

// ---------------- host 端发射 ----------------
// v0 默认：每个线程一个 C 元素。x 方向对应列 j（N），y 方向对应行 i（M）——
// 让同一个 warp 里相邻线程写 C 的相邻列，访存才是合并的。
// 改成 tiling / thread tiling 后，block 大小和 grid 计算都要跟着改。
void launch_sgemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    const dim3 threads(16, 16);
    const dim3 grid((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    sgemm_kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(A, B, C, M, N, K);
}
