// Name: Eavan Chen   UNI: yc4941
// Fused Residual Add + RMSNorm —— kernel 和发射配置由你自己写；bindings / setup / test 已备好。
//
// 语义（和 test_fused_norm_residual.py 的参考实现一致）：
//   每一行 i、每一列 j：
//     h[i][j]            = x[i][j] + residual[i][j]
//     residual_out[i][j] = h[i][j]                      ← 下一层的残差
//     ms_i               = (1/N) Σ_j h[i][j]^2
//     out[i][j]          = h[i][j] * rsqrt(ms_i + eps) * weight[j]
//
// 为什么要融合：不融合时是两个 kernel——add 写一遍 h 到显存，RMSNorm 再把 h 读回来。
//   融合后 h 留在寄存器 / shared memory 里，省掉一次完整的"写 + 读"。
//   先做完 RMSNorm/ext，这个 kernel 基本是在它上面加几行。
// 对照笔记：24 Chapter11 §4.2 Fused RMSNorm；09 Chapter6 §2.3 融合的正确性前提
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"

__global__ void fused_add_rmsnorm_kernel(const float *x, const float *residual, const float *weight,
                                         float *out, float *residual_out, int M, int N, float eps)
{
    // TODO: 你的实现
}

// ---------------- host 端发射 ----------------
// v0 默认：一行一个 block，256 线程。
void launch_fused_add_rmsnorm(const float *x, const float *residual, const float *weight,
                              float *out, float *residual_out, int M, int N, float eps)
{
    const int threads = 256;
    const dim3 grid(M);
    fused_add_rmsnorm_kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x, residual, weight, out, residual_out, M, N, eps);
}
