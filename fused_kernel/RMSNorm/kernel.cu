// Name: Eavan Chen   UNI: yc4941
// RMSNorm 前向 —— kernel 和发射配置由你自己写；bindings / setup / test 已备好。
//
// 语义（和 test_rmsnorm.py 的参考实现一致，同 LLaMA / Qwen 的 RMSNorm）：
//   x, out: [M, N] 行优先连续；weight: [N]。每一行独立：
//     ms_i      = (1/N) Σ_j x[i][j]^2                 ← 一次 sum 归约（没有减均值）
//     out[i][j] = x[i][j] * rsqrt(ms_i + eps) * weight[j]
//   和 LayerNorm 的区别：不减 mean、没有 bias → 只要一次归约
//
// 建议迭代路线：
//   v0  一个 block 一行，shared memory 树形归约，两遍（求 Σx² → 写回）
//   v1  warp shuffle 归约；N 小时一个 warp 一行
//   v2  float4 向量化读写（注意尾部）
//   v3  一行缓存在寄存器里，x 只从显存读一次
// 对照笔记：02 前置基础 §1.5；24 Chapter11 §4.2
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"

__global__ void rmsnorm_kernel(const float *x, const float *weight, float *out,
                               int M, int N, float eps)
{
    // TODO: 你的实现
}

// ---------------- host 端发射 ----------------
// v0 默认：一行一个 block，256 线程。
void launch_rmsnorm(const float *x, const float *weight, float *out, int M, int N, float eps)
{
    const int threads = 256;
    const dim3 grid(M);
    rmsnorm_kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x, weight, out, M, N, eps);
}
