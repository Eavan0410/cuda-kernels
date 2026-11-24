// Softmax（沿最后一维)
// 语义（和 test_softmax.py 的参考实现一致）：
//   x, out: [M, N] 行优先连续，每一行独立：
//     m_i      = max_j x[i][j]                       ← 一次 max 归约
//     s_i      = Σ_j exp(x[i][j] - m_i)              ← 一次 sum 归约
//     out[i][j] = exp(x[i][j] - m_i) / s_i
//   减去 m_i 是为了数值安全：测试里有 x ≈ 1e4 的行，不减会 exp 溢出成 inf
//
// 迭代路线：
//   v0  一个 block 一行，shared memory 归约，三遍扫描（max → sum → 写回）
//   v1  warp shuffle 归约；N 小（≤1024）时改成一个 warp 一行
//   v2  online softmax：一遍同时算 max 和 sum（扫描次数 3 → 2）
//   v3  float4 向量化、一行缓存在寄存器里
// 对照笔记：08 Chapter5 §3.1；09 Chapter6 §7.1 Safe Softmax、§7.2 Online Softmax
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"

__global__ void softmax_kernel(const float *x, float *out, int M, int N)
{

}


// v0 默认：一行一个 block，256 线程。改成一个 warp 一行时这里要一起改。
void launch_softmax(const float *x, float *out, int M, int N)
{
    const int threads = 256;
    const dim3 grid(M);
    softmax_kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x, out, M, N);
}
