// Name: Eavan Chen   UNI: yc4941
// LayerNorm 前向 —— kernel 和发射配置由你自己写；bindings / setup / test 已备好。
//
// 语义（和 test_layernorm.py 的参考实现、torch.nn.functional.layer_norm 一致）：
//   x, out: [M, N] 行优先连续；weight, bias: [N]。每一行独立：
//     mean_i = (1/N) Σ_j x[i][j]
//     var_i  = (1/N) Σ_j (x[i][j] - mean_i)^2          ← 有偏方差：除以 N，不是 N-1
//     out[i][j] = (x[i][j] - mean_i) * rsqrt(var_i + eps) * weight[j] + bias[j]
//
// 建议迭代路线：
//   v0  一个 block 一行，shared memory 树形归约，两遍：先求 mean，再求 var，最后写回
//   v1  warp shuffle 归约；N 小时一个 warp 一行
//   v2  float4 向量化读写（注意 N 不是 4 的倍数的尾部）
//   v3  一行缓存在寄存器里只读一次显存；Welford 单遍求 mean/var
//   坑：用 E[x^2] - E[x]^2 单遍公式在 x 均值很大时会"大数相减"丢精度，
//       测试里专门有一个 mean≈1000 的用例会抓这个 bug
// 对照笔记：08 Chapter5 §3.2；24 Chapter11 §4.1；05 Chapter7 §1.3
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernel.h"

__global__ void layernorm_kernel(const float *x, const float *weight, const float *bias,
                                 float *out, int M, int N, float eps)
{
    // TODO: 你的实现
}

// ---------------- host 端发射 ----------------
// v0 默认：一行一个 block，256 线程。
void launch_layernorm(const float *x, const float *weight, const float *bias, float *out,
                      int M, int N, float eps)
{
    const int threads = 256;
    const dim3 grid(M);
    layernorm_kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x, weight, bias, out, M, N, eps);
}
