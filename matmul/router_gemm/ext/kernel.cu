// MoE Router GEMM：token 很少（M = 1–64）、专家数很少（N = 8–256）、K 很长（2048–7168）
// 语义（和 test_router_gemm.py 的参考实现一致）：
//   out[m][n] = Σ_k x[m][k] * w[n][k]        bf16 输入，fp32 累加，fp32 输出
//   （就是 F.linear(x, w)，输出留 fp32 直接喂给 topk_softmax）
// 为什么不用通用 GEMM：M 太小，tl.dot / Tensor Core 至少按 16 行一块算，大部分是白算；
//   时间几乎全花在读 w（N*K*2 字节）上，是访存瓶颈（对照笔记 08 §4.2 算一下计算强度）
//
// 迭代路线：
//   v0  一个 warp 算一个 out[m][n]：lane 沿 K 跨步读、各自累加，最后 warp 归约
//       起点是仓库里的 matmul/gemv/sgemv_k32.cu（FP32、一个 warp 一行）
//   v1  同 v0，但 uint4 一次读 8 个 bf16（要求 K % 8 == 0）
//   v2  一个 warp 负责一个专家 n，同时给 M 个 token 各留一个累加器：w 的每一行只读一遍
//       （v0/v1 里同一行 w 会被 M 个 warp 各读一遍）；要求 M ≤ RG_V2_MAX_M、K % 8 == 0
//       注意批不变：每个 out[m][n] 的累加顺序不能随 M 变化
// 对照笔记：08 Chapter5 §3.3.6.3、§4.2；09 Chapter6 §6.3；06 CUDA编程基础 §A.7、§D.2.4
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 4;

__global__ void router_gemm_v0(const __nv_bfloat16 *x, const __nv_bfloat16 *w, float *out, int M, int N, int K)
{
}

// ---------------- host 端发射：按版本分发 ----------------
void launch_router_gemm(const __nv_bfloat16 *x, const __nv_bfloat16 *w, float *out,
                        int M, int N, int K, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    // 写完 v0 后打开：
    // case 0:
    // {
    //     const int num_warps = M * N;
    //     const dim3 grid((num_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    //     router_gemm_v0<<<grid, WARPS_PER_BLOCK * WARP, 0, stream>>>(x, w, out, M, N, K);
    //     break;
    // }
    default:
        TORCH_CHECK(false, "router_gemm version ", version, " not implemented yet");
    }
}
