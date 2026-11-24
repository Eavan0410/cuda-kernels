// FlashAttention 前向 —— kernel 由你自己写；bindings / setup / test 已备好。
//
// 语义（和 test_flashattention.py 的参考实现一致）：
//   Q, K, V, O: [B, H, S, D] 行优先连续，(b, h) 这一个头的 Q 从 Q + ((b*H + h) * S) * D 开始
//   对每个头、每个 query 行 i：
//     s_ij  = scale * Σ_d Q[i][d] * K[j][d]            j = 0..S-1
//     causal 时 j > i 的 s_ij 当作 -inf（看不到未来的 token）
//     p_ij  = softmax_j(s_ij)
//     O[i][d] = Σ_j p_ij * V[j][d]
//   要求：不能在显存里存完整的 S×S 分数矩阵 —— 这就是 FlashAttention 的意义
//
// 核心思路（online softmax + 分块）：
//   Q 按 BR 行一块，每个 block 负责一块 Q；K/V 按 BC 行一块循环搬进 shared memory，
//   每来一块 K/V 就更新每行的 (当前最大值 m, 当前分母 l, 当前输出累加 acc)，
//   最大值变大时要把旧的 l 和 acc 乘上 exp(m_old - m_new) 修正。最后 O = acc / l。
//
// 建议迭代路线：
//   v0  每个线程负责 Q 的一行（BR 个线程/block），K/V tile 放 shared memory —— 先求对
//   v1  causal 时跳过整块都在未来的 K/V tile（算力直接省一半）
//   v2  多个线程合作算一行（每行一个 warp），warp shuffle 做行内归约
//   v3  （HPML / 加分）FP16 输入 + Tensor Core（wmma / mma）
//   fused_kernel/flashattention/flashattention.cu 是参考实现（FP64、每个 query 一个 block），卡住时对照读
// 对照笔记：09 Chapter6 §7.2 Online Softmax；12 Chapter3_4 attention 部分
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

// v0 的分块大小：Q 一块 BR 行，K/V 一块 BC 行。优化时可以改。
constexpr int BR = 32;
constexpr int BC = 32;

__global__ void flash_attn_fwd_kernel(const float *Q, const float *K, const float *V, float *O,
                                      int B, int H, int S, int D, float scale, bool causal)
{
    // 本 block 负责：头 bh = blockIdx.y（0..B*H-1），Q 的第 blockIdx.x 块（BR 行）
    // 动态 shared memory 已按 launch 里的建议大小分配好：
    extern __shared__ float smem[];
    // 建议布局（可以自己改，改了记得同步修改 launch 里的 smem_bytes）：
    //   float *sQ = smem;               // BR × D
    //   float *sK = sQ + BR * D;        // BC × D
    //   float *sV = sK + BC * D;        // BC × D
    //   float *sS = sV + BC * D;        // BR × BC（这一块的分数）

    // TODO: 你的实现
}

// ---------------- host 端发射 ----------------
// v0 默认：grid = (Q 的块数, B*H)，每个 block BR 个线程（一个线程一行 Q）。
void launch_flash_attn_fwd(const float *Q, const float *K, const float *V, float *O,
                           int B, int H, int S, int D, float scale, bool causal)
{
    const dim3 grid((S + BR - 1) / BR, B * H);
    const dim3 threads(BR);
    const size_t smem_bytes = (size_t)(BR * D + 2 * BC * D + BR * BC) * sizeof(float);

    // shared memory 超过 48 KB（D=128 时就会超）必须先显式申请，否则 launch 直接失败
    if (smem_bytes > 48 * 1024) {
        cudaError_t err = cudaFuncSetAttribute(flash_attn_fwd_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        TORCH_CHECK(err == cudaSuccess, "cannot request ", smem_bytes, " bytes of shared memory: ",
                    cudaGetErrorString(err));
    }
    flash_attn_fwd_kernel<<<grid, threads, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        Q, K, V, O, B, H, S, D, scale, causal);
}
