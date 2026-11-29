// moe_align_block_size：按专家把 token 排队，并把每个专家的队伍补齐到 BLOCK_M 的整数倍
// 语义（和 test_moe_align.py 的参考实现一致）：
//   输入 topk_ids [T, K] 展平成 numel = T*K 个「槽位」，槽位编号 i = t*K + j，值是专家编号 e ∈ [0, E)
//   1. cnt[e]    = 选了专家 e 的槽位数
//   2. pad[e]    = ceil(cnt[e] / BM) * BM            （没有 token 的专家 pad = 0，不占块）
//   3. off[e]    = pad[0] + ... + pad[e-1]           （前缀和），num_post = 所有 pad 之和
//   4. sorted_ids[off[e] : off[e]+cnt[e]] = 选了 e 的槽位编号
//      sorted_ids[off[e]+cnt[e] : off[e]+pad[e]] = numel（哨兵，后面的 GEMM 跳过它）
//      sorted_ids[num_post : max_padded]         = numel
//   5. expert_ids[b] = 第 b 块属于哪个专家（b < num_post / BM），其余块 = -1
//   输出是 torch.empty 分配的：每个位置都必须由 kernel 写到（测试会先填垃圾值）
//   计数器同理：要在 kernel 里自己清零，不能指望 host 端 memset（memset 也算评测时间）
//
// 迭代路线：
//   v0  一个 block：shared memory 直方图（atomicAdd）→ 前缀和 → 写 expert_ids / 哨兵 → 按游标散射
//       同一专家内部的顺序由 atomic 决定，不固定（测试对 v0 只比较集合）
//   v1  同一专家内按槽位编号从小到大（顺序确定，方便批不变）；numel 很大时多 block 计数
// 对照笔记：15 混合精度与MoE §B.1、§B.3；06 CUDA编程基础 §B.2、§D.4（原子操作）、§D.4.4
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

constexpr int ALIGN_THREADS = 1024;

__global__ void moe_align_v0(const int *topk_ids, int numel, int E, int BM,
                             int *sorted_ids, int *expert_ids, int *num_post, int max_padded)
{
}

// ---------------- host 端发射：按版本分发 ----------------
void launch_moe_align(const int *topk_ids, int numel, int E, int BM,
                      int *sorted_ids, int *expert_ids, int *num_post, int max_padded, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    // 写完 v0 后打开：
    // case 0:
    // {
    //     moe_align_v0<<<1, ALIGN_THREADS, 0, stream>>>(topk_ids, numel, E, BM, sorted_ids, expert_ids, num_post, max_padded);
    //     break;
    // }
    default:
        TORCH_CHECK(false, "moe_align version ", version, " not implemented yet");
    }
}
