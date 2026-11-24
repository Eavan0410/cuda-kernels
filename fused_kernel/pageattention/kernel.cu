// Name: Eavan Chen   UNI: yc4941
// PagedAttention（decode，FP32 基础版）—— kernel 由你自己写；bindings / setup / test 已备好。
// 项目文档把 int8 PagedAttention 放在 P2（KV cache 量化）。这里先写 FP32 版，P2 在它上面改成 int8。
//
// 语义（和 test_pageattention.py 的参考实现一致）：
//   对序列 s、query 头 h：
//     kv_h  = h / (num_heads / num_kv_heads)          ← GQA：几个 query 头共用一个 kv 头
//     L     = seq_lens[s]
//     第 t 个 token（t = 0..L-1）的 K 在：
//       phys = block_tables[s * max_blocks_per_seq + t / block_size]   ← 查"页表"
//       off  = t % block_size
//       key_cache[((phys * block_size + off) * num_kv_heads + kv_h) * head_size + d]
//     （value_cache 同理）
//     logit_t = scale * Σ_d q[s][h][d] * K_t[d]
//     p_t     = softmax_t(logit_t)
//     out[s][h][d] = Σ_t p_t * V_t[d]
//   测试里 t >= L 的位置和没被用到的物理块都填了 NaN：读错一个位置，结果就是 NaN → FAIL
//
// 建议迭代路线：
//   v0  一个 block 负责一个 (seq, head)：线程分摊 token 算 logit 存 shared memory → block 归约求 max/sum →
//       线程分摊 head_size 维度累加 V。先求对。
//   v1  每个 warp 负责一个物理块里的若干 token，warp shuffle 做点积归约
//   v2  float4 读 K/V；GQA 时让共用一个 kv 头的 query 头放进同一个 block，复用读进来的 K/V
//   v3  长序列：按 token 维度切分到多个 block（split-K / vLLM 的 v2 版本），再合并
// 对照笔记：13 nano-vllm §3.5 slot_mapping、§5.1 缓存写入；12 Chapter3_4 PagedAttention；16 量化 §5
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

__global__ void paged_attention_kernel(float *out, const float *query,
                                       const float *key_cache, const float *value_cache,
                                       const int *block_tables, const int *seq_lens,
                                       int num_heads, int num_kv_heads, int head_size, int block_size,
                                       int max_blocks_per_seq, float scale)
{
    // 本 block 负责：头 h = blockIdx.x，序列 s = blockIdx.y
    // 动态 shared memory 已按 launch 里的建议大小分配：
    extern __shared__ float smem[];
    // 建议布局（可改，改了同步修改 launch 里的 smem_bytes）：
    //   float *s_q      = smem;                 // head_size：当前 query 向量
    //   float *s_logits = s_q + head_size;      // max_seq_len：每个 token 的 logit / 概率
    //   float *s_red    = s_logits + max_seq_len;  // 32：归约用的临时空间

    // TODO: 你的实现
}

// ---------------- host 端发射 ----------------
// v0 默认：grid = (num_heads, num_seqs)，每个 block 128 线程。
void launch_paged_attention(float *out, const float *query,
                            const float *key_cache, const float *value_cache,
                            const int *block_tables, const int *seq_lens,
                            int num_seqs, int num_heads, int num_kv_heads, int head_size, int block_size,
                            int max_blocks_per_seq, int max_seq_len, float scale)
{
    const dim3 grid(num_heads, num_seqs);
    const dim3 threads(128);
    const size_t smem_bytes = (size_t)(head_size + max_seq_len + 32) * sizeof(float);

    if (smem_bytes > 48 * 1024) {  // 序列很长时 logits 放不下 48 KB，需要显式申请
        cudaError_t err = cudaFuncSetAttribute(paged_attention_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        TORCH_CHECK(err == cudaSuccess, "cannot request ", smem_bytes, " bytes of shared memory (seq too long for v0): ",
                    cudaGetErrorString(err));
    }
    paged_attention_kernel<<<grid, threads, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        out, query, key_cache, value_cache, block_tables, seq_lens,
        num_heads, num_kv_heads, head_size, block_size, max_blocks_per_seq, scale);
}
