# Roadmap

主线：P1「高性能算子开发」—— 手写 CUDA 为主，补低精度 / Tensor Core 方向的算子。

## 下一步

| 算子 | 目录 | 说明 |
| --- | --- | --- |
| BF16 GEMM（Triton） | `matmul/gemm_bf16/` | 分块 + `tl.dot` + autotune；测试已就绪，kernel 在写 |
| SwiGLU 融合（CUDA） | — | 一个 kernel 读 gate/up 写 out，`__nv_bfloat162` 向量化读写，`silu` 用 FP32 算 |
| 小 M Router GEMM | — | token 很少时是读权重的访存瓶颈；每个 block 负责一段 N、走完整个 K，考虑 split-K（注意确定性） |
| `moe_align_block_size` | `moe/` | 按专家计数 → 前缀和 → 重排，补齐到 BLOCK_M；和已有的 `topk_softmax` 接起来 |
| WMMA BF16 GEMM | `matmul/` | 用 Tensor Core 重写 GEMM，对照 cuBLAS |
| CUDA FlashAttention v1 | `fused_kernel/flashattention/ext/` | 多个 query 复用同一块 K/V，BF16 |

## 已完成

| 算子 | 目录 | 结果（L4） |
| --- | --- | --- |
| Vector Add | `elementwise/vec_add/ext/` | 带宽 83.1% |
| Reduce Sum / Max | `reduction/reduce_sum&max/ext/` | 带宽 90.2% / 91.2%，ncu DRAM 97.8% |
| SGEMM FP32 v0–v2 | `matmul/sgemm/ext/` | cuBLAS 的 31.7%（1024³） |
| FlashAttention FP32 v0 | `fused_kernel/flashattention/ext/` | online softmax，不物化 S×S |
| Softmax v0 | `reduction/softmax/ext/` | 待测 |
| MoE top-k softmax v0–v1 | `moe/topk_softmax/ext/` | warp 级 softmax + top-k（fp32 / bf16），v1 16B 向量化读；待测 |

## 暂停

| 算子 | 目录 | 原因 |
| --- | --- | --- |
| Softmax v1+ | `reduction/softmax/ext/` | online softmax 已在 FlashAttention 里实现 |
| RMSNorm / LayerNorm / fused add+RMSNorm | `fused_kernel/RMSNorm/ext/` 等 | 优先级低；P1 简历收尾时补 |
| PagedAttention / INT8 KV cache | `fused_kernel/pageattention/ext/` | 属于 P2 项目，和 vLLM 一起做 |

状态：✅ 完成　🚧 进行中　⬜ 未开始
