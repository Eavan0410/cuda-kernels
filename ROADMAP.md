# Roadmap

方向：手写 CUDA 为主，补低精度 / Tensor Core 方向的算子。

## 已完成

| 算子 | 目录 | 结果（L4） |
| --- | --- | --- |
| Vector Add | `elementwise/vec_add/ext/` | 带宽 83.1% |
| Reduce Sum / Max | `reduction/reduce_sum&max/ext/` | 带宽 90.2% / 91.2%，ncu DRAM 97.8% |
| SGEMM FP32 v0–v2 | `matmul/sgemm/ext/` | cuBLAS 的 31.7%（1024³） |
| FlashAttention FP32 v0 | `fused_kernel/flashattention/ext/` | online softmax，不物化 S×S |
| Softmax v0–v2 | `reduction/softmax/ext/` | v0 精度通过，v1/v2 待 L4 验证 |
| RMSNorm v0–v3 | [FP32 前向](fused_kernel/RMSNorm/README.md) | 待 L4 验证 |
| MoE top-k softmax v0–v1 | `moe/topk_softmax/ext/` | warp 级 softmax + top-k（fp32 / bf16），v1 16B 向量化读；性能待测 |

## 计划

| 算子 | 说明 |
| --- | --- |
| WMMA BF16 GEMM | 用 Tensor Core 重写 GEMM |
| CUDA FlashAttention v1 | 尚未实现。计划让多个 query 复用同一块 K/V |
| SwiGLU 融合 | 一个 kernel 读 gate/up 写 out，`__nv_bfloat162` 向量化读写，`silu` 用 FP32 算 |
| 小 M GEMV / Router GEMM | token 很少时是读权重的访存瓶颈；每个 block 负责一段 N、走完整个 K |
| `moe_align_block_size` | 按专家计数 → 前缀和 → 重排，补齐到 BLOCK_M；接在 `topk_softmax` 后面 |
| LayerNorm / fused add + RMSNorm | 按行归约 + 向量化读写 |
| PagedAttention（decode） | block table 间接寻址的 KV cache 读取 |
