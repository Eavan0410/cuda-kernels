# Roadmap

主线：P1「高性能算子开发」—— 手写 CUDA 为主，补低精度 / Tensor Core 方向的算子。

## 开发中的算子

| 算子 | 状态 |
| --- | --- |
| [LayerNorm](fused_kernel/LayerNorm/ext/) | CUDA kernel 尚未实现 |
| [RMSNorm](fused_kernel/RMSNorm/ext/) | CUDA kernel 尚未实现 |
| [Fused Add + RMSNorm](fused_kernel/fused_norm_residual/ext/) | CUDA kernel 尚未实现 |
| [PagedAttention](fused_kernel/pageattention/ext/) | CUDA kernel 尚未实现 |
| [SwiGLU](fused_kernel/SwiGLU/ext/) | CUDA kernel 尚未实现 |
| [Router GEMM](matmul/router_gemm/ext/) | CUDA kernel 尚未实现 |
| [MoE Align](moe/moe_align/ext/) | CUDA kernel 尚未实现 |
| [FP8 Quantization](quantization/fp8_quant/ext/) | CUDA kernel 尚未实现 |
| [BF16 GEMM](matmul/gemm_bf16/) | 已有 Triton 调用封装和测试，kernel 尚未补完 |

## 已完成

| 算子 | 目录 | 结果（L4） |
| --- | --- | --- |
| Vector Add | `elementwise/vec_add/ext/` | 带宽 83.1% |
| Reduce Sum / Max | `reduction/reduce_sum&max/ext/` | 带宽 90.2% / 91.2%，ncu DRAM 97.8% |
| SGEMM FP32 v0–v2 | `matmul/sgemm/ext/` | cuBLAS 的 31.7%（1024³） |
| FlashAttention FP32 v0 | `fused_kernel/flashattention/ext/` | online softmax，不物化 S×S |
| Softmax v0 | `reduction/softmax/ext/` | 精度测试通过，性能待测 |
| MoE top-k softmax v0–v1 | `moe/topk_softmax/ext/` | warp 级 softmax + top-k（fp32 / bf16），v1 16B 向量化读；待测 |

## 待验证

- Softmax v1（warp shuffle）和 v2（online softmax）已实现，待在 L4 上验证。

[独立矩阵转置练习](transpose/README.md)随 wip 保存。
