# CUDA Kernels：开发中的算子

[English](README.md) · 简体中文

这个分支存放还在编写中的算子。已完成的算子、L4 测试结果以及完整的开发流程说明都在 [main](https://github.com/Eavan0410/cuda-kernels/tree/main) 分支上。

main 上已有的算子（Vector Add、Sum、Max、Softmax、SGEMM、FlashAttention、MoE top-k softmax）在这里也保留了一份，方便新算子和它们放在一起测试。它们的文档和结果以 main 为准。

## 开发中

下面每个算子的 PyTorch 参考实现、测试和 pybind11 绑定都已就绪，CUDA kernel 还没写。

| 算子 | 计算内容 | 计划的版本 |
| --- | --- | --- |
| [Fused Add + RMSNorm](fused_kernel/fused_norm_residual/ext/) | 先算 `h = x + residual`，再对 `h` 做 RMSNorm，同时输出 `h` 作为下一层的残差 | 基于 RMSNorm v1 / v3，让 `h` 在两步之间不写回显存 |
| [SwiGLU](fused_kernel/SwiGLU/ext/) | 对 `[M, 2D]` 的 bf16 输入计算 `silu(gate) * up`，中间用 fp32 | 标量 → 16 字节向量化读写 → 每线程处理多个向量 |
| [Router GEMM](matmul/router_gemm/ext/) | token 很少（M = 1–64）、专家数少、K 很长的 `x @ wᵀ`；bf16 输入，fp32 输出 | 每个 warp 算一个输出、沿 K 做 warp 归约，再加向量化读取 |
| [MoE Align](moe/moe_align/ext/) | 按专家把 token 编号分组，每组补齐到专家 GEMM 使用的块大小 | 计数 + 前缀和 + 分散写入 |
| [FP8 Quantization](quantization/fp8_quant/ext/) | 按 token 分组的 FP8（E4M3）量化，每组一个 scale | 每个 warp 处理一组，再加向量化读取 |
| [PagedAttention](fused_kernel/pageattention/ext/) | 在分页 KV cache 上做 decode attention，支持 GQA（fp32，简化的 cache 布局） | 每个 block 处理一个 (序列, 头) → 每个 warp 处理一页 → 长序列沿 token 维度切分 |

## 独立示例

- [矩阵转置](transpose/README.md)：shared memory 矩阵转置，有独立的编译说明。

## 运行测试

需要 CUDA 12.8 和对应版本的 PyTorch（这里使用 2.9.0+cu128）。每个算子目录的结构和 main 一致。

```bash
cd fused_kernel/fused_norm_residual/ext
python setup.py build_ext --inplace
python test_fused_norm_residual.py --quick
```

kernel 写好之前，测试会把对应版本报告为尚未实现。

## 致谢

- SGEMM v1/v2 和 FlashAttention v0 移植自我在 Columbia COMS 6998 High Performance Machine Learning 课程中的作业（HW3，Part A matmul 与 Part C2 tiled attention）。
