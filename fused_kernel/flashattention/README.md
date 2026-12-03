# CUDA FlashAttention

FP32 FlashAttention 前向的 PyTorch 扩展。V0 每个 block 处理一个 query，按 tile 读取 K/V，并用 online softmax 累加输出，支持非 causal attention。[L4 性能记录](ext/RESULTS.md)

## 版本状态

| 版本 | 状态 | 做法 |
| --- | --- | --- |
| V0 | 已实现 | 一个 block 处理一个 query，流式读取 K/V，不物化完整注意力矩阵 |
| V1 | **尚未实现** | 计划让同一个 block 处理多个 query，复用共享内存中的 K/V tile，并加入 causal masking |

## 构建与验证

从仓库根目录运行。

```bash
cd fused_kernel/flashattention/ext
python setup.py build_ext --inplace
python test_flashattention.py --quick --version 0
```
