# CUDA RMSNorm

PyTorch 的 FP32 RMSNorm 前向扩展。沿最后一维计算均方根归一化，再乘以逐列权重。输入和权重需要是同一 CUDA 设备上的连续 FP32 张量，权重长度等于输入的最后一维。

| 版本 | 实现 |
| --- | --- |
| V0 | 每个 block 处理一行，在共享内存中做树形归约 |
| V1 | 每个 block 处理一行，末级归约使用 warp shuffle |
| V2 | 每个 warp 处理一行。对齐时用 `float4` 读写，未对齐或行尾元素逐个处理 |
| V3 | 128 列且输入和输出均按 16 字节对齐时，每个 lane 保留四个输入值供写回复用。其他输入走 V2 |

## 构建与测试

从仓库根目录运行。

```bash
cd fused_kernel/RMSNorm/ext
python setup.py build_ext --inplace
python test_rmsnorm.py --quick  # 精度测试
python test_rmsnorm.py          # 精度通过后比较各版本性能
```

Python 接口为 `rmsnorm_ext.rms_norm(x, weight, eps=1e-6, version=0)`。精度测试使用 FP64 参考实现。

## L4 性能

| 形状 (M × N) | 最佳版本 | 带宽利用率 | `F.rms_norm` |
| --- | --- | ---: | ---: |
| 262144 × 128 | V3 | 79.2% | 77.7% |
| 4096 × 4096 | V1 | 79.1% | 78.3% |
| 4096 × 8192 | V1 | 79.7% | 63.1% |

各版本完整数据和分析见 [RESULTS.md](ext/RESULTS.md)。
