# CUDA SGEMM

FP32 SGEMM 的 PyTorch 扩展，计算 `C = A @ B`。扩展接受 `version=0`、`version=1` 和 `version=2`。测试用 FP64 矩阵乘校验精度，并和关闭 TF32 的 cuBLAS 比较性能。[L4 性能记录](ext/RESULTS.md)

## 构建与验证

连接 L4 后，从仓库根目录运行。CUDA 和 PyTorch 版本见[仓库环境说明](../../README.md#quick-start)。

```bash
cd matmul/sgemm/ext
python setup.py build_ext --inplace
python test_sgemm.py --quick      # 检查 v0–v2 的精度
python test_sgemm.py --version 2  # 检查 v2 的精度并测试性能
```

## Kernel 实现

| 版本 | 做法 | 形状要求 |
| --- | --- | --- |
| v0 | 每个线程计算一个输出元素，直接从全局内存读取 | 支持非整除的尾块 |
| v1 | 用共享内存缓存 16×16 的 A、B tile | M、N、K 均为 16 的倍数 |
| v2 | 每个 block 计算 32×32 的输出 tile，每个线程在寄存器中累加 2×2 个输出 | M、N、K 均为 32 的倍数 |

## 暂未实现

- `float4` 向量化访存。
- Ping-pong buffer（共享内存双缓冲），用于在计算当前 tile 时预取下一块。

设计参考见 [NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE) 和 [Optimizing SGEMM on NVIDIA Turing GPUs](https://github.com/yzhaiustc/Optimizing-SGEMM-on-NVIDIA-Turing-GPUs)。
