# CUDA SGEMM

在 NVIDIA L4（`sm_89`）上比较 7 个 FP32 SGEMM kernel。测试程序用 cuBLAS 校验自定义 kernel，并输出执行时间和 GFLOPS。

## 构建与验证

连接 L4 后，从 `matmul/sgemm` 目录运行。CUDA 版本见[仓库环境说明](../../README.md#quick-start)。

```bash
mkdir -p build-l4
nvcc -arch=sm_89 -O3 sgemm.cu -lcublas -o build-l4/sgemm
./build-l4/sgemm 0  # cuBLAS 基线
./build-l4/sgemm 1  # 校验并测试 Kernel 1
```

用 `bash tools/test.sh` 运行 cuBLAS 和全部 7 个 kernel。每个 kernel 的日志保存在 `build-l4/benchmarks/`。

## Kernel 实现

| 版本 | 主要优化 |
| --- | --- |
| 1 | 每线程计算一个输出元素，直接从全局内存读取 |
| 2 | 用共享内存缓存 A 和 B 的 tile |
| 3 | 一维 thread tile，每线程计算多个输出元素 |
| 4 | 二维 thread tile |
| 5 | 用寄存器缓存从共享内存读取的值 |
| 6 | 用 `float4` 向量化访存，并转置共享内存中的 A tile |
| 7 | 共享内存双缓冲，提前加载下一块数据 |

7 个 kernel、cuBLAS 校验和计时入口都在 `sgemm.cu`。

原始实现与设计参考见 [NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE) 和 [Optimizing SGEMM on NVIDIA Turing GPUs](https://github.com/yzhaiustc/Optimizing-SGEMM-on-NVIDIA-Turing-GPUs)。
