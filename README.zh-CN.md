# CUDA Kernels

[English](README.md) · 简体中文

本分支收录开发中的算子和独立练习。六组算子的精简版本见 [main](https://github.com/Eavan0410/cuda-kernels/tree/main)。

手写 CUDA 算子的个人项目：每个算子都按"PyTorch 等效实现做精度标准 → host + kernel 代码 → pybind11 绑定到 PyTorch → 多版本迭代优化 → Roofline 手算与 Nsight Compute 交叉验证"的流程开发。所有性能数据在 NVIDIA L4 上测得。

部分 kernel 基于 Columbia COMS 6998 High Performance Machine Learning 课程作业（HW3）扩展，已在下文和各算子的 `RESULTS.md` 中注明。

当前正在补低精度 / Tensor Core 方向（BF16 GEMM、FlashAttention BF16、MoE 路由、SwiGLU 融合），计划和进度见 [ROADMAP.md](ROADMAP.md)。

## 结果一览（NVIDIA L4，fp32）

| 算子 | 最好版本 | 指标 | 对比基线 |
| --- | --- | --- | --- |
| [Reduce Sum](reduction/reduce_sum&max/ext/RESULTS.md) | v1 warp shuffle | 带宽利用率 **90.2%**（ncu 实测 DRAM 吞吐 97.8%） | `torch.sum` 86.0% |
| [Reduce Max](reduction/reduce_sum&max/ext/RESULTS.md) | v1 warp shuffle | 带宽利用率 **91.2%** | `torch.max` 86.0% |
| [Vector Add](elementwise/vec_add/ext/RESULTS.md) | v0 | 带宽利用率 **83.1%** | `torch.add` 78.7% |
| [SGEMM](matmul/sgemm/README.md) | v2 2×2 寄存器分块 | 1024³ 达到 cuBLAS 的 **31.7%**，K=32 时 **65.1%** | cuBLAS（关闭 TF32） |
| [FlashAttention 前向](fused_kernel/flashattention/README.md) | v0 | online softmax，不物化 S×S 分数矩阵；性能待优化 | PyTorch SDPA |

带宽利用率 = 理论最小访存量 ÷ 耗时 ÷ 300 GB/s。计时方式：CUDA Event，warmup 10 次 + 计时 100 次取平均。

## 从 main 保留的算子

| 算子 | 状态 |
| --- | --- |
| [Vector Add](elementwise/vec_add/ext/) | V0–V1，V1 使用 float4 |
| [FlashAttention](fused_kernel/flashattention/README.md) | 非 causal FP32 V0，V1 尚未实现 |
| [SGEMM](matmul/sgemm/README.md) | V0–V2，float4 和 ping-pong buffer 尚未实现 |
| [MoE top-k softmax](moe/topk_softmax/ext/) | V0–V1，待补 L4 性能数据 |
| [Reduce Sum / Max](reduction/reduce_sum&max/ext/) | V0–V3 |
| [Softmax](reduction/softmax/ext/) | V0–V2，V1/V2 待 L4 验证 |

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

## 独立练习与参考

- [矩阵转置](transpose/README.md) 有独立的编译和运行说明。
- 其他独立示例包括 [vec_add](elementwise/vec_add/vec_add.cu), [flashattention](fused_kernel/flashattention/flashattention.cu), [sgemv_k32](matmul/gemv/sgemv_k32.cu)。
- [reference/](reference/) 存放用于对照的参考实现。

## 每个算子的 `ext/` 结构

| 文件 | 作用 |
| --- | --- |
| `kernel.cu` | 各版本 kernel（`xxx_v0`、`xxx_v1` …）+ 按 `version` 分发的 host 端发射函数 |
| `kernel.h` | launch 函数声明、版本数 |
| `bindings.cpp` | 输入检查（`TORCH_CHECK`）+ pybind11 绑定，Python 里用 `version=` 选版本 |
| `setup.py` | 编译成 Python 模块（sm_86 + sm_89，带 `-lineinfo`） |
| `test_*.py` | float64 参考实现 + 精度测试（尾部、数值边界、非法输入）+ 所有版本的性能对比表 |
| `RESULTS.md` | 测试环境、各版本数据、ncu 指标和分析 |

## 快速上手

需要 CUDA 12.8 和对应的 PyTorch（这里用的是 2.9.0+cu128）。

```bash
cd matmul/sgemm/ext
python setup.py build_ext --inplace
python test_sgemm.py               # 所有已实现版本：精度全过才跑性能
python test_sgemm.py --quick       # 只跑精度
python test_sgemm.py --version 2   # 只测 v2
```

目录名里有 `&`，进入 reduce 目录时要加引号：`cd "reduction/reduce_sum&max/ext"`。

L4 脚本覆盖六组 CUDA 算子，也会尝试运行尚未补完的 Triton BF16 GEMM 测试。

```bash
bash tools/run_all_l4.sh            # 结果写到 results/L4/
bash tools/run_all_l4.sh --no-ncu
```

`results/L4/` 里不带 `_noclock` 的 `ncu_*.txt` 是加 `--clock-control none` 之前抓的，ncu 把 SM 频率锁在约 800 MHz：百分比可以看，耗时不能和 benchmark 对比。

单独用 ncu 分析某个版本（`--clock-control none` 不锁频，耗时才能和 benchmark 对上）：

```bash
sudo -E env "PATH=$PATH" $(which ncu) --clock-control none -k regex:reduce_sum_v1 \
  --launch-skip 1 --launch-count 1 --section SpeedOfLight --section MemoryWorkloadAnalysis \
  $(which python) tools/ncu_one.py reduce_sum 1
```

## 来源与致谢

- SGEMM v1、v2 和 FlashAttention v0 移植自本人的 Columbia COMS 6998 HPML 课程作业 HW3（Part A matmul、Part C2 tiled attention），在此基础上改成裸指针 / 多头 / fp32 接口并纳入统一测试。
- `matmul/gemv/sgemv_k32.cu` 参考了 [How to Optimize in GPU](https://github.com/Liu-xiandong/How_to_optimize_in_GPU/blob/master/sgemv/Sgemv_v0.cu)。
- L4 显存带宽 300 GB/s 取自 [NVIDIA Ada GPU 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)。
