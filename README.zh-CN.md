# CUDA Kernels

[English](README.md) · 简体中文

手写的 LLM 常用 CUDA 算子。每个算子都通过 pybind11 接入 PyTorch，用 float64 参考实现校验精度，并经过多个版本的迭代优化。优化前先用 roofline 估算瓶颈，优化后用 Nsight Compute 验证。下文所有数据均在 NVIDIA L4（sm_89，显存带宽 300 GB/s，L2 48 MB）上测得。

## 结果

### 访存瓶颈类算子（fp32）

带宽利用率 = 理论最小访存量 ÷ kernel 耗时 ÷ 300 GB/s。以下每组测试的数据量都在 134 MB 以上，远超 48 MB 的 L2，测到的是真实的显存带宽。

| 算子 | 最佳版本 | 形状（行数 × N） | 带宽利用率 | PyTorch 对照 |
| --- | --- | --- | --- | --- |
| [Sum](reduction/sum/ext/RESULTS.md) | v1，warp shuffle | 2²⁶ 个元素 | **91.2%**（ncu DRAM 吞吐 97.8%） | `torch.sum` 86.0% |
| [Max](reduction/max/ext/RESULTS.md) | v1，warp shuffle | 2²⁶ 个元素 | **91.3%** | `torch.max` 86.0% |
| [Vector Add](elementwise/vec_add/ext/RESULTS.md) | v0 | 2²⁶ 个元素 | **83.1%** | `torch.add` 78.6% |
| [RMSNorm](fused_kernel/RMSNorm/ext/RESULTS.md) | v1，每个 block 处理一行 | 4096 × 8192 | **79.7%** | `F.rms_norm` 63.1% |
| | v3，每个 warp 处理一行 | 262144 × 128 | **79.2%** | `F.rms_norm` 77.7% |
| [LayerNorm](fused_kernel/LayerNorm/ext/RESULTS.md) | v1，每个 block 处理一行 | 4096 × 8192 | **79.2%** | `F.layer_norm` 65.3% |
| | v3，warp 内 Welford 合并 | 262144 × 128 | **78.9%** | `F.layer_norm` 69.5% |
| [Softmax](reduction/softmax/ext/RESULTS.md) | v0，每个 block 处理一行 | 4096 × 4096 | **79.6%** | `torch.softmax` 78.0% |
| | v2，online softmax | 262144 × 128 | **78.2%** | `torch.softmax` 77.3% |

对读写量相同的算子来说，80% 左右基本就是 L4 上的实际上限，PyTorch 自身的 kernel 也停在这个水平。Sum 和 Max 只读不写，所以能更高。

常见的多 kernel PyTorch 写法（`x * rsqrt(mean(x²) + eps) * w`）只有 22–23%，RMSNorm 比它快约 3.5 倍。

### MoE 路由：融合 softmax + top-k（看端到端耗时）

[MoE top-k softmax](moe/topk_softmax/ext/RESULTS.md) 在一个 kernel 里完成对专家的 softmax、选出 top-k 并重新归一化，每个 token 由一个 warp 处理，支持 fp32 和 bf16 输入。专家编号和参考实现逐位一致，包括并列的情况。PyTorch 需要 `softmax → topk → div` 三个以上的 kernel。

| token 数 × 专家数，k | dtype | 本 kernel | PyTorch | 加速比 |
| --- | --- | ---: | ---: | ---: |
| 64 × 256，k = 8 | fp32 | 10.0 us | 57.8 us | 5.8× |
| 4096 × 128，k = 8 | fp32 | 17.2 us | 72.6 us | 4.2× |
| 16384 × 256，k = 8 | fp32 | 55.8 us | 500.5 us | **9.0×** |
| 16384 × 256，k = 8 | bf16 | 54.9 us | 498.9 us | **9.1×** |

输入最多 16 MB，会留在 L2 里，所以这里比较耗时而不是带宽利用率；两边的测量方式相同（热缓存）。

### 矩阵乘与注意力（算力瓶颈，优化进行中）

| Kernel | 形状 | 结果 | 对照 |
| --- | --- | --- | --- |
| [SGEMM](matmul/sgemm/ext/RESULTS.md) v2 | 1024³ | 4.04 TFLOPS | cuBLAS 12.14 TFLOPS（33%） |
| SGEMM v2 | 4096³ | 2.65 TFLOPS | cuBLAS 12.26 TFLOPS（22%） |
| SGEMM v2 | M = N = 4096，K = 32（访存瓶颈） | 带宽利用率 60.8% | cuBLAS 85.1% |
| SGEMM v1 | M = 16，N = K = 4096（访存瓶颈） | 带宽利用率 50.1% | cuBLAS 79.8% |
| [FlashAttention](fused_kernel/flashattention/ext/RESULTS.md) v0 | B = 4，H = 8，S = 1024，D = 64 | 0.41 TFLOPS | SDPA 8.07 TFLOPS（5%） |

SGEMM 每个 block 只算 32 × 32 的输出，数据复用只有 8 FLOP/byte，ncu 证实它受限于显存带宽（4096³ 时 DRAM 吞吐 94%）。下一版把 tile 大小做成模板参数，按形状选择：大方阵用 128 × 128、每线程 8 × 8，M = 16 时用窄 tile。FlashAttention v0 每个 block 只处理一个 query，每个 block 都要重新读一遍 K 和 V；v1 会让多个 query 共用同一块 K/V。

各版本的具体改动和 ncu 指标见各算子目录下的 `RESULTS.md` 或 `README.md`，原始日志见 [results/L4](results/L4/)。

## 开发流程

1. 先写 float64 的 PyTorch 参考实现和测试：奇数长度与尾部、未对齐指针、大数值和常数输入、非法参数。
2. 编写 host 端发射函数和 kernel，用 pybind11 绑定到 PyTorch。多个版本并存，通过 `version=` 选择。
3. 用 roofline 手算判断瓶颈类型，再用 Nsight Compute 验证（加 `--clock-control none`，使 ncu 的耗时和 benchmark 一致）。
4. 用 CUDA Event 计时（预热 10 次，取 100 次平均），与 PyTorch 对比。对于小形状、对延迟敏感的场景，`common/bench_utils.py` 里的 `benchmark_cold` 会在每次运行前清空 L2。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `common/bench_utils.py` | 共用工具：GPU 峰值表、计时、精度校验、版本选择 |
| `<类别>/<算子>/ext/` | 单个算子的 `kernel.cu`、`kernel.h`、`bindings.cpp`、`setup.py`、`test_*.py` |
| `tools/run_all_l4.sh` | 编译并测试所有算子，再用 ncu 分析三个 kernel，结果写入 `results/L4/` |
| `tools/ncu_one.py` | 只运行某个算子的某个版本，供 ncu 采集 |

## 快速上手

需要 CUDA 12.8 和对应版本的 PyTorch（这里使用 2.9.0+cu128）。

```bash
cd fused_kernel/RMSNorm/ext
python setup.py build_ext --inplace
python test_rmsnorm.py               # 先测所有版本的精度，再测性能
python test_rmsnorm.py --quick       # 只测精度
```

大部分测试脚本还支持 `--version k`。在 L4 上一次跑完全部算子：

```bash
bash tools/run_all_l4.sh             # 加 --no-ncu 跳过性能分析
```

## 后续计划

- [精确 Top-k 选择](reduction/topk/README.md) — 支持按位选择、直方图精确细化和共享内存候选压缩，待 L4 验证。
- [GQA Flash-Decoding](attention/decode/README.md) — BF16 decode，支持 split-K、tile 级 online softmax 和 CTA 内 KV 复用，待 L4 验证。
- 访存瓶颈的 GEMM 形状（M = 16、N = K = 4096，以及 K = 32）优化到约 80% 带宽
- 残差加法与 RMSNorm 融合
- RMSNorm / LayerNorm / Softmax 按行长选择 kernel；通过模板支持 bf16 和 fp16

## 致谢

- GQA Flash-Decoding 和精确 Top-k 选择的设计思路来自我参加九坤 GPU 算子竞赛时的实践。
- SGEMM v1/v2 和 FlashAttention v0 移植自我在 Columbia COMS 6998 High Performance Machine Learning 课程中的作业（HW3，Part A matmul 与 Part C2 tiled attention），之后改为裸指针、多头、fp32 接口，并纳入统一测试。
- L4 显存带宽 300 GB/s 取自 [NVIDIA Ada GPU 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)。
