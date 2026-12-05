# CUDA Kernels

[English](README.md) · 简体中文

手写的 LLM 常用 CUDA 算子。每个算子都通过 pybind11 接入 PyTorch，用 float64 参考实现校验精度，并经过多个版本的迭代优化。优化前先用 roofline 估算瓶颈，优化后用 Nsight Compute 验证。下文所有数据均在 NVIDIA L4（sm_89，显存带宽 300 GB/s，L2 48 MB）上测得。

## 结果

### 访存瓶颈类算子（fp32）

带宽利用率 = 理论最小访存量 ÷ kernel 耗时 ÷ 300 GB/s。以下每组测试的数据量都在 134 MB 以上，远超 48 MB 的 L2，测到的是真实的显存带宽。

| 算子 | 最佳版本 | 形状（行数 × N） | 带宽利用率 | PyTorch 对照 |
| --- | --- | --- | --- | --- |
| [Sum](reduction/sum/ext/RESULTS.md) | v1，warp shuffle | 2²⁶ 个元素 | **91.2%**（ncu DRAM 吞吐 97.8%） | `torch.sum` 86.0% |
| [Max](reduction/max/ext/RESULTS.md) | v1，warp shuffle | 2²⁶ 个元素 | **91.3%**（ncu DRAM 吞吐 97.7%） | `torch.max` 86.0% |
| [Vector Add](elementwise/vec_add/ext/RESULTS.md) | v0 | 2²⁶ 个元素 | **83.1%**（ncu DRAM 吞吐 92.1%） | `torch.add` 78.6% |
| [RMSNorm](fused_kernel/RMSNorm/ext/RESULTS.md) | v1，每个 block 处理一行 | 4096 × 8192 | **79.7%**（ncu DRAM 吞吐 90.3%） | `F.rms_norm` 63.1% |
| | v3，每个 warp 处理一行 | 262144 × 128 | **79.2%**（ncu DRAM 吞吐 91.1%） | `F.rms_norm` 77.7% |
| [LayerNorm](fused_kernel/LayerNorm/ext/RESULTS.md) | v1，每个 block 处理一行 | 4096 × 8192 | **79.2%**（ncu DRAM 吞吐 90.6%） | `F.layer_norm` 65.3% |
| | v3，warp 内 Welford 合并 | 262144 × 128 | **78.9%**（ncu DRAM 吞吐 91.0%） | `F.layer_norm` 69.5% |
| [Softmax](reduction/softmax/ext/RESULTS.md) | v0，每个 block 处理一行 | 4096 × 4096 | **79.6%**（ncu DRAM 吞吐 90.4%） | `torch.softmax` 78.0% |
| | v2，online softmax | 262144 × 128 | **78.2%**（ncu DRAM 吞吐 91.8%） | `torch.softmax` 77.3% |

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

### Decode 注意力：GQA Flash-Decoding（BF16）

[GQA Flash-Decoding](attention/decode/README.md) 计算分组查询注意力（GQA）的一步 decode（head dim 128，BF16 输入，FP32 累加）。KV 序列按 split 分给多个 CTA，再由第二个 kernel 合并各段的部分结果。最佳版本 v3 在一个 CTA 内只加载一次 K/V tile，供同组最多 8 个 query head 共用，并用 `cp.async` 双缓冲预取。所有版本通过 52/52 项精度测试，包括 T = 1、奇数 T、空 batch 和未对齐输入。

v3 与 `F.scaled_dot_product_attention(..., enable_gqa=True)` 的耗时对比，B = 1，热缓存，T = 512 用 8 个 split，其余用 32 个（加速比 = SDPA 耗时 ÷ v3 耗时）：

| Hq / Hkv | T = 512 | T = 8192 | T = 65536 |
| --- | ---: | ---: | ---: |
| 32 / 8（Llama 3 8B） | 18.4 vs 41.9 us（**2.3×**） | 82.6 vs 42.3 us（0.51×） | 1057 vs 1035 us（0.98×） |
| 28 / 4（Qwen2.5-7B） | 18.3 vs 41.6 us（**2.3×**） | 81.9 vs 41.7 us（0.51×） | 801 vs 525 us（0.66×） |
| 12 / 2 | 18.2 vs 41.2 us（**2.3×**） | 66.2 vs 42.0 us（0.63×） | 491 vs 271 us（0.55×） |

- **短序列：** T 在 8192 以内时 SDPA 都在 42 us 左右，像是固定开销；T = 512 时 v3 快 2.3 倍。
- **长序列（T = 65536）：** 32 / 8 配置下 K、V 共 268 MB，测的是真实显存带宽。v3 达到 254 GB/s，即 L4 带宽的 **84.6%**，SDPA 为 86.5%。
- **KV head 少的配置：** v3 启动 B × Hkv × splits 个 CTA，12 / 2 只有 64 个、28 / 4 只有 128 个，对 58 个 SM 来说不足以把显存带宽跑满。kernel 最多支持 128 个 split，但 benchmark 只测到 32。
- **T = 8192** 在热缓存下能放进 48 MB 的 L2，所以 v3 的有效带宽（407 GB/s）超过显存峰值，此时 SDPA 仍快 2 倍。
- **K/V 共享的效果：** 同样 32 个 split、T = 8192，v3 为 82.6 us，每个 query head 各读一遍 K/V 的 v1 为 118.1 us（1.43 倍）。

有效带宽只计一次逻辑上的 K、V 读取加上 Q 和输出，不是 ncu 测得的数值。完整日志见 [results/L4/decode_baseline.txt](results/L4/decode_baseline.txt)。

### 精确 Top-k 选择（fp32）

[精确 Top-k](reduction/topk/README.md) 返回每行最大的 k 个分数的下标，按下标升序排列。并列时取下标小的，NaN 排在最后，因此结果与稳定排序逐位一致。v1 先对保序编码后的最高字节做 256 桶直方图找到截断桶，再在桶内细化剩下的 24 位。所有版本通过 29/29 项精度测试，包括全部并列、正负零、截断值为 NaN、k = 0 和 k = n。

以下为均匀、集中、并列三种输入下的范围，k = 512，热缓存：

| 行数 × 列数 | v1 | 稳定排序（输出相同） | `torch.topk`（不排序，并列顺序不固定） |
| --- | ---: | ---: | ---: |
| 8 × 4096 | 33.7 us | 112.7–113.6 us（**3.4×**） | 25.3–32.3 us |
| 64 × 4096 | 40.6–40.7 us | 113.9–115.5 us（**2.8×**） | 45.0–60.1 us |
| 64 × 32768 | 364–373 us | 768–826 us（**2.1–2.3×**） | 111–134 us |

v1 比输出相同的稳定排序快 2.1–3.4 倍，在 64 × 4096 上比 `torch.topk` 快 1.1–1.5 倍。行很长时 `torch.topk` 快约 3 倍，原因是这里每行只用一个 CTA：64 行只有 64 个 CTA，对应 58 个 SM。v2 在共享内存中压缩截断桶，但只在桶内不超过 2,048 个元素时生效；测试中大部分行会回退，所以 v2 并不比 v1 快（64 × 4096 上反而更慢，52 us）。完整日志见 [results/L4/topk_baseline.txt](results/L4/topk_baseline.txt)。

### 矩阵乘与注意力（算力瓶颈，优化进行中）

| Kernel | 形状 | 结果 | 对照 |
| --- | --- | --- | --- |
| [SGEMM](matmul/sgemm/ext/RESULTS.md) v2 | 1024³ | 4.04 TFLOPS | cuBLAS 12.14 TFLOPS（33%） |
| SGEMM v2 | 4096³ | 2.65 TFLOPS | cuBLAS 12.26 TFLOPS（22%） |
| SGEMM v2 | M = N = 4096，K = 32（访存瓶颈） | 带宽利用率 60.8%（ncu DRAM 吞吐 65.8%） | cuBLAS 85.1% |
| SGEMM v1 | M = 16，N = K = 4096（访存瓶颈） | 带宽利用率 50.1%（ncu DRAM 吞吐 88.2%） | cuBLAS 79.8% |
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
| `tools/run_all_l4.sh` | 编译并测试所有算子，再用 ncu 分析主要 kernel，结果写入 `results/L4/` |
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

- GQA Flash-Decoding：尝试最多 128 个 split，并根据 B × Hkv 和 T 选择 split 数，让 KV head 少的配置也能占满 58 个 SM；用 ncu 分析 v3 和合并 kernel；之后做 BF16 Tensor Core 版本 v4
- Top-k：长行（32768 列及以上）每行用多个 CTA
- 访存瓶颈的 GEMM 形状（M = 16、N = K = 4096，以及 K = 32）优化到约 80% 带宽
- 残差加法与 RMSNorm 融合
- RMSNorm / LayerNorm / Softmax 按行长选择 kernel；通过模板支持 bf16 和 fp16

## 致谢

- SGEMM v1/v2 和 FlashAttention v0 移植自我在 Columbia COMS 6998 High Performance Machine Learning 课程中的作业（HW3，Part A matmul 与 Part C2 tiled attention），之后改为裸指针、多头、fp32 接口，并纳入统一测试。
- L4 显存带宽 300 GB/s 取自 [NVIDIA Ada GPU 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)。
