# CUDA Kernels

[English](README.md) · 简体中文

一组可独立编译运行的 CUDA 算子和基准测试，用于学习 GPU 性能优化。示例涵盖合并访存、warp 级归约、分块矩阵乘法，以及使用 online softmax 的融合 Attention。

## 快速上手

以下命令适用于 Linux 上的 NVIDIA L4（`sm_89`），使用 CUDA Toolkit 12.8。各示例可直接用 `nvcc` 编译，SGEMM 和 SGEMV 需要链接 cuBLAS。

从仓库根目录编译并运行 Vector Add 和分块 Attention。

```bash
mkdir -p build-l4

nvcc -O3 -arch=sm_89 elementwise/vec_add/vec_add.cu -o build-l4/vec_add
./build-l4/vec_add

nvcc -O3 -arch=sm_89 fused_kernel/flashattention/flashattention.cu -o build-l4/flashattention
./build-l4/flashattention
```

Vector Add 会校验输出，并报告平均 kernel 耗时和有效带宽。Attention 示例用 FP64 计算非因果缩放点积注意力，通过 online softmax 省去完整的分数矩阵，并与 CPU 参考结果比较，报告平均 kernel 耗时和最大绝对误差。

## 算子

| 算子 | 实现 |
| --- | --- |
| [Vector Add](elementwise/vec_add/vec_add.cu) | 保持合并访存的 grid-stride 循环 |
| [Max](reduction/max/max.cu) | Warp shuffle 和 block 级归约 |
| [Sum](reduction/sum/sum.cu) | 共享内存、warp shuffle 和向量化归约 |
| [向量 Softmax](reduction/softmax/softmax.cu) | 分步执行归约与归一化 |
| [矩阵 Softmax](reduction/softmax_matrix/softmax_matrix.cu) | Warp 级逐行和逐列归约 |
| [矩阵转置](transpose/transpose.cu) | 合并访存、共享内存 padding 和 swizzling |
| [SGEMV](matmul/gemv/sgemv_k32.cu) | Warp 级归约，含 cuBLAS 基线 |
| [SGEMM](matmul/sgemm/README.md) | 7 个 FP32 版本，涵盖朴素实现、向量化访存和双缓冲，含 cuBLAS 基线 |
| [FlashAttention 风格示例](fused_kernel/flashattention/flashattention.cu) | 每个 query 分配一个 block，分块计算分数并执行 online softmax |

## 编译其他示例

在仓库根目录创建 `build-l4/` 后，运行所需的编译命令。

```bash
nvcc -O3 -arch=sm_89 reduction/max/max.cu -o build-l4/max
nvcc -O3 -arch=sm_89 reduction/sum/sum.cu -o build-l4/sum
nvcc -O3 -arch=sm_89 reduction/softmax/softmax.cu -o build-l4/softmax
nvcc -O3 -arch=sm_89 reduction/softmax_matrix/softmax_matrix.cu -o build-l4/softmax_matrix
nvcc -O3 -arch=sm_89 transpose/transpose.cu -o build-l4/transpose
nvcc -O3 -arch=sm_89 matmul/gemv/sgemv_k32.cu -lcublas -o build-l4/sgemv_k32
nvcc -O3 -arch=sm_89 matmul/sgemm/sgemm.cu -lcublas -o build-l4/sgemm

./build-l4/sgemm 0   # cuBLAS 基线
./build-l4/sgemm 7   # 双缓冲版本
```

运行 `bash matmul/sgemm/tools/test.sh` 可以测试 cuBLAS 和全部 7 个 SGEMM 版本。脚本会将各版本的日志写到 `matmul/sgemm/build-l4/benchmarks/`。

## PyTorch 扩展

Vector Add 提供可选的 PyTorch 扩展。请使用基于 CUDA 12.8 构建的 PyTorch 2.9.0，并安装匹配的 CUDA Toolkit。

```bash
cd elementwise/vec_add/ext
python setup.py build_ext --inplace
python test_vec_add.py
```

## 性能分析

仓库目前尚未收录 L4 实测结果。编译 Vector Add 后，可从仓库根目录运行 Nsight Compute，跳过 5 次预热并采集一次正式迭代。

```bash
ncu --kernel-name vec_add_kernel --launch-skip 5 --launch-count 1 ./build-l4/vec_add
```

Vector Add 以 L4 的 [300 GB/s 理论显存带宽][l4-specs] 为基准，报告有效带宽占理论峰值的比例。

## 来源与致谢

- SGEMM 示例改编自 [NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)，也参考了 [Optimizing SGEMM on NVIDIA Turing GPUs](https://github.com/yzhaiustc/Optimizing-SGEMM-on-NVIDIA-Turing-GPUs)。
- SGEMV 示例参考了 [How to Optimize in GPU](https://github.com/Liu-xiandong/How_to_optimize_in_GPU/blob/master/sgemv/Sgemv_v0.cu)。

[l4-specs]: https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf


## PyTorch 扩展（`ext/`）：边角料已备好，kernel 自己写

按项目文档的开发模式，每个算子的 `ext/` 里有五个文件。除了 `kernel.cu` 里的 kernel 函数体，其余都是现成的：

| 文件 | 作用 |
| --- | --- |
| `kernel.cu` | **kernel（TODO，自己写）** + host 端发射配置（默认 v0，优化时一起改）；顶部注释写明了语义和建议迭代路线 |
| `kernel.h` | launch 函数声明 |
| `bindings.cpp` | 输入检查（`TORCH_CHECK`）+ pybind11 绑定 |
| `setup.py` | 编译成 Python 模块（sm_86 + sm_89，带 `-lineinfo` 方便 ncu） |
| `test_*.py` | float64 参考实现 + 精度测试（含尾部、数值稳定性、非法输入）+ 性能对比 |

| 算子 | 目录 | Python 调用 |
| --- | --- | --- |
| Reduce Sum / Max | `reduction/reduce/ext` | `reduce_ext.reduce_sum(x)` / `reduce_max(x)` |
| Softmax | `reduction/softmax/ext` | `softmax_ext.softmax(x)` |
| LayerNorm | `fused_kernel/LayerNorm/ext` | `layernorm_ext.layer_norm(x, w, b, eps)` |
| RMSNorm | `fused_kernel/RMSNorm/ext` | `rmsnorm_ext.rms_norm(x, w, eps)` |
| Add + RMSNorm 融合 | `fused_kernel/fused_norm_residual/ext` | `fused_norm_residual_ext.fused_add_rmsnorm(x, res, w, eps)` |
| SGEMM | `matmul/sgemm/ext` | `sgemm_ext.matmul(A, B)` |
| FlashAttention 前向 | `fused_kernel/flashattention/ext` | `flashattention_ext.flash_attn_fwd(q, k, v, causal)` |
| PagedAttention（decode，P2 前置） | `fused_kernel/pageattention/ext` | `pageattention_ext.paged_attention(q, kc, vc, block_tables, seq_lens)` |

```bash
cd reduction/reduce/ext
python setup.py build_ext --inplace
python test_reduce.py          # 精度全过才会跑性能
python test_reduce.py --quick  # 只跑精度
```

- kernel 还是空的时候测试会 FAIL，这是预期的：先编译跑通，再写 kernel，写一点测一点
- 失败时会打印第一个出错的位置和 out / ref 的值，方便加 printf 对比 debug
- 公共工具在 `common/bench_utils.py`：自动识别 3060 / L4 / 4090 的峰值，打印带宽 / 算力利用率；也可用 `PEAK_BW_GBPS`、`PEAK_FP32_TFLOPS` 覆盖
- `reference/ai_ext_kernels/` 是 AI 生成的完整 kernel，只在卡住时对照，不计入自己的实现
