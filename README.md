# CUDA Kernels

手写 CUDA 算子与性能优化实践。

## 进度

| 算子 | 进度 |
| --- | --- |
| Vector Add | 已完成基础实现、Python 绑定、正确性测试与计时；4090 性能评测待完成 |
| Reduce Sum | v1 单 block shared memory 归约已通过 256 个全 1 输入测试；边界处理与多 block 归约待完成 |
| Softmax | 待实现 |
| RMSNorm / LayerNorm | 待实现 |
| Add + RMSNorm 融合 | 待实现 |
| GEMM | 待实现 |

## 仓库结构

```text
cuda-kernels/
├── 00_vec_add/
│   ├── vec_add.cu
│   ├── ncu_vec_add_3060.txt
│   └── ext/
│       ├── kernel.cu
│       ├── kernel.h
│       ├── bindings.cpp
│       ├── setup.py
│       └── test_vec_add.py
├── 01_reduce/
│   └── reduce.cu
└── README.md
```

## 环境

| 用途 | 机器 | 说明 |
| --- | --- | --- |
| 开发与正确性验证 | RTX 3060 Laptop GPU（sm_86，WSL），`ssh 3060` | CUDA 12.8、PyTorch、pybind11、Nsight Compute |
| 性能评测（优先） | GCP L4 24 GB（sm_89），`ssh l4` | 课程额度；nvcc 12.8，`ncu` 需 `sudo $(which ncu) ...` |
| 性能评测 / 大显存 | 优云 RTX 4090 48 GB（sm_89），`ssh 4090` | 驱动 580，nvcc 12.8；与 L4 同为 Ada 架构 |

- 编译扩展时同时覆盖两种架构：`TORCH_CUDA_ARCH_LIST="8.6;8.9" python setup.py build_ext --inplace`
- 在 L4 / 4090 上用 conda 环境 `hw`（torch 2.9.0+cu128，与系统 nvcc 12.8 匹配）
- 性能分析：CUDA Event、Nsight Compute、Nsight Systems
- 同一个算子的性能数字在同一台机器上测，记录时注明 GPU 型号
