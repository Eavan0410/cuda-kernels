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

- 开发与正确性验证：RTX 3060 Laptop GPU
- 性能评测：优云智算 RTX 4090（待完成）
- 系统：Linux
- CUDA Toolkit：12.8（当前开发环境）
- Python 扩展：PyTorch、pybind11
- 性能分析：CUDA Event、Nsight Compute
