# Max

对连续、非空的 CUDA FP32 张量做全局归约，返回包含所有元素最大值的 CUDA 标量张量。默认使用 V0，V3 要求输入起始地址为 16 字节对齐。

## 编译和测试

在仓库根目录运行：

```bash
cd reduction/max/ext
python setup.py build_ext --inplace
python test_max.py             # 精度测试和性能对比
python test_max.py --quick     # 只测精度
python test_max.py --version 1 # 只测 V1
```

Python 入口为 `max_ext.max(x, version=0)`。

各版本实现和 L4 性能见 [RESULTS.md](ext/RESULTS.md)，原始测试记录见 [max.txt](../../results/L4/max.txt)。
