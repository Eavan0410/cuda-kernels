# 编译：cd 到本目录，python setup.py build_ext --inplace
# 生成 topk_ext*.so 后，测试里直接 import topk_ext
# 只编当前机器需要的架构，例如在 Hopper 上：TORCH_CUDA_ARCH_LIST="9.0a" python setup.py build_ext --inplace
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="topk_ext",
    ext_modules=[
        CUDAExtension(
            name="topk_ext",
            sources=["bindings.cpp", "kernel.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "-lineinfo",  # 让 ncu 能把瓶颈对应到源码行
                    "-gencode=arch=compute_86,code=sm_86",  # 3060
                    "-gencode=arch=compute_89,code=sm_89",  # L4 / 4090
                    "-gencode=arch=compute_90a,code=sm_90a",  # H100 / H20 等 Hopper
                ],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
