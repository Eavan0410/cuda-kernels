# Name: Eavan Chen   UNI: yc4941
# 编译：cd 到本目录，python setup.py build_ext --inplace
# 生成 fused_norm_residual_ext*.so 后，测试里直接 import fused_norm_residual_ext
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="fused_norm_residual_ext",
    ext_modules=[
        CUDAExtension(
            name="fused_norm_residual_ext",
            sources=["bindings.cpp", "kernel.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "-lineinfo",  # 让 ncu 能把瓶颈对应到源码行
                    "-gencode=arch=compute_86,code=sm_86",  # 3060
                    "-gencode=arch=compute_89,code=sm_89",  # L4 / 4090
                ],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
