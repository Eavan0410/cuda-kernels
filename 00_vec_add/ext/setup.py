from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name="my_ops",
    ext_modules=[
        CUDAExtension(
            name="my_ops",          
            sources=["bindings.cpp", "kernel.cu"],  
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)