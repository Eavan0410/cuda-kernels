// Python 接口：out = swiglu_ext.silu_and_mul(x, version)   # x: [M, 2D] = [gate | up]
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "kernel.h"

torch::Tensor silu_and_mul(torch::Tensor x, int version)
{
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dim() == 2, "x must be 2-D [M, 2D]");
    TORCH_CHECK(x.size(1) % 2 == 0, "last dim must be even ([gate | up])");
    TORCH_CHECK(x.numel() <= INT_MAX, "x is too large for int indexing");
    TORCH_CHECK(version >= 0 && version < SWIGLU_NUM_VERSIONS,
                "version must be in [0, ", SWIGLU_NUM_VERSIONS - 1, "]");
    const int64_t M = x.size(0), D = x.size(1) / 2;
    if (version >= 1)
        TORCH_CHECK(D % 8 == 0, "unsupported shape: v", version, " needs D % 8 == 0 (uint4 loads)");

    const at::cuda::CUDAGuard device_guard(x.device());
    auto out = torch::empty({M, D}, x.options());
    if (M == 0 || D == 0)
        return out;

    launch_swiglu(reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr<at::BFloat16>()),
                  reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()), (int)M, (int)D, version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("silu_and_mul", &silu_and_mul, "SwiGLU: silu(gate) * up, bf16 in/out, fp32 math",
          py::arg("x"), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = SWIGLU_NUM_VERSIONS;
}
