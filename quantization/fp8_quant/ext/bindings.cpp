// Python 接口：q, scales = fp8_quant_ext.per_token_group_quant(x, group_size, version)
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <tuple>
#include "kernel.h"

std::tuple<torch::Tensor, torch::Tensor> per_token_group_quant(torch::Tensor x, int64_t G, int version)
{
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dim() == 2, "x must be 2-D [M, K]");
    TORCH_CHECK(x.numel() <= INT_MAX, "x is too large for int indexing");
    const int64_t M = x.size(0), K = x.size(1);
    TORCH_CHECK(G >= 8 && G % 8 == 0, "group_size must be a positive multiple of 8");
    TORCH_CHECK(K % G == 0, "K must be a multiple of group_size");
    TORCH_CHECK(version >= 0 && version < FP8Q_NUM_VERSIONS,
                "version must be in [0, ", FP8Q_NUM_VERSIONS - 1, "]");

    const at::cuda::CUDAGuard device_guard(x.device());
    auto q = torch::empty({M, K}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::empty({M, K / G}, x.options().dtype(torch::kFloat32));
    if (M == 0)
        return {q, scales};

    launch_fp8_quant(reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr<at::BFloat16>()),
                     reinterpret_cast<__nv_fp8_e4m3 *>(q.data_ptr()), scales.data_ptr<float>(),
                     (int)M, (int)K, (int)G, version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("per_token_group_quant", &per_token_group_quant, "BF16 -> FP8 e4m3fn per-token-group dynamic quant",
          py::arg("x"), py::arg("group_size") = 128, py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = FP8Q_NUM_VERSIONS;
}
