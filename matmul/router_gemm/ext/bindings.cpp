// Python 接口：out = router_gemm_ext.router_gemm(x, w, version)   # out = x @ w.T，fp32
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "kernel.h"

torch::Tensor router_gemm(torch::Tensor x, torch::Tensor w, int version)
{
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "x and w must be CUDA tensors");
    TORCH_CHECK(x.device() == w.device(), "x and w must be on the same device");
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16, "x and w must be bfloat16");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "x and w must be contiguous");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "x must be [M, K] and w must be [N, K]");
    TORCH_CHECK(x.size(1) == w.size(1), "K mismatch: x is [M, K], w is [N, K]");
    TORCH_CHECK(x.numel() <= INT_MAX && w.numel() <= INT_MAX, "too large for int indexing");
    TORCH_CHECK(version >= 0 && version < RG_NUM_VERSIONS,
                "version must be in [0, ", RG_NUM_VERSIONS - 1, "]");
    const int64_t M = x.size(0), N = w.size(0), K = x.size(1);
    if (version >= 1)
        TORCH_CHECK(K % 8 == 0, "unsupported shape: v", version, " needs K % 8 == 0 (uint4 loads)");
    if (version == 2)
        TORCH_CHECK(M <= RG_V2_MAX_M, "unsupported shape: v2 needs M <= ", RG_V2_MAX_M);

    const at::cuda::CUDAGuard device_guard(x.device());
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    if (M == 0 || N == 0)
        return out;
    TORCH_CHECK(K > 0, "K must be positive");

    launch_router_gemm(reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr<at::BFloat16>()),
                       reinterpret_cast<const __nv_bfloat16 *>(w.data_ptr<at::BFloat16>()),
                       out.data_ptr<float>(), (int)M, (int)N, (int)K, version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("router_gemm", &router_gemm, "small-M router GEMM: out = x @ w.T (bf16 in, fp32 out)",
          py::arg("x"), py::arg("w"), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = RG_NUM_VERSIONS;
    m.attr("V2_MAX_M") = RG_V2_MAX_M;
}
