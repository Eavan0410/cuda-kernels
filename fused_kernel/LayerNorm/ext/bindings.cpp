// Python 接口：layernorm_ext.layer_norm(x, weight, bias, eps=1e-5, version=0)，沿最后一维归一化
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "kernel.h"

torch::Tensor layer_norm(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps, int version) {
    TORCH_CHECK(version >= 0 && version < LAYERNORM_NUM_VERSIONS,
                "LayerNorm version ", version, " is not implemented");
    for (const auto *t : {&x, &weight, &bias}) {
        TORCH_CHECK(t->is_cuda(), "all inputs must be CUDA tensors");
        TORCH_CHECK(t->dtype() == torch::kFloat32, "all inputs must be float32");
        TORCH_CHECK(t->is_contiguous(), "all inputs must be contiguous");
        TORCH_CHECK(t->device() == x.device(), "all inputs must be on the same device");
    }
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(x.numel() <= INT_MAX, "x is too large for int indexing");
    const int N = static_cast<int>(x.size(-1));
    TORCH_CHECK(weight.dim() == 1 && weight.numel() == N, "weight must be 1-D with size x.size(-1)");
    TORCH_CHECK(bias.dim() == 1 && bias.numel() == N, "bias must be 1-D with size x.size(-1)");

    const at::cuda::CUDAGuard device_guard(x.device());
    torch::Tensor out = torch::empty_like(x);
    if (x.numel() == 0) return out;
    const int M = static_cast<int>(x.numel() / N);

    launch_layernorm(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
                     out.data_ptr<float>(), M, N, static_cast<float>(eps), version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("layer_norm", &layer_norm, "LayerNorm over the last dim (CUDA, fp32)",
          py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("eps") = 1e-5, py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = LAYERNORM_NUM_VERSIONS;
}
