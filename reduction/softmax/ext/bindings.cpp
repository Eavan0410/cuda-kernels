// Python 接口：softmax_ext.softmax(x)，沿最后一维做 softmax
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "kernel.h"

torch::Tensor softmax(torch::Tensor x, int version) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(x.numel() <= INT_MAX, "x is too large for int indexing");

    TORCH_CHECK(version >= 0 && version < SOFTMAX_NUM_VERSIONS,
                "version must be in [0, ", SOFTMAX_NUM_VERSIONS - 1, "]");

    const at::cuda::CUDAGuard device_guard(x.device());
    torch::Tensor out = torch::empty_like(x);

    // 任意形状都看成 [M, N]：N = 最后一维，M = 其余维度之积（每行独立做 softmax）
    const int N = static_cast<int>(x.size(-1));
    if (x.numel() == 0) return out;
    const int M = static_cast<int>(x.numel() / N);

    launch_softmax(x.data_ptr<float>(), out.data_ptr<float>(), M, N, version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax", &softmax, "row-wise softmax over the last dim (CUDA, fp32)", py::arg("x"), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = SOFTMAX_NUM_VERSIONS;
}
