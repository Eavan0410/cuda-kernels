#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "kernel.h"

torch::Tensor topk_select(torch::Tensor scores, int64_t k, int version) {
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == torch::kFloat32 &&
                scores.is_contiguous() && scores.dim() == 2,
                "scores must be a contiguous CUDA float32 matrix");
    TORCH_CHECK(scores.size(0) <= INT_MAX && scores.size(1) <= INT_MAX - 256,
                "matrix shape exceeds the supported range");
    TORCH_CHECK(k >= 0 && k <= scores.size(1), "k must be in [0, scores.size(1)]");
    TORCH_CHECK(version >= 0 && version < TOPK_NUM_VERSIONS, "unsupported top-k version");

    const c10::cuda::CUDAGuard guard(scores.device());
    auto indices = torch::empty({scores.size(0), k}, scores.options().dtype(torch::kInt32));
    if (indices.numel() != 0) {
        launch_topk_select(scores.data_ptr<float>(), indices.data_ptr<int>(),
                           scores.size(0), scores.size(1), k, version);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return indices;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("select", &topk_select, "Exact top-k indices in index order",
          py::arg("scores"), py::arg("k"), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = TOPK_NUM_VERSIONS;
}
