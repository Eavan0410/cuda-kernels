// Python 接口：weights, ids = topk_ext.topk_softmax(logits, k, renormalize, version)
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <tuple>
#include "kernel.h"

std::tuple<torch::Tensor, torch::Tensor> topk_softmax(torch::Tensor logits, int64_t k, bool renormalize, int version)
{
    TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
    const bool is_bf16 = logits.dtype() == torch::kBFloat16;
    TORCH_CHECK(logits.dtype() == torch::kFloat32 || is_bf16, "logits must be float32 or bfloat16");
    TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2-D [T, E]");
    TORCH_CHECK(logits.numel() <= INT_MAX, "logits is too large for int indexing");
    const int64_t T = logits.size(0), E = logits.size(1);
    TORCH_CHECK(E >= 1 && E <= TOPK_MAX_EXPERTS, "unsupported shape: E must be in [1, ", TOPK_MAX_EXPERTS, "]");
    TORCH_CHECK(k >= 1 && k <= E, "k must be in [1, E]");
    TORCH_CHECK(k <= TOPK_MAX_K, "k must be <= ", TOPK_MAX_K);
    TORCH_CHECK(version >= 0 && version < TOPK_NUM_VERSIONS,
                "version must be in [0, ", TOPK_NUM_VERSIONS - 1, "]");

    const at::cuda::CUDAGuard device_guard(logits.device());
    auto weights = torch::empty({T, k}, logits.options().dtype(torch::kFloat32)); // 权重固定 fp32
    auto ids = torch::empty({T, k}, logits.options().dtype(torch::kInt32));
    if (T == 0)
        return {weights, ids};

    launch_topk_softmax(logits.data_ptr(), is_bf16, weights.data_ptr<float>(), ids.data_ptr<int>(),
                        (int)T, (int)E, (int)k, renormalize, version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {weights, ids};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("topk_softmax", &topk_softmax, "MoE routing: softmax + top-k (+ renormalize); logits fp32/bf16 -> weights fp32, ids int32",
          py::arg("logits"), py::arg("k"), py::arg("renormalize") = true, py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = TOPK_NUM_VERSIONS;
    m.attr("MAX_EXPERTS") = TOPK_MAX_EXPERTS;
    m.attr("MAX_K") = TOPK_MAX_K;
}
