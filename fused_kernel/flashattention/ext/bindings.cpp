// Python 接口：flashattention_ext.flash_attn_fwd(q, k, v, causal=False, scale=None) → o
//   q, k, v, o: [B, H, S, D]，FP32，连续。只做前向，q 和 k/v 的序列长度相同。
//   scale 默认 1/sqrt(D)。v0 限制 D <= 128。
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <optional>
#include <climits>
#include <cmath>
#include "kernel.h"

torch::Tensor flash_attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                             bool causal, std::optional<double> scale, int version) {
    for (const auto *t : {&q, &k, &v}) {
        TORCH_CHECK(t->is_cuda(), "q/k/v must be CUDA tensors");
        TORCH_CHECK(t->dtype() == torch::kFloat32, "q/k/v must be float32");
        TORCH_CHECK(t->is_contiguous(), "q/k/v must be contiguous");
        TORCH_CHECK(t->dim() == 4, "q/k/v must be 4-D [B, H, S, D]");
        TORCH_CHECK(t->device() == q.device(), "q/k/v must be on the same device");
    }
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k, v must have the same shape");
    TORCH_CHECK(q.numel() <= INT_MAX, "tensor too large for int indexing");
    const int B = q.size(0), H = q.size(1), S = q.size(2), D = q.size(3);
    TORCH_CHECK(D > 0 && D <= 128, "head dim D must be in [1, 128] for this kernel");

    TORCH_CHECK(version >= 0 && version < FA_NUM_VERSIONS,
                "version must be in [0, ", FA_NUM_VERSIONS - 1, "]");

    const at::cuda::CUDAGuard device_guard(q.device());
    torch::Tensor o = torch::empty_like(q);
    if (q.numel() == 0) return o;
    const float sm_scale = scale.has_value() ? static_cast<float>(*scale) : 1.0f / std::sqrt(static_cast<float>(D));

    launch_flash_attn_fwd(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), o.data_ptr<float>(),
                          B, H, S, D, sm_scale, causal, version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_attn_fwd", &flash_attn_fwd, "FlashAttention forward (CUDA, fp32)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal") = false, py::arg("scale") = py::none(), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = FA_NUM_VERSIONS;
}
