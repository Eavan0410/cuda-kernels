#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <optional>
#include <pybind11/stl.h>
#include "kernel.h"

torch::Tensor decode(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t splits,
                     std::optional<int> version) {
    for (const auto* x : {&q, &k, &v}) {
        TORCH_CHECK(x->is_cuda() && x->device() == q.device() && x->is_contiguous() &&
                    x->scalar_type() == torch::kBFloat16,
                    "q, k and v must be contiguous BF16 tensors on the same CUDA device");
    }
    TORCH_CHECK(q.dim() == 3 && k.dim() == 4 && v.sizes() == k.sizes(),
                "expected q[B,Hq,D] and k/v[B,Hkv,T,D]");
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(2) == DECODE_HEAD_DIM &&
                k.size(3) == DECODE_HEAD_DIM, "batch sizes must match and D must be 128");
    const auto hq = q.size(1), hkv = k.size(1), tokens = k.size(2);
    TORCH_CHECK(hkv > 0 && hq > 0 && hq % hkv == 0 && hq <= INT_MAX, "invalid GQA head counts");
    TORCH_CHECK(splits >= 1 && splits <= tokens && tokens <= INT_MAX && splits <= 128,
                "splits must be in [1, min(T, 128)]");
    const int selected = version.value_or(splits == 1 ? 0 : 1);
    TORCH_CHECK(selected >= 0 && selected < DECODE_NUM_VERSIONS, "unsupported decode version");
    TORCH_CHECK(selected != 0 || splits == 1, "v0 requires one split");
    TORCH_CHECK(selected != 1 || splits > 1, "v1 requires multiple splits");
    const auto rows = q.numel() / DECODE_HEAD_DIM;
    TORCH_CHECK(rows <= (INT_MAX - 4) / splits, "too many query heads and splits");

    const c10::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty_like(q);
    if (rows == 0) return out;
    auto partial = splits == 1 ? torch::Tensor() :
        torch::empty({rows, splits, DECODE_HEAD_DIM + 2}, q.options().dtype(torch::kFloat32));
    const auto ptr = [](const torch::Tensor& x) {
        return reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    };
    launch_flash_decoding(ptr(q), ptr(k), ptr(v),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        partial.defined() ? partial.data_ptr<float>() : nullptr, rows, hq, hkv, tokens, splits, selected);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &decode, "GQA decode over a contiguous KV prefix",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("splits") = 1,
          py::arg("version") = py::none());
    m.attr("NUM_VERSIONS") = DECODE_NUM_VERSIONS;
}
