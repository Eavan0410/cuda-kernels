// Name: Eavan Chen   UNI: yc4941
// 边角料：fused_norm_residual_ext.fused_add_rmsnorm(x, residual, weight, eps=1e-6)
//   返回 (out, residual_out)：
//     residual_out = x + residual              ← 给下一层当残差用
//     out          = RMSNorm(residual_out) * weight
//   这里返回新张量，方便测试。vLLM 的 fused_add_rms_norm 是原地版本
//   （x 被改写成 out，residual 被改写成 residual_out），以后要接 vLLM 时再改成原地。
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <tuple>
#include "kernel.h"

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
    for (const auto *t : {&x, &residual, &weight}) {
        TORCH_CHECK(t->is_cuda(), "all inputs must be CUDA tensors");
        TORCH_CHECK(t->dtype() == torch::kFloat32, "all inputs must be float32");
        TORCH_CHECK(t->is_contiguous(), "all inputs must be contiguous");
        TORCH_CHECK(t->device() == x.device(), "all inputs must be on the same device");
    }
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have the same shape");
    TORCH_CHECK(x.numel() <= INT_MAX, "x is too large for int indexing");
    const int N = static_cast<int>(x.size(-1));
    TORCH_CHECK(weight.dim() == 1 && weight.numel() == N, "weight must be 1-D with size x.size(-1)");

    const at::cuda::CUDAGuard device_guard(x.device());
    torch::Tensor out = torch::empty_like(x);
    torch::Tensor residual_out = torch::empty_like(x);
    if (x.numel() == 0) return {out, residual_out};
    const int M = static_cast<int>(x.numel() / N);

    launch_fused_add_rmsnorm(x.data_ptr<float>(), residual.data_ptr<float>(), weight.data_ptr<float>(),
                             out.data_ptr<float>(), residual_out.data_ptr<float>(),
                             M, N, static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, residual_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_rmsnorm", &fused_add_rmsnorm, "fused residual add + RMSNorm (CUDA, fp32)",
          py::arg("x"), py::arg("residual"), py::arg("weight"), py::arg("eps") = 1e-6);
}
