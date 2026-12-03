// Python 接口：vec_add_ext.vec_add(a, b, version=0) → c = a + b
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cstdint>
#include "kernel.h"

static bool aligned16(const torch::Tensor &t) {
    return reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0;
}

torch::Tensor vec_add(torch::Tensor a, torch::Tensor b, int version) {
    for (const auto *t : {&a, &b}) {
        TORCH_CHECK(t->is_cuda(), "inputs must be CUDA tensors");
        TORCH_CHECK(t->dtype() == torch::kFloat32, "inputs must be float32");
        TORCH_CHECK(t->is_contiguous(), "inputs must be contiguous");
        TORCH_CHECK(t->device() == a.device(), "inputs must be on the same device");
    }
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have the same shape");
    TORCH_CHECK(a.numel() <= INT_MAX, "tensor too large for int indexing");
    TORCH_CHECK(version >= 0 && version < VEC_ADD_NUM_VERSIONS,
                "version must be in [0, ", VEC_ADD_NUM_VERSIONS - 1, "]");

    const at::cuda::CUDAGuard device_guard(a.device());
    torch::Tensor c = torch::empty_like(a);
    if (a.numel() == 0) return c;
    if (version >= VEC_ADD_FIRST_FLOAT4_VERSION) {
        TORCH_CHECK(aligned16(a) && aligned16(b) && aligned16(c),
                    "float4 versions need 16-byte aligned pointers (e.g. not x[1:])");
    }

    launch_vec_add(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(),
                   static_cast<int>(a.numel()), version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vec_add", &vec_add, "c = a + b (CUDA, fp32)", py::arg("a"), py::arg("b"), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = VEC_ADD_NUM_VERSIONS;
}
