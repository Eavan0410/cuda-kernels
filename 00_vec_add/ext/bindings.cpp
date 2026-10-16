#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>  
#include "kernel.h"

torch::Tensor vec_add(torch::Tensor a, torch::Tensor b) {

    TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
    TORCH_CHECK(a.device() == b.device(), "a and b must be on the same device");
    TORCH_CHECK(a.dtype()==torch::kFloat32, "a must be float32");
    TORCH_CHECK(b.dtype()==torch::kFloat32, "b must be float32");
    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(a.sizes()==b.sizes(), "a and b must have the same shape");

    const at::cuda::CUDAGuard device_guard(a.device());

    torch::Tensor c = torch::empty_like(a);

    int n = a.numel();
    if (n == 0) return c;

    launch_vec_add(a.data_ptr<float>(),b.data_ptr<float>(),c.data_ptr<float>(),  n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vec_add", &vec_add, "c = a + b (CUDA)");
}