#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "kernel.h"

torch::Tensor matmul(torch::Tensor A, torch::Tensor B, int version) {
    for (const auto *t : {&A, &B}) {
        TORCH_CHECK(t->is_cuda(), "inputs must be CUDA tensors");
        TORCH_CHECK(t->dtype() == torch::kFloat32, "inputs must be float32");
        TORCH_CHECK(t->is_contiguous(), "inputs must be contiguous (row-major)");
        TORCH_CHECK(t->dim() == 2, "inputs must be 2-D");
        TORCH_CHECK(t->device() == A.device(), "inputs must be on the same device");
    }
    TORCH_CHECK(A.size(1) == B.size(0), "inner dims must match: A[M,K] @ B[K,N]");
    const int64_t M = A.size(0), K = A.size(1), N = B.size(1);
    TORCH_CHECK(M * K <= INT_MAX && K * N <= INT_MAX && M * N <= INT_MAX, "matrix too large for int indexing");

    TORCH_CHECK(version >= 0 && version < SGEMM_NUM_VERSIONS,
                "version must be in [0, ", SGEMM_NUM_VERSIONS - 1, "]");

    const at::cuda::CUDAGuard device_guard(A.device());
    torch::Tensor C = torch::empty({M, N}, A.options());
    if (M == 0 || N == 0) return C;
    if (K == 0) return C.zero_();

    launch_sgemm(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
                 static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matmul", &matmul, "C[M,N] = A[M,K] @ B[K,N] (CUDA, fp32, row-major)", py::arg("A"), py::arg("B"), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = SGEMM_NUM_VERSIONS;
}
