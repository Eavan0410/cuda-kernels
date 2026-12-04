#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include "kernel.h"

static void check_input(const torch::Tensor &x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.numel() > 0, "x must be non-empty");
    TORCH_CHECK(x.numel() <= INT_MAX, "x is too large for int indexing");
}

// V3 使用 float4，要求起始地址为 16 字节对齐。
static void check_alignment(const torch::Tensor &x, int version) {
    if (version >= 3) {
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0,
                    "float4 versions need a 16-byte aligned pointer (e.g. not x[1:])");
    }
}

static void check_version(int version) {
    TORCH_CHECK(version >= 0 && version < REDUCE_NUM_VERSIONS,
                "version must be in [0, ", REDUCE_NUM_VERSIONS - 1, "]");
}

torch::Tensor reduce_max(torch::Tensor x, int version) {
    check_input(x);
    check_version(version);
    check_alignment(x, version);
    const at::cuda::CUDAGuard device_guard(x.device());
    // 输出初值是 -inf（不是 0！全负数输入时初值 0 会得到错误答案）
    torch::Tensor out = torch::full({}, -INFINITY, x.options());
    launch_reduce_max(x.data_ptr<float>(), out.data_ptr<float>(), static_cast<int>(x.numel()), version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("max", &reduce_max, "max of all elements (CUDA, fp32)", py::arg("x"), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = REDUCE_NUM_VERSIONS;
}
