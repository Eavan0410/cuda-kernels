// 边角料：
//   sorted_ids, expert_ids, num_post = moe_align_ext.moe_align_block_size(topk_ids, num_experts, block_size, version)
//   moe_align_ext.moe_align_block_size_out(topk_ids, num_experts, block_size, sorted_ids, expert_ids, num_post, version)
//     ↑ 写进调用方给的 buffer（比赛接口一般是预分配输出），测试用它检查「每个位置都写到」
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <tuple>
#include "kernel.h"

static int64_t max_padded_len(int64_t numel, int64_t E, int64_t BM) { return numel + E * (BM - 1); }

static void check_inputs(const torch::Tensor &topk_ids, int64_t E, int64_t BM, int version)
{
    TORCH_CHECK(topk_ids.is_cuda(), "topk_ids must be a CUDA tensor");
    TORCH_CHECK(topk_ids.dtype() == torch::kInt32, "topk_ids must be int32");
    TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2-D [T, K]");
    TORCH_CHECK(E >= 1 && E <= ALIGN_MAX_EXPERTS, "num_experts must be in [1, ", ALIGN_MAX_EXPERTS, "]");
    TORCH_CHECK(BM >= 1 && BM <= 1024, "block_size must be in [1, 1024]");
    TORCH_CHECK(max_padded_len(topk_ids.numel(), E, BM) <= INT_MAX, "too many tokens for int indexing");
    TORCH_CHECK(version >= 0 && version < ALIGN_NUM_VERSIONS,
                "version must be in [0, ", ALIGN_NUM_VERSIONS - 1, "]");
}

void moe_align_block_size_out(torch::Tensor topk_ids, int64_t E, int64_t BM,
                              torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor num_post, int version)
{
    check_inputs(topk_ids, E, BM, version);
    const int64_t numel = topk_ids.numel();
    const int64_t maxp = max_padded_len(numel, E, BM);
    const int64_t nblk = (maxp + BM - 1) / BM;
    for (auto *t : {&sorted_ids, &expert_ids, &num_post})
    {
        TORCH_CHECK(t->is_cuda() && t->device() == topk_ids.device(), "outputs must be on the same CUDA device");
        TORCH_CHECK(t->dtype() == torch::kInt32 && t->is_contiguous(), "outputs must be contiguous int32");
    }
    TORCH_CHECK(sorted_ids.numel() == maxp, "sorted_ids must have numel + E*(BM-1) = ", maxp, " elements");
    TORCH_CHECK(expert_ids.numel() == nblk, "expert_ids must have ceil(max_padded / BM) = ", nblk, " elements");
    TORCH_CHECK(num_post.numel() == 1, "num_tokens_post_pad must have 1 element");

    const at::cuda::CUDAGuard device_guard(topk_ids.device());
    launch_moe_align(topk_ids.data_ptr<int>(), (int)numel, (int)E, (int)BM,
                     sorted_ids.data_ptr<int>(), expert_ids.data_ptr<int>(), num_post.data_ptr<int>(),
                     (int)maxp, version);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_align_block_size(torch::Tensor topk_ids, int64_t E, int64_t BM, int version)
{
    check_inputs(topk_ids, E, BM, version);
    const int64_t maxp = max_padded_len(topk_ids.numel(), E, BM);
    auto opt = topk_ids.options();
    auto sorted_ids = torch::empty({maxp}, opt);
    auto expert_ids = torch::empty({(maxp + BM - 1) / BM}, opt);
    auto num_post = torch::empty({1}, opt);
    moe_align_block_size_out(topk_ids, E, BM, sorted_ids, expert_ids, num_post, version);
    return {sorted_ids, expert_ids, num_post};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("moe_align_block_size", &moe_align_block_size, "MoE: group token slots by expert, pad to block_size",
          py::arg("topk_ids"), py::arg("num_experts"), py::arg("block_size"), py::arg("version") = 0);
    m.def("moe_align_block_size_out", &moe_align_block_size_out, "same, writing into caller-provided buffers",
          py::arg("topk_ids"), py::arg("num_experts"), py::arg("block_size"),
          py::arg("sorted_ids"), py::arg("expert_ids"), py::arg("num_tokens_post_pad"), py::arg("version") = 0);
    m.attr("NUM_VERSIONS") = ALIGN_NUM_VERSIONS;
    m.attr("MAX_EXPERTS") = ALIGN_MAX_EXPERTS;
}
