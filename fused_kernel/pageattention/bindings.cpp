// Name: Eavan Chen   UNI: yc4941
// 边角料：pageattention_ext.paged_attention(query, key_cache, value_cache, block_tables, seq_lens, scale=None)
//   decode 阶段的 PagedAttention：每个序列只有 1 个新 query token，去读它分散在各个物理块里的 KV cache。
//
//   query:        [num_seqs, num_heads, head_size]                          fp32
//   key_cache:    [num_blocks, block_size, num_kv_heads, head_size]         fp32
//   value_cache:  [num_blocks, block_size, num_kv_heads, head_size]         fp32
//   block_tables: [num_seqs, max_blocks_per_seq]  int32，逻辑块号 → 物理块号
//   seq_lens:     [num_seqs]                      int32，每个序列已有的 token 数（含当前 token）
//   返回 out:     [num_seqs, num_heads, head_size]
//
//   注意：这是简化的 cache 布局（按 [块, 块内位置, kv 头, 维度] 排）。vLLM 真实布局是
//   key [num_blocks, num_kv_heads, head_size/x, block_size, x]、value [num_blocks, num_kv_heads, head_size, block_size]，
//   P2 做 int8 KV cache 时再对齐 vLLM 的接口和布局。
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
#include <optional>
#include "kernel.h"

torch::Tensor paged_attention(torch::Tensor query, torch::Tensor key_cache, torch::Tensor value_cache,
                              torch::Tensor block_tables, torch::Tensor seq_lens, std::optional<double> scale) {
    for (const auto *t : {&query, &key_cache, &value_cache, &block_tables, &seq_lens}) {
        TORCH_CHECK(t->is_cuda(), "all inputs must be CUDA tensors");
        TORCH_CHECK(t->is_contiguous(), "all inputs must be contiguous");
        TORCH_CHECK(t->device() == query.device(), "all inputs must be on the same device");
    }
    TORCH_CHECK(query.dtype() == torch::kFloat32 && key_cache.dtype() == torch::kFloat32 &&
                value_cache.dtype() == torch::kFloat32, "query / caches must be float32");
    TORCH_CHECK(block_tables.dtype() == torch::kInt32 && seq_lens.dtype() == torch::kInt32,
                "block_tables / seq_lens must be int32");
    TORCH_CHECK(query.dim() == 3, "query must be [num_seqs, num_heads, head_size]");
    TORCH_CHECK(key_cache.dim() == 4, "key_cache must be [num_blocks, block_size, num_kv_heads, head_size]");
    TORCH_CHECK(key_cache.sizes() == value_cache.sizes(), "key_cache and value_cache must have the same shape");
    TORCH_CHECK(block_tables.dim() == 2 && seq_lens.dim() == 1, "block_tables must be 2-D, seq_lens 1-D");
    TORCH_CHECK(key_cache.numel() <= INT_MAX, "cache too large for int indexing");

    const int num_seqs = query.size(0), num_heads = query.size(1), head_size = query.size(2);
    const int num_blocks = key_cache.size(0), block_size = key_cache.size(1), num_kv_heads = key_cache.size(2);
    const int max_blocks_per_seq = block_tables.size(1);
    TORCH_CHECK(key_cache.size(3) == head_size, "cache head_size must match query");
    TORCH_CHECK(num_kv_heads > 0 && num_heads % num_kv_heads == 0, "num_heads must be a multiple of num_kv_heads (GQA)");
    TORCH_CHECK(block_tables.size(0) == num_seqs && seq_lens.size(0) == num_seqs, "batch size mismatch");
    TORCH_CHECK(head_size > 0 && head_size <= 256, "head_size must be in [1, 256]");

    const at::cuda::CUDAGuard device_guard(query.device());
    torch::Tensor out = torch::empty_like(query);
    if (num_seqs == 0) return out;

    // 这里读回 max_seq_len 会引起一次 GPU→CPU 同步：v0 先这样，方便 kernel 用它分配 shared memory
    const int max_seq_len = seq_lens.max().item<int>();
    TORCH_CHECK(seq_lens.min().item<int>() >= 1, "every seq_len must be >= 1");
    TORCH_CHECK(max_seq_len <= max_blocks_per_seq * block_size, "seq_len exceeds block_tables capacity");
    (void)num_blocks;

    const float sm_scale = scale.has_value() ? static_cast<float>(*scale)
                                             : 1.0f / std::sqrt(static_cast<float>(head_size));

    launch_paged_attention(out.data_ptr<float>(), query.data_ptr<float>(),
                           key_cache.data_ptr<float>(), value_cache.data_ptr<float>(),
                           block_tables.data_ptr<int>(), seq_lens.data_ptr<int>(),
                           num_seqs, num_heads, num_kv_heads, head_size, block_size,
                           max_blocks_per_seq, max_seq_len, sm_scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("paged_attention", &paged_attention, "decode PagedAttention (CUDA, fp32, simplified cache layout)",
          py::arg("query"), py::arg("key_cache"), py::arg("value_cache"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("scale") = py::none());
}
