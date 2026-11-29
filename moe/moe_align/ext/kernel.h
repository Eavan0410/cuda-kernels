#pragma once

// 版本号 0 .. ALIGN_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"
constexpr int ALIGN_NUM_VERSIONS = 2;

// 直方图放在 shared memory 里，专家数上限
constexpr int ALIGN_MAX_EXPERTS = 1024;

// topk_ids: [numel] int32（[T, K] 展平）
// sorted_ids: [max_padded] int32，max_padded = numel + E * (BM - 1)
// expert_ids: [ceil(max_padded / BM)] int32；num_post: [1] int32
void launch_moe_align(const int *topk_ids, int numel, int E, int BM,
                      int *sorted_ids, int *expert_ids, int *num_post, int max_padded, int version);
