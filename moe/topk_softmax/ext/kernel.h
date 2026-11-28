#pragma once

// 版本号 0 .. TOPK_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"
constexpr int TOPK_NUM_VERSIONS = 2;

// 每个 lane 最多存 TOPK_MAX_VPT 个专家 → E ≤ 32 * TOPK_MAX_VPT
constexpr int TOPK_MAX_VPT = 8;
constexpr int TOPK_MAX_EXPERTS = 32 * TOPK_MAX_VPT;

// 第 j 名由 lane j 保管 → K ≤ 32（实际模型 K 一般是 2~8）
constexpr int TOPK_MAX_K = 32;

// logits: [T, E] 行优先连续，fp32 或 bf16（logits_bf16 = true 表示 bf16）
// weights: [T, K] fp32；ids: [T, K] int32（不论输入是什么类型，输出都是这两种）
void launch_topk_softmax(const void *logits, bool logits_bf16, float *weights, int *ids,
                         int T, int E, int K, bool renormalize, int version);
