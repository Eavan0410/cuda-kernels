#pragma once

// 版本号 0 .. FA_NUM_VERSIONS-1；还没实现的版本抛 "not implemented yet"，
// 某版本不支持的设置（例如 v0 的 causal）抛 "unsupported"
constexpr int FA_NUM_VERSIONS = 2;

// Q, K, V, O: [B, H, S, D] 行优先连续；scale 通常是 1/sqrt(D)
void launch_flash_attn_fwd(const float *Q, const float *K, const float *V, float *O,
                           int B, int H, int S, int D, float scale, bool causal, int version);
