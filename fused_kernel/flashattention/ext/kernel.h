#pragma once

// Q, K, V, O: [B, H, S, D] 行优先连续；scale 通常是 1/sqrt(D)
void launch_flash_attn_fwd(const float *Q, const float *K, const float *V, float *O,
                           int B, int H, int S, int D, float scale, bool causal);
