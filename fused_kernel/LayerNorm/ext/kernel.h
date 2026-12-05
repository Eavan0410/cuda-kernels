#pragma once

constexpr int LAYERNORM_NUM_VERSIONS = 4;

// x, out: [M, N] 行优先连续；weight, bias: [N]
void launch_layernorm(const float *x, const float *weight, const float *bias, float *out,
                      int M, int N, float eps, int version = 0);
