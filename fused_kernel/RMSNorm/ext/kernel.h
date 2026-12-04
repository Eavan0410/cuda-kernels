#pragma once

constexpr int RMSNORM_NUM_VERSIONS = 4;

// x, out: [M, N] 行优先连续；weight: [N]
void launch_rmsnorm(const float *x, const float *weight, float *out, int M, int N, float eps, int version = 0);
