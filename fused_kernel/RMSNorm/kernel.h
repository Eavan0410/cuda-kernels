#pragma once

// x, out: [M, N] 行优先连续；weight: [N]
void launch_rmsnorm(const float *x, const float *weight, float *out, int M, int N, float eps);
