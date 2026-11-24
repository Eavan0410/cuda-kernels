#pragma once

// x, residual, out, residual_out: [M, N] 行优先连续；weight: [N]
void launch_fused_add_rmsnorm(const float *x, const float *residual, const float *weight,
                              float *out, float *residual_out, int M, int N, float eps);
