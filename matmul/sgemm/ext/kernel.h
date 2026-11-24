#pragma once

// A: [M, K], B: [K, N], C: [M, N]，全部行优先连续
void launch_sgemm(const float *A, const float *B, float *C, int M, int N, int K);
