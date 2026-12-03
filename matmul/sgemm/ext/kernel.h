#pragma once

// 形状不满足某版本要求时抛 "unsupported shape"
constexpr int SGEMM_NUM_VERSIONS = 3;

// A: [M, K], B: [K, N], C: [M, N]，全部行优先连续
void launch_sgemm(const float *A, const float *B, float *C, int M, int N, int K, int version);
