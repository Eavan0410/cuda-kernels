#pragma once

// 版本号 0 .. SGEMM_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"，
// 形状不满足某版本要求时抛 "unsupported shape"
constexpr int SGEMM_NUM_VERSIONS = 4;

// A: [M, K], B: [K, N], C: [M, N]，全部行优先连续
void launch_sgemm(const float *A, const float *B, float *C, int M, int N, int K, int version);
