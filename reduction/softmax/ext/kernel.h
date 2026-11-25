#pragma once

// 版本号 0 .. SOFTMAX_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"
constexpr int SOFTMAX_NUM_VERSIONS = 4;

// x, out: [M, N] 行优先连续
void launch_softmax(const float *x, float *out, int M, int N, int version);
