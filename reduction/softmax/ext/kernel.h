#pragma once

constexpr int SOFTMAX_NUM_VERSIONS = 1;

// x, out: [M, N] 行优先连续
void launch_softmax(const float *x, float *out, int M, int N, int version);
