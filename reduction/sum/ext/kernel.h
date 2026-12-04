#pragma once

constexpr int REDUCE_NUM_VERSIONS = 4;

// out 指向显存中的一个 float，调用前初始化为 0。
void launch_reduce_sum(const float *x, float *out, int n, int version);
