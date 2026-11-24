#pragma once

// 版本号 0 .. REDUCE_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"
constexpr int REDUCE_NUM_VERSIONS = 4;

// out 指向显存里的 1 个 float，bindings.cpp 已经初始化好（sum: 0，max: -inf）
void launch_reduce_sum(const float *x, float *out, int n, int version);
void launch_reduce_max(const float *x, float *out, int n, int version);
