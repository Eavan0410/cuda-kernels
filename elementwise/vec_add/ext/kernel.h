#pragma once

// 版本号 0 .. VEC_ADD_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"
constexpr int VEC_ADD_NUM_VERSIONS = 2;
// 用 float4 读写的版本（要求指针 16 字节对齐），bindings.cpp 会检查
constexpr int VEC_ADD_FIRST_FLOAT4_VERSION = 1;

void launch_vec_add(const float *a, const float *b, float *c, int n, int version);
