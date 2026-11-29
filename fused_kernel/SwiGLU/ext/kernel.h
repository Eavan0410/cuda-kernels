#pragma once
#include <cuda_bf16.h>

// 版本号 0 .. SWIGLU_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"
constexpr int SWIGLU_NUM_VERSIONS = 3;

// x: [M, 2D] bf16，每行前 D 个是 gate、后 D 个是 up；out: [M, D] bf16；均行优先连续
void launch_swiglu(const __nv_bfloat16 *x, __nv_bfloat16 *out, int M, int D, int version);
