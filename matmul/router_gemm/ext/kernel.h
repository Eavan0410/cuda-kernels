#pragma once
#include <cuda_bf16.h>

// 版本号 0 .. RG_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"
constexpr int RG_NUM_VERSIONS = 3;

// v2 每个 warp 给所有 token 各留一个累加器，token 数上限
constexpr int RG_V2_MAX_M = 32;

// x: [M, K] bf16；w: [N, K] bf16（nn.Linear 的权重布局）；out: [M, N] fp32；均行优先连续
void launch_router_gemm(const __nv_bfloat16 *x, const __nv_bfloat16 *w, float *out,
                        int M, int N, int K, int version);
