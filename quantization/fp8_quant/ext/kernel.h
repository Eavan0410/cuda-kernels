#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// 版本号 0 .. FP8Q_NUM_VERSIONS-1；还没实现的版本会抛 "not implemented yet"
constexpr int FP8Q_NUM_VERSIONS = 2;

constexpr float FP8_E4M3_MAX = 448.f;   // e4m3fn 能表示的最大值（没有 inf）
constexpr float FP8Q_MIN_AMAX = 1e-10f; // 全 0 的组也要有一个正的 scale，避免除以 0

// x: [M, K] bf16；q: [M, K] e4m3fn；scales: [M, K / G] fp32，均行优先连续
void launch_fp8_quant(const __nv_bfloat16 *x, __nv_fp8_e4m3 *q, float *scales,
                      int M, int K, int G, int version);
