#pragma once
#include <cuda_bf16.h>

constexpr int DECODE_HEAD_DIM = 128;
constexpr int DECODE_NUM_VERSIONS = 4;

void launch_flash_decoding(const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, __nv_bfloat16* out,
                           float* partial, int rows, int hq, int hkv, int tokens, int splits,
                           int version);
