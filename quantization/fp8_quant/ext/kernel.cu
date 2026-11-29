// BF16 → FP8（e4m3fn）按 token 分组的动态量化（DeepSeek-V3 / vLLM 的 per-token-group 做法）
// 语义（和 test_fp8_quant.py 的参考实现一致）：
//   x: [M, K]，每一行按 G 个元素一组切成 K / G 组，每组独立：
//     amax  = max |x|                               （fp32）
//     scale = max(amax, FP8Q_MIN_AMAX) / 448
//     q     = e4m3fn(clamp(x / scale, -448, 448))   （四舍五入到最近，超出范围饱和，不产生 NaN）
//     scales[m][g] = scale                          （反量化：x ≈ q * scale）
//   G = K 时退化成按 token 量化
// 要不要用这个 kernel 取决于赛题接口：如果 MoE 题给的就是 FP8 + scale，这一步可以省掉
//
// 迭代路线：
//   v0  一个 warp 负责一组：每个 lane 读 G/32 个数 → warp 归约求 amax → 算 scale → 量化写回
//   v1  uint4 一次读 8 个 bf16；G = 128 时 16 个 lane 一组，一个 warp 同时做 2 组（宽度 16 的 shuffle）
//       写回用 __nv_cvt_float2_to_fp8x2 两个一起转
// 对照笔记：16 量化与KV Cache INT8实战 §2（量化公式）、§3（粒度）、§5.5（FP8 与 INT8 的网格）；
//           08 Chapter5 §3.3.6.3；06 CUDA编程基础 §D.2.4
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 4;

__global__ void fp8_quant_v0(const __nv_bfloat16 *x, __nv_fp8_e4m3 *q, float *scales, int M, int K, int G)
{
}

// ---------------- host 端发射：按版本分发 ----------------
void launch_fp8_quant(const __nv_bfloat16 *x, __nv_fp8_e4m3 *q, float *scales,
                      int M, int K, int G, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int num_groups = M * (K / G);
    switch (version)
    {
    // 写完 v0 后打开：
    // case 0:
    // {
    //     const dim3 grid((num_groups + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    //     fp8_quant_v0<<<grid, WARPS_PER_BLOCK * WARP, 0, stream>>>(x, q, scales, M, K, G);
    //     break;
    // }
    default:
        TORCH_CHECK(false, "fp8_quant version ", version, " not implemented yet");
    }
    (void)num_groups;
}
