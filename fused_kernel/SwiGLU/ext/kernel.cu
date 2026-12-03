// SwiGLU（silu_and_mul）：gate 和 up 两个 GEMM 的输出拼在一起，融合成一个 kernel
// 语义（和 test_swiglu.py 的参考实现一致）：
//   x: [M, 2D] = [gate | up]
//   out[m][d] = bf16( silu(g) * u )，g = fp32(x[m][d])，u = fp32(x[m][D + d])
//   silu(g) = g / (1 + exp(-g))，全程 fp32 计算，最后才转回 bf16
// 每个输出元素读取 4 字节并写入 2 字节。
//
// 迭代路线：
//   v0  一个线程算一个输出，grid-stride loop
//   v1  uint4 一次读 8 个 bf16，拆成 4 个 __nv_bfloat162 计算，写回也是 uint4
//       要求 D % 8 == 0：否则每行 up 那一半的起点不是 16 字节对齐
//   v2  每个线程处理多个 uint4，增加在途的访存请求；再试 exp2f(-g * log2(e)) 替代 expf
//       （评测不开 --use_fast_math；访存瓶颈下 exp 的写法影响很小，以实测为准）
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

constexpr int BLOCK = 256;

__global__ void swiglu_v0(const __nv_bfloat16 *x, __nv_bfloat16 *out, int M, int D)
{
}

// ---------------- host 端发射：按版本分发 ----------------
void launch_swiglu(const __nv_bfloat16 *x, __nv_bfloat16 *out, int M, int D, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    // V0 实现完成后启用发射分支。
    // case 0:
    // {
    //     swiglu_v0<<<grid, BLOCK, 0, stream>>>(x, out, M, D);
    //     break;
    // }
    default:
        TORCH_CHECK(false, "swiglu version ", version, " not implemented yet");
    }
}
