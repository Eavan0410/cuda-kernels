// Vector Add：c[i] = a[i] + b[i]（fp32）
//   v0  一个线程一个元素
//   v1  float4 向量化，一次读写 4 个数；n % 4 的尾部单独处理
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include <algorithm>
#include "kernel.h"

constexpr int BLOCK = 256;

__global__ void vec_add_v0(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        c[i] = a[i] + b[i];
    }
}

__global__ void vec_add_v1(const float *a, const float *b, float *c, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float4 value_a, value_b, value_c;
    if (idx < n / 4)
    {
        value_a = reinterpret_cast<const float4 *>(a)[idx];
        value_b = reinterpret_cast<const float4 *>(b)[idx];
        value_c.x = value_a.x + value_b.x;
        value_c.y = value_a.y + value_b.y;
        value_c.z = value_a.z + value_b.z;
        value_c.w = value_a.w + value_b.w;
        reinterpret_cast<float4 *>(c)[idx] = value_c;
    }
    int tail_start = (n / 4) * 4;
    int tail_count = n % 4;
    if (idx < tail_count)
    {
        c[tail_start + idx] = a[tail_start + idx] + b[tail_start + idx];
    }
}

// ---------------- host 端发射：按版本分发 ----------------
void launch_vec_add(const float *a, const float *b, float *c, int n, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
    {
        const int threads = BLOCK;
        const int blocks = (n + threads - 1) / threads;
        vec_add_v0<<<blocks, threads, 0, stream>>>(a, b, c, n);
        break;
    }
    case 1:
    {
        const int threads = BLOCK;
        const int blocks = std::max((n / 4 + threads - 1) / threads, 1);
        vec_add_v1<<<blocks, threads, 0, stream>>>(a, b, c, n);
        break;
    }
    default:
        TORCH_CHECK(false, "vec_add version ", version, " not implemented yet");
    }
}
