// 对任意正整数 n，将 n 个元素的最大值写入 *out。
// *out 在调用前初始化为 -inf，各 block 通过 atomicMaxFloat 合并结果。
//
// 迭代路线
//   V0  每个线程处理一个元素，经 shared memory 树形归约后，每个 block 用 atomicMaxFloat 合并局部最大值。
//   V1  用 warp shuffle 替换最后 32 个数的 shared memory 归约。
//   V2  固定 block 数，用 grid-stride loop 让每个线程先在寄存器里求多个元素的局部最大值。
//   V3  用 float4 一次读取四个元素，单独处理 n % 4 个尾部元素。
//   跨 block 的浮点最大值通过 atomicCAS 实现。

#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"
#include <cmath>
#include <algorithm>

constexpr int BLOCK = 256;

__device__ float atomicMaxFloat(float *addr, float val)
{
    int *addr_i = (int *)addr;
    int old = *addr_i;
    int assumed;
    do
    {
        assumed = old;
        if (__int_as_float(assumed) >= val)
            break;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

__global__ void reduce_max_v0(const float *x, float *out, int n)
{
    __shared__ float sh_max_x[BLOCK];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    if (idx < n)
    {
        sh_max_x[tid] = x[idx];
    }
    else
    {
        sh_max_x[tid] = -INFINITY;
    }

    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            if (sh_max_x[tid] < sh_max_x[tid + stride])
            {
                sh_max_x[tid] = sh_max_x[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        atomicMaxFloat(out, sh_max_x[0]);
    }
}

__global__ void reduce_max_v1(const float *x, float *out, int n)
{
    __shared__ float sh_max_x[BLOCK];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    if (idx < n)
    {
        sh_max_x[tid] = x[idx];
    }
    else
    {
        sh_max_x[tid] = -INFINITY;
    }

    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
        {
            if (sh_max_x[tid] < sh_max_x[tid + stride])
            {
                sh_max_x[tid] = sh_max_x[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid < 32)
    {
        float val = sh_max_x[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
        }
        if (tid == 0)
        {
            atomicMaxFloat(out, val);
        }
    }
}

__global__ void reduce_max_v2(const float *x, float *out, int n)
{
    __shared__ float sh_max_x[BLOCK];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    float t_max = -INFINITY;
    for (int t = idx; t < n; t = t + blockDim.x * gridDim.x)
    {
        t_max = fmaxf(t_max, x[t]);
    }
    sh_max_x[tid] = t_max;

    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
        {
            if (sh_max_x[tid] < sh_max_x[tid + stride])
            {
                sh_max_x[tid] = sh_max_x[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid < 32)
    {
        float val = sh_max_x[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
        }
        if (tid == 0)
        {
            atomicMaxFloat(out, val);
        }
    }
}

__global__ void reduce_max_v3(const float *x, float *out, int n)
{
    __shared__ float sh_max_x[BLOCK];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    float t_max = -INFINITY;
    float4 val;
    for (int t = idx; t < n / 4; t = t + blockDim.x * gridDim.x)
    {
        val = reinterpret_cast<const float4 *>(x)[t];
        t_max = fmaxf(t_max, fmaxf(fmaxf(fmaxf(val.x, val.y), val.z), val.w));
    }
    int tail_start = (n / 4) * 4;
    int tail_count = n % 4;
    if (idx < tail_count)
    {
        t_max = fmaxf(t_max, x[tail_start + idx]);
    }
    sh_max_x[tid] = t_max;

    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
        {
            if (sh_max_x[tid] < sh_max_x[tid + stride])
            {
                sh_max_x[tid] = sh_max_x[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid < 32)
    {
        float val = sh_max_x[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
        }
        if (tid == 0)
        {
            atomicMaxFloat(out, val);
        }
    }
}

void launch_reduce_max(const float *x, float *out, int n, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
    {
        const int threads = BLOCK;
        const int blocks = (n + threads - 1) / threads;
        reduce_max_v0<<<blocks, threads, 0, stream>>>(x, out, n);
        break;
    }
    case 1:
    {
        const int threads = BLOCK;
        const int blocks = (n + threads - 1) / threads;
        reduce_max_v1<<<blocks, threads, 0, stream>>>(x, out, n);
        break;
    }
    case 2:
    {
        const int threads = BLOCK;
        const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int sm_threads = at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor;
        const int blocks = std::min(num_sms * sm_threads / threads, (n + threads - 1) / threads);
        reduce_max_v2<<<blocks, threads, 0, stream>>>(x, out, n);
        break;
    }
    case 3:
    {
        const int threads = BLOCK;
        const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int sm_threads = at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor;
        const int blocks = std::min(num_sms * sm_threads / threads, (n + threads - 1) / threads);
        reduce_max_v3<<<blocks, threads, 0, stream>>>(x, out, n);
        break;
    }
    default:
        TORCH_CHECK(false, "reduce_max version ", version, " not implemented yet");
    }
}
