// 对任意正整数 n，将 n 个元素的和写入 *out。
// *out 在调用前初始化为 0，各 block 通过 atomicAdd 合并结果。
//
// 迭代路线
//   V0  每个线程处理一个元素，经 shared memory 树形归约后，每个 block 用 atomicAdd 合并部分和。
//   V1  用 warp shuffle 替换最后 32 个数的 shared memory 归约。
//   V2  固定 block 数，用 grid-stride loop 让每个线程先在寄存器里累加多个元素。
//   V3  用 float4 一次读取四个元素，单独处理 n % 4 个尾部元素。

#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"
#include <cmath>
#include <algorithm>

constexpr int BLOCK = 256;

__global__ void reduce_sum_v0(const float *x, float *out, int n)
{
    __shared__ float sh_sum_x[BLOCK];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    if (idx < n)
    {
        sh_sum_x[tid] = x[idx];
    }
    else
    {
        sh_sum_x[tid] = 0.0;
    }

    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            sh_sum_x[tid] += sh_sum_x[tid + stride];
        }

        __syncthreads();
    }
    if (tid == 0)
    {
        atomicAdd(out, sh_sum_x[0]);
    }
}

__global__ void reduce_sum_v1(const float *x, float *out, int n)
{
    __shared__ float sh_sum_x[BLOCK];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    if (idx < n)
    {
        sh_sum_x[tid] = x[idx];
    }
    else
    {
        sh_sum_x[tid] = 0.0;
    }

    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
        {
            sh_sum_x[tid] += sh_sum_x[tid + stride];
        }

        __syncthreads();
    }
    if (tid < 32)
    {
        float val = sh_sum_x[tid];

        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }

        if (tid == 0)
        {
            atomicAdd(out, val);
        }
    }
}

__global__ void reduce_sum_v2(const float *x, float *out, int n)
{
    __shared__ float sh_sum_x[BLOCK];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    float value = 0.0;
    for (int t = idx; t < n; t = t + blockDim.x * gridDim.x)
    {
        value += x[t];
    }
    sh_sum_x[tid] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
        {
            sh_sum_x[tid] += sh_sum_x[tid + stride];
        }

        __syncthreads();
    }
    if (tid < 32)
    {
        float val = sh_sum_x[tid];

        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }

        if (tid == 0)
        {
            atomicAdd(out, val);
        }
    }
}

__global__ void reduce_sum_v3(const float *x, float *out, int n)
{
    __shared__ float sh_sum_x[BLOCK];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    float4 value;
    float local_sum = 0.0;
    for (int t = idx; t < n / 4; t = t + blockDim.x * gridDim.x)
    {
        value = reinterpret_cast<const float4 *>(x)[t];
        local_sum = local_sum + value.x + value.y + value.z + value.w;
    }
    int tail_start = (n / 4) * 4;
    int tail_count = n % 4;
    if (idx < tail_count)
    {
        local_sum += x[tail_start + idx];
    }
    sh_sum_x[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1)
    {
        if (tid < stride)
        {
            sh_sum_x[tid] += sh_sum_x[tid + stride];
        }

        __syncthreads();
    }
    if (tid < 32)
    {
        float val = sh_sum_x[tid];

        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }

        if (tid == 0)
        {
            atomicAdd(out, val);
        }
    }
}

void launch_reduce_sum(const float *x, float *out, int n, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
    {
        const int threads = BLOCK;
        const int blocks = (n + threads - 1) / threads;
        reduce_sum_v0<<<blocks, threads, 0, stream>>>(x, out, n);
        break;
    }
    case 1:
    {
        const int threads = BLOCK;
        const int blocks = (n + threads - 1) / threads;
        reduce_sum_v1<<<blocks, threads, 0, stream>>>(x, out, n);
        break;
    }
    case 2:
    {
        const int threads = BLOCK;
        const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int sm_threads = at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor;
        const int blocks = std::min(num_sms * sm_threads / threads, (n + threads - 1) / threads);
        reduce_sum_v2<<<blocks, threads, 0, stream>>>(x, out, n);
        break;
    }
    case 3:
    {
        const int threads = BLOCK;
        const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int sm_threads = at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor;
        const int blocks = std::min(num_sms * sm_threads / threads, (n + threads - 1) / threads);
        reduce_sum_v3<<<blocks, threads, 0, stream>>>(x, out, n);
        break;
    }
    default:
        TORCH_CHECK(false, "reduce_sum version ", version, " not implemented yet");
    }
}
