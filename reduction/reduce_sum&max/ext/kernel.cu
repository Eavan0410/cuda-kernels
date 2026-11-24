// 语义（和 test_reduce.py 的参考实现一致）：
//   reduce_sum: *out = x[0] + x[1] + ... + x[n-1]
//   reduce_max: *out = max(x[0], ..., x[n-1])
//   n 是任意正整数
//   *out 在调用前已初始化：sum 为 0，max 为 -inf
//
// 迭代路线：
//   v0  每个 block shared memory 树形归约 → 每个 block 一个部分和 → atomicAdd 到 *out
//   v1  warp shuffle 替换最后 32 个数的树形归约
//   v2  grid-stride：固定 block 数，每个线程先串行累加多个元素
//   v3  float4 向量化读取（注意 n 不是 4 的倍数时的尾部）
//   max 的坑：CUDA 没有 float 版 atomicMax，要用atomicCAS构造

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

// host launch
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
