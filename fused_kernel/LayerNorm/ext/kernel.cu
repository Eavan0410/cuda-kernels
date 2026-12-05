// LayerNorm 前向
//
// 语义（和 test_layernorm.py 的参考实现、torch.nn.functional.layer_norm 一致）：
//   x, out: [M, N] 行优先连续；weight, bias: [N]。每一行独立：
//     mean_i = (1/N) Σ_j x[i][j]
//     var_i  = (1/N) Σ_j (x[i][j] - mean_i)^2          ← 有偏方差：除以 N，不是 N-1
//     out[i][j] = (x[i][j] - mean_i) * rsqrt(var_i + eps) * weight[j] + bias[j]
//
// 建议迭代路线：
//   v0  一个 block 一行，shared memory 树形归约，两遍：先求 mean，再求 var，最后写回
//   v1  warp shuffle 归约
//   v2  一个 warp 一行，float4 读取；以行首元素 K 为平移量单遍统计 Σ(x-K) 和 Σ(x-K)²（全程 fp32），标量写回
//   v3  一行缓存在寄存器里只读一次显存；Welford 单遍求 mean/var
//   直接用 E[x^2] - E[x]^2 在 x 均值很大时会"大数相减"丢精度：v2 先减去平移量 K 再累加，v3 用 Welford
//   （不用 double：L4 的 FP64 吞吐只有 FP32 的约 1/64）
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"
#include <cstdint>

__global__ void layernorm_kernel_v0(const float *x, const float *weight, const float *bias,
                                    float *out, int M, int N, float eps)
{
    int tid = threadIdx.x;
    __shared__ float t_sum[256];
    __shared__ float mean_i;
    __shared__ float t_var[256];
    __shared__ float var_i;
    float sum = 0.0f;
    if (blockIdx.x >= M)
        return;
    for (int t = tid; t < N; t = t + blockDim.x)
    {
        sum += x[blockIdx.x * N + t];
    }
    t_sum[tid] = sum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1)
    {
        if (tid < offset)
        {
            t_sum[tid] += t_sum[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0)
        mean_i = t_sum[tid] / N;
    __syncthreads();

    float var = 0.0f;
    for (int t = tid; t < N; t = t + blockDim.x)
    {
        const float d = x[blockIdx.x * N + t] - mean_i;
        var += d * d;
    }
    t_var[tid] = var;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1)
    {
        if (tid < offset)
            t_var[tid] += t_var[tid + offset];
        __syncthreads();
    }
    if (tid == 0)
        var_i = t_var[tid] / N;
    __syncthreads();

    const float mean = mean_i;
    const float scale = rsqrtf(var_i + eps);
    for (int t = tid; t < N; t = t + blockDim.x)
    {
        out[blockIdx.x * N + t] = (x[blockIdx.x * N + t] - mean) * scale * weight[t] + bias[t];
    }
}

__global__ void layernorm_kernel_v1(const float *x, const float *weight, const float *bias,
                                    float *out, int M, int N, float eps)
{
    int tid = threadIdx.x;
    __shared__ float t_sum[256];
    __shared__ float mean_i;
    __shared__ float t_var[256];
    __shared__ float var_i;
    float sum = 0.0f;
    if (blockIdx.x >= M)
        return;
    for (int t = tid; t < N; t = t + blockDim.x)
    {
        sum += x[blockIdx.x * N + t];
    }
    t_sum[tid] = sum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1)
    {
        if (tid < offset)
        {
            t_sum[tid] += t_sum[tid + offset];
        }
        __syncthreads();
    }
    if (tid < 32)
    {
        float val = t_sum[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
        if (tid == 0)
            mean_i = val / N;
    }
    __syncthreads();

    float var = 0.0f;
    for (int t = tid; t < N; t = t + blockDim.x)
    {
        const float d = x[blockIdx.x * N + t] - mean_i;
        var += d * d;
    }
    t_var[tid] = var;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1)
    {
        if (tid < offset)
            t_var[tid] += t_var[tid + offset];
        __syncthreads();
    }
    if (tid < 32)
    {
        float val = t_var[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }

        if (tid == 0)
            var_i = val / N;
    }
    __syncthreads();

    const float mean = mean_i;
    const float scale = rsqrtf(var_i + eps);
    for (int t = tid; t < N; t = t + blockDim.x)
    {
        out[blockIdx.x * N + t] = (x[blockIdx.x * N + t] - mean) * scale * weight[t] + bias[t];
    }
}

__global__ void layernorm_kernel_v2(const float *x, const float *weight, const float *bias,
                                    float *out, int M, int N, float eps)
{
    int tid = threadIdx.x;
    int warpid = (blockDim.x * blockIdx.x + tid) / 32;
    int laneid = tid % 32;

    if (warpid >= M)
        return;

    const float *row = x + warpid * N;
    const float K = row[0]; // 平移量：整行共用同一个 K，Σ(x-K) 不会出现大数相减
    float sum = 0.0f;       // Σ(x-K)
    float sum_sqr = 0.0f;   // Σ(x-K)²

    if (reinterpret_cast<std::uintptr_t>(row) % 16 == 0)
    {
        for (int t = laneid * 4; t + 3 < N; t = t + 4 * 32)
        {
            const float4 val = *reinterpret_cast<const float4 *>(row + t);
            const float a = val.x - K, b = val.y - K, c = val.z - K, d = val.w - K;
            sum += a + b + c + d;
            sum_sqr += a * a + b * b + c * c + d * d;
        }

        int count = N % 4;
        int tail_start = N - count;
        if (laneid < count)
        {
            const float d = row[tail_start + laneid] - K;
            sum += d;
            sum_sqr += d * d;
        }
    }
    else
    {
        for (int t = laneid; t < N; t += 32)
        {
            const float d = row[t] - K;
            sum += d;
            sum_sqr += d * d;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
        sum_sqr += __shfl_down_sync(0xFFFFFFFF, sum_sqr, offset);
    }

    float mean = 0.0f;
    float scale = 0.0f;
    if (laneid == 0)
    {
        const float mean_shift = sum / N;                          // E[x-K]
        const float var = fmaxf(sum_sqr / N - mean_shift * mean_shift, 0.0f); // Var[x-K] = Var[x]
        mean = K + mean_shift;
        scale = rsqrtf(var + eps);
    }
    mean = __shfl_sync(0xFFFFFFFF, mean, 0);
    scale = __shfl_sync(0xFFFFFFFF, scale, 0);

    for (int t = laneid; t < N; t = t + 32)
    {
        out[warpid * N + t] = (row[t] - mean) * scale * weight[t] + bias[t];
    }
}

static __device__ __forceinline__ void welford(float value, int count, float &mean, float &m2)
{
    const float delta = value - mean;
    mean += delta / count;
    m2 += delta * (value - mean);
}

__global__ void layernorm_kernel_v3(const float *x, const float *weight, const float *bias,
                                    float *out, int M, int N, float eps)
{
    int tid = threadIdx.x;
    int warpid = (blockDim.x * blockIdx.x + tid) / 32;
    int laneid = tid % 32;

    if (warpid >= M)
        return;

    const float *row = x + warpid * N;
    const int t = laneid * 4;
    const float4 val = *reinterpret_cast<const float4 *>(row + t);

    float mean = val.x;
    float m2 = 0.0f;
    welford(val.y, 2, mean, m2);
    welford(val.z, 3, mean, m2);
    welford(val.w, 4, mean, m2);

    int count = 4; // numbers in lane0
    for (int offset = 16; offset > 0; offset >>= 1, count *= 2)
    {
        const float other_mean = __shfl_down_sync(0xFFFFFFFF, mean, offset);
        const float other_m2 = __shfl_down_sync(0xFFFFFFFF, m2, offset);
        if (laneid < offset)
        {
            const float delta = other_mean - mean;
            mean += delta * 0.5f; // a+b/2 =a+（b-a)/2
            m2 += other_m2 + delta * delta * (0.5f * count);
        }
    }

    float scale = 0.0f;
    if (laneid == 0)
        scale = rsqrtf(m2 / N + eps);
    mean = __shfl_sync(0xFFFFFFFF, mean, 0);
    scale = __shfl_sync(0xFFFFFFFF, scale, 0);

    float4 output;
    output.x = (val.x - mean) * scale * weight[t] + bias[t];
    output.y = (val.y - mean) * scale * weight[t + 1] + bias[t + 1];
    output.z = (val.z - mean) * scale * weight[t + 2] + bias[t + 2];
    output.w = (val.w - mean) * scale * weight[t + 3] + bias[t + 3];
    *reinterpret_cast<float4 *>(out + warpid * N + t) = output;
}
// ---------------- host 端发射 ----------------
void launch_layernorm(const float *x, const float *weight, const float *bias, float *out,
                      int M, int N, float eps, int version)
{
    const int threads = 256;
    const dim3 grid(M);
    const auto stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
        layernorm_kernel_v0<<<grid, threads, 0, stream>>>(x, weight, bias, out, M, N, eps);
        break;
    case 1:
        layernorm_kernel_v1<<<grid, threads, 0, stream>>>(x, weight, bias, out, M, N, eps);
        break;
    case 2:
        layernorm_kernel_v2<<<(M + 7) / 8, threads, 0, stream>>>(x, weight, bias, out, M, N, eps);
        break;
    case 3:
        if ((N == 128) && (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
            (reinterpret_cast<std::uintptr_t>(out) % 16 == 0))
            layernorm_kernel_v3<<<(M + 7) / 8, threads, 0, stream>>>(x, weight, bias, out, M, N, eps);
        else
        {
            layernorm_kernel_v2<<<(M + 7) / 8, threads, 0, stream>>>(x, weight, bias, out, M, N, eps);
        }
        break;
    default:
        TORCH_CHECK(false, "LayerNorm version ", version, " is not implemented");
    }
}
