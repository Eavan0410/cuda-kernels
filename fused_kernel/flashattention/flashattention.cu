#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cuda_runtime.h>

static void check_cuda(cudaError_t status, const char *expression)
{
    if (status != cudaSuccess)
    {
        std::fprintf(stderr, "%s: %s\n", expression, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) check_cuda((call), #call)

constexpr int TILE = 64;

// One block per query. If the running max changes, rescale the old output before adding the new tile.
__global__ void attn_tiled(int N, int d, double scale,
                           const double *Q, const double *K, const double *V, double *O)
{
    extern __shared__ double smem[];
    double *q_sh = smem;
    double *acc_sh = smem + d;
    double *s_sh = smem + 2 * d;

    __shared__ double m_sh;
    __shared__ double l_sh;
    __shared__ double alpha_sh;

    int tid = threadIdx.x;
    int i = blockIdx.x;

    for (int t = tid; t < d; t += blockDim.x)
    {
        q_sh[t] = Q[i * d + t];
        acc_sh[t] = 0.0;
        if (t == 0)
        {
            m_sh = -INFINITY;
            l_sh = 0.0;
        }
    }
    __syncthreads();
    for (int j = 0; j < N; j = j + TILE)
    {
        int tile_size = (N - j < TILE) ? N - j : TILE;
        if (tid < tile_size)
        {
            int keyid = j + tid;
            double dot = 0.0;
            for (int t = 0; t < d; t = t + 1)
            {
                dot = dot + q_sh[t] * K[keyid * d + t];
            }
            s_sh[tid] = scale * dot;
        }
        else
        {
            s_sh[tid] = -INFINITY;
        }
        __syncthreads();
        if (tid == 0)
        {
            double m_tile = -INFINITY;
            for (int t = 0; t < tile_size; ++t)
            {
                if (s_sh[t] > m_tile)
                    m_tile = s_sh[t];
            }
            double m_new = fmax(m_tile, m_sh);
            alpha_sh = exp(m_sh - m_new);
            m_sh = m_new;
        }
        __syncthreads();
        if (tid < tile_size)
        {
            s_sh[tid] = exp(s_sh[tid] - m_sh);
        }
        else
        {
            s_sh[tid] = 0.0;
        }

        __syncthreads();
        if (tid == 0)
        {
            double l_tile = 0.0;
            for (int t = 0; t < tile_size; ++t)
            {
                l_tile = s_sh[t] + l_tile;
            }
            l_sh = l_sh * alpha_sh + l_tile;
        }
        __syncthreads();
        for (int t = tid; t < d; t = t + blockDim.x)
        {
            double val = acc_sh[t] * alpha_sh;
            for (int r = 0; r < tile_size; ++r)
            {
                val = val + s_sh[r] * V[(j + r) * d + t];
            }
            acc_sh[t] = val;
        }
        __syncthreads();
    }
    for (int t = tid; t < d; t = t + blockDim.x)
    {
        O[i * d + t] = acc_sh[t] / l_sh;
    }
}

static std::vector<double> attention_reference(int n, int d, double scale,
                                               const std::vector<double> &q,
                                               const std::vector<double> &k,
                                               const std::vector<double> &v)
{
    std::vector<double> output(q.size(), 0.0);
    std::vector<double> scores(n);

    for (int row = 0; row < n; ++row)
    {
        double row_max = -INFINITY;
        for (int col = 0; col < n; ++col)
        {
            double dot = 0.0;
            for (int t = 0; t < d; ++t)
                dot += q[row * d + t] * k[col * d + t];
            scores[col] = scale * dot;
            row_max = std::fmax(row_max, scores[col]);
        }

        double denominator = 0.0;
        for (int col = 0; col < n; ++col)
        {
            const double weight = std::exp(scores[col] - row_max);
            denominator += weight;
            for (int t = 0; t < d; ++t)
                output[row * d + t] += weight * v[col * d + t];
        }
        for (int t = 0; t < d; ++t)
            output[row * d + t] /= denominator;
    }
    return output;
}

int main()
{
    constexpr int n = 513;  // Use a partial last tile to check the boundary.
    constexpr int d = 64;
    constexpr int repeats = 20;
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    const size_t bytes = size_t(n) * d * sizeof(double);
    const size_t shared_bytes = (2 * d + TILE) * sizeof(double);

    std::vector<double> q(n * d), k(n * d), v(n * d), output(n * d);
    std::mt19937 rng(0);
    std::uniform_real_distribution<double> values(-1.0, 1.0);
    for (size_t i = 0; i < q.size(); ++i)
    {
        q[i] = values(rng);
        k[i] = values(rng);
        v[i] = values(rng);
    }
    const auto expected = attention_reference(n, d, scale, q, k, v);

    double *dq, *dk, *dv, *dout;
    CUDA_CHECK(cudaMalloc(&dq, bytes));
    CUDA_CHECK(cudaMalloc(&dk, bytes));
    CUDA_CHECK(cudaMalloc(&dv, bytes));
    CUDA_CHECK(cudaMalloc(&dout, bytes));
    CUDA_CHECK(cudaMemcpy(dq, q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, k.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, v.data(), bytes, cudaMemcpyHostToDevice));

    attn_tiled<<<n, TILE, shared_bytes>>>(n, d, scale, dq, dk, dv, dout);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i)
        attn_tiled<<<n, TILE, shared_bytes>>>(n, d, scale, dq, dk, dv, dout);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaMemcpy(output.data(), dout, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dq));
    CUDA_CHECK(cudaFree(dk));
    CUDA_CHECK(cudaFree(dv));
    CUDA_CHECK(cudaFree(dout));

    double max_abs_error = 0.0;
    for (size_t i = 0; i < output.size(); ++i)
    {
        if (!std::isfinite(output[i]))
        {
            std::fprintf(stderr, "FAIL: non-finite output at %zu\n", i);
            return EXIT_FAILURE;
        }
        max_abs_error = std::fmax(max_abs_error, std::abs(output[i] - expected[i]));
    }
    const bool correct = max_abs_error <= 1e-10;
    std::printf("N=%d d=%d avg_time=%.3f ms max_abs_error=%.3g %s\n",
                n, d, ms / repeats, max_abs_error, correct ? "PASS" : "FAIL");
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
