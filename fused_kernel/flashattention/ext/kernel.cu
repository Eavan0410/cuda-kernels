// FlashAttention 前向（fp32）：O = softmax(scale · Q Kᵀ [+ causal mask]) V
//   Q, K, V, O: [B, H, S, D] 行优先连续；(b, h) 这个头从 X + (b * H + h) * S * D 开始
//
// 版本：
//   v0  移植自 HW3 Part C2 attn_tiled（FP64 → FP32，加上 B、H 两个维度）
//       每个 block 负责一个头里的一个 query 行，K/V 按 64 一块流式读入，online softmax。
//       只支持非 causal；causal 会报 "unsupported"，测试记为 SKIP。
//   v1  （之后）每个 block 负责 BR 个 query，K/V tile 读进 shared memory 后被这 BR 行复用；支持 causal
// HW3 原代码：HPML 仓库 HW Answer/HW3/HPML_HW3_starter/src/partc/c2_tiled.cu
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include "kernel.h"

// ======================= v0 =======================
constexpr int V0_TILE = 64;   // 一块 K/V 的行数，也是 block 的线程数

__global__ void flash_attn_v0(const float *Q, const float *K, const float *V, float *O,
                              int S, int D, float scale)
{
    extern __shared__ float smem[];
    float *q_sh = smem;            // 本 query 行：D 个
    float *acc_sh = smem + D;      // 输出累加：D 个
    float *s_sh = smem + 2 * D;    // 当前 tile 的分数：V0_TILE 个

    __shared__ float m_sh;         // 目前为止的最大分数
    __shared__ float l_sh;         // 目前为止的 softmax 分母
    __shared__ float alpha_sh;     // 本 tile 的重缩放因子 exp(m_old - m_new)

    const int tid = threadIdx.x;
    const int i = blockIdx.x;                       // query 行号
    const size_t head = blockIdx.y;                 // b * H + h
    const float *Qh = Q + head * S * D;
    const float *Kh = K + head * S * D;
    const float *Vh = V + head * S * D;
    float *Oh = O + head * S * D;

    for (int t = tid; t < D; t += blockDim.x)
    {
        q_sh[t] = Qh[i * D + t];
        acc_sh[t] = 0.0f;
        if (t == 0)
        {
            m_sh = -INFINITY;
            l_sh = 0.0f;
        }
    }
    __syncthreads();

    for (int j = 0; j < S; j += V0_TILE)
    {
        const int tile_size = min(V0_TILE, S - j);

        // 1. 每个线程算一个 key 的分数
        if (tid < tile_size)
        {
            const int keyid = j + tid;
            float dot = 0.0f;
            for (int t = 0; t < D; ++t)
                dot += q_sh[t] * Kh[keyid * D + t];
            s_sh[tid] = scale * dot;
        }
        else
        {
            s_sh[tid] = -INFINITY;
        }
        __syncthreads();

        // 2. 线程 0：tile 最大值 → 更新 m，算 alpha
        if (tid == 0)
        {
            float m_tile = -INFINITY;
            for (int t = 0; t < tile_size; ++t)
                m_tile = fmaxf(m_tile, s_sh[t]);
            const float m_new = fmaxf(m_tile, m_sh);
            alpha_sh = expf(m_sh - m_new);
            m_sh = m_new;
        }
        __syncthreads();

        // 3. 分数 → exp(s - m)
        s_sh[tid] = (tid < tile_size) ? expf(s_sh[tid] - m_sh) : 0.0f;
        __syncthreads();

        // 4. 线程 0：更新分母 l = alpha * l + Σp
        if (tid == 0)
        {
            float l_tile = 0.0f;
            for (int t = 0; t < tile_size; ++t)
                l_tile += s_sh[t];
            l_sh = l_sh * alpha_sh + l_tile;
        }
        __syncthreads();

        // 5. 每个线程负责输出的若干列：acc = alpha * acc + Σ p_r * V[r]
        for (int t = tid; t < D; t += blockDim.x)
        {
            float val = acc_sh[t] * alpha_sh;
            for (int r = 0; r < tile_size; ++r)
                val += s_sh[r] * Vh[(j + r) * D + t];
            acc_sh[t] = val;
        }
        __syncthreads();
    }

    for (int t = tid; t < D; t += blockDim.x)
        Oh[i * D + t] = acc_sh[t] / l_sh;
}

// ---------------- host 端发射：按版本分发 ----------------
void launch_flash_attn_fwd(const float *Q, const float *K, const float *V, float *O,
                           int B, int H, int S, int D, float scale, bool causal, int version)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
    {
        TORCH_CHECK(!causal, "unsupported: v0 does not implement causal masking");
        const dim3 grid(S, B * H);
        const dim3 threads(V0_TILE);
        const size_t smem_bytes = (size_t)(2 * D + V0_TILE) * sizeof(float);
        flash_attn_v0<<<grid, threads, smem_bytes, stream>>>(Q, K, V, O, S, D, scale);
        break;
    }
    // case 1: { ...; break; }
    default:
        TORCH_CHECK(false, "flash_attn version ", version, " not implemented yet");
    }
}
