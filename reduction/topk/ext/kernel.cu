// 每个 CTA 处理一行 FP32 分数，输出 k 个升序索引；同分时优先保留较小索引。
//
// 迭代路线
//   V0        把分数映射为保序整数键，逐位计数确定精确阈值，再用 block scan 写回。
//   V1        用高 8 位的 256 桶直方图定位阈值桶，扫描原行细化桶内的低 24 位。
//   V2        将阈值桶里的键压缩到共享内存，在桶内精确细化；超出容量时回退到 V1。

#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include "kernel.h"

namespace
{
    constexpr int kThreads = 256;
    constexpr int kBucketBits = 8;
    static_assert(kThreads == (1 << kBucketBits), "histogram requires one thread per bucket");
    constexpr int kLowBits = 32 - kBucketBits;
    constexpr int kCandidateCapacity = 2048;
    using Reduce = cub::BlockReduce<int, kThreads>;
    using Scan = cub::BlockScan<int, kThreads>;

    __device__ unsigned ordered_key(float value)
    {
        if (isnan(value))
            return 0; // NaNs rank below all numeric values.
        if (value == 0.0f)
            return 0x80000000u; // Canonicalize signed zeros.
        const unsigned bits = __float_as_uint(value);
        return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    }

    __device__ int block_sum(int count, Reduce::TempStorage &temp, int &broadcast)
    {
        const int sum = Reduce(temp).Sum(count);
        if (threadIdx.x == 0)
            broadcast = sum;
        __syncthreads();
        const int result = broadcast;
        __syncthreads();
        return result;
    }

    template <bool RefineBucket>
    __device__ __forceinline__ unsigned find_cutoff(const float *row, int cols, int rank,
                                                    unsigned cutoff, Reduce::TempStorage &temp,
                                                    int &broadcast)
    {
        const int lane = threadIdx.x;
        const unsigned prefix = cutoff >> kLowBits;
        for (int bit = RefineBucket ? kLowBits - 1 : 31; bit >= 0; --bit)
        {
            const unsigned candidate = cutoff | (1u << bit);
            int count = 0;
            for (int i = lane; i < cols; i += kThreads)
            {
                const unsigned key = ordered_key(row[i]);
                count += key >= candidate && (!RefineBucket || (key >> kLowBits) == prefix);
            }
            if (block_sum(count, temp, broadcast) >= rank)
                cutoff = candidate;
        }
        return cutoff;
    }

    __device__ int count_above(const float *row, int cols, unsigned cutoff,
                               Reduce::TempStorage &temp, int &broadcast)
    {
        int greater = 0;
        for (int i = threadIdx.x; i < cols; i += kThreads)
            greater += ordered_key(row[i]) > cutoff;
        return block_sum(greater, temp, broadcast);
    }

    __device__ void write_selected(const float *row, int *out, int cols, unsigned cutoff,
                                   int ties_left, Scan::TempStorage &scan_temp)
    {
        const int lane = threadIdx.x;
        int written = 0;
        for (int start = 0; start < cols; start += kThreads)
        {
            const int i = start + lane;
            const unsigned key = i < cols ? ordered_key(row[i]) : 0;
            const int tied = i < cols && key == cutoff;
            int tie_rank, tied_total;
            Scan(scan_temp).ExclusiveSum(tied, tie_rank, tied_total);
            __syncthreads();
            const int take = i < cols && (key > cutoff || (tied && tie_rank < ties_left));
            int slot, selected;
            Scan(scan_temp).ExclusiveSum(take, slot, selected);
            if (take)
                out[written + slot] = i;
            __syncthreads();
            ties_left -= min(tied_total, ties_left);
            written += selected;
        }
    }

    // V0: search the complete radix key.
    __global__ void topk_v0_kernel(const float *scores, int *indices, int cols, int k)
    {
        const float *row = scores + static_cast<size_t>(blockIdx.x) * cols;
        int *out = indices + static_cast<size_t>(blockIdx.x) * k;
        if (k == cols)
        {
            for (int i = threadIdx.x; i < cols; i += kThreads)
                out[i] = i;
            return;
        }
        __shared__ Reduce::TempStorage reduce_temp;
        __shared__ Scan::TempStorage scan_temp;
        __shared__ int broadcast;
        const unsigned cutoff = find_cutoff<false>(row, cols, k, 0, reduce_temp, broadcast);
        const int ties_left = k - count_above(row, cols, cutoff, reduce_temp, broadcast);
        write_selected(row, out, cols, cutoff, ties_left, scan_temp);
    }

    struct CutoffBucket
    {
        unsigned id;
        int rank;
        int count;
    };

    __device__ CutoffBucket histogram_cutoff(const float *row, int cols, int k, int *hist,
                                             Scan::TempStorage &scan_temp, unsigned &cutoff_bucket,
                                             int &broadcast)
    {
        const int lane = threadIdx.x;
        hist[lane] = 0;
        __syncthreads();
        for (int i = lane; i < cols; i += kThreads)
            atomicAdd(&hist[ordered_key(row[i]) >> kLowBits], 1);
        __syncthreads();

        const unsigned bucket = (1 << kBucketBits) - 1 - lane;
        const int count = hist[bucket];
        int above;
        Scan(scan_temp).ExclusiveSum(count, above);
        if (above < k && k - above <= count)
        {
            cutoff_bucket = bucket;
            broadcast = k - above;
        }
        __syncthreads();
        const CutoffBucket result{cutoff_bucket, broadcast, hist[cutoff_bucket]};
        __syncthreads();
        return result;
    }

    // V1: find the high byte by histogram, then search within the cutoff bucket.
    __global__ void topk_v1_kernel(const float *scores, int *indices, int cols, int k)
    {
        const float *row = scores + static_cast<size_t>(blockIdx.x) * cols;
        int *out = indices + static_cast<size_t>(blockIdx.x) * k;
        if (k == cols)
        {
            for (int i = threadIdx.x; i < cols; i += kThreads)
                out[i] = i;
            return;
        }
        __shared__ Reduce::TempStorage reduce_temp;
        __shared__ Scan::TempStorage scan_temp;
        __shared__ int broadcast;
        __shared__ int hist[1 << kBucketBits];
        __shared__ unsigned cutoff_bucket;

        const CutoffBucket bucket = histogram_cutoff(row, cols, k, hist, scan_temp, cutoff_bucket, broadcast);
        const unsigned cutoff = find_cutoff<true>(row, cols, bucket.rank, bucket.id << kLowBits,
                                                  reduce_temp, broadcast);
        const int ties_left = k - count_above(row, cols, cutoff, reduce_temp, broadcast);
        write_selected(row, out, cols, cutoff, ties_left, scan_temp);
    }

    // V2: read scores for the histogram, compaction, and final index output.
    __global__ void topk_v2_kernel(const float *scores, int *indices, int cols, int k)
    {
        const float *row = scores + static_cast<size_t>(blockIdx.x) * cols;
        int *out = indices + static_cast<size_t>(blockIdx.x) * k;
        const int lane = threadIdx.x;
        if (k == cols)
        {
            for (int i = lane; i < cols; i += kThreads)
                out[i] = i;
            return;
        }
        __shared__ Reduce::TempStorage reduce_temp;
        __shared__ Scan::TempStorage scan_temp;
        __shared__ int broadcast;
        __shared__ int hist[1 << kBucketBits];
        __shared__ unsigned cutoff_bucket;
        __shared__ unsigned keys[kCandidateCapacity];

        const CutoffBucket bucket = histogram_cutoff(row, cols, k, hist, scan_temp, cutoff_bucket, broadcast);
        unsigned cutoff = bucket.id << kLowBits;
        int ties_left;
        if (bucket.count <= kCandidateCapacity)
        {
            int packed = 0;
            for (int start = 0; start < cols; start += kThreads)
            {
                const int i = start + lane;
                const unsigned key = i < cols ? ordered_key(row[i]) : 0;
                const int take = i < cols && (key >> kLowBits) == bucket.id;
                int slot, count;
                Scan(scan_temp).ExclusiveSum(take, slot, count);
                if (take)
                    keys[packed + slot] = key;
                packed += count;
                __syncthreads();
            }

            for (int bit = kLowBits - 1; bit >= 0; --bit)
            {
                const unsigned candidate = cutoff | (1u << bit);
                int count = 0;
                for (int i = lane; i < bucket.count; i += kThreads)
                    count += keys[i] >= candidate;
                if (block_sum(count, reduce_temp, broadcast) >= bucket.rank)
                    cutoff = candidate;
            }

            int greater_in_bucket = 0;
            for (int i = lane; i < bucket.count; i += kThreads)
                greater_in_bucket += keys[i] > cutoff;
            ties_left = bucket.rank - block_sum(greater_in_bucket, reduce_temp, broadcast);
        }
        else
        {
            cutoff = find_cutoff<true>(row, cols, bucket.rank, cutoff, reduce_temp, broadcast);
            ties_left = k - count_above(row, cols, cutoff, reduce_temp, broadcast);
        }
        write_selected(row, out, cols, cutoff, ties_left, scan_temp);
    }
} // namespace

void launch_topk_select(const float *scores, int *indices, int rows, int cols, int k, int version)
{
    const auto stream = at::cuda::getCurrentCUDAStream();
    switch (version)
    {
    case 0:
        topk_v0_kernel<<<rows, kThreads, 0, stream>>>(scores, indices, cols, k);
        break;
    case 1:
        topk_v1_kernel<<<rows, kThreads, 0, stream>>>(scores, indices, cols, k);
        break;
    case 2:
        topk_v2_kernel<<<rows, kThreads, 0, stream>>>(scores, indices, cols, k);
        break;
    default:
        TORCH_CHECK(false, "unsupported top-k version");
    }
}
