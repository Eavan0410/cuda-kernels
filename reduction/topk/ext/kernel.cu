#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include "kernel.h"

namespace {
constexpr int kThreads = 256;
constexpr int kBucketBits = 8;
constexpr int kLowBits = 32 - kBucketBits;
using Reduce = cub::BlockReduce<int, kThreads>;
using Scan = cub::BlockScan<int, kThreads>;

__device__ unsigned ordered_key(float value) {
    if (isnan(value)) return 0; // NaNs rank below all numeric values.
    if (value == 0.0f) return 0x80000000u; // Canonicalize signed zeros.
    const unsigned bits = __float_as_uint(value);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

__device__ int block_sum(int count, Reduce::TempStorage& temp, int& broadcast) {
    const int sum = Reduce(temp).Sum(count);
    if (threadIdx.x == 0) broadcast = sum;
    __syncthreads();
    const int result = broadcast;
    __syncthreads();
    return result;
}

template <bool UseHistogram>
__global__ void select_rows(const float* scores, int* indices, int cols, int k) {
    const int lane = threadIdx.x;
    const float* row = scores + static_cast<size_t>(blockIdx.x) * cols;
    int* out = indices + static_cast<size_t>(blockIdx.x) * k;
    if (k == cols) {
        for (int i = lane; i < cols; i += kThreads) out[i] = i;
        return;
    }

    __shared__ Reduce::TempStorage reduce_temp;
    __shared__ Scan::TempStorage scan_temp;
    __shared__ int broadcast;
    unsigned cutoff = 0;
    int rank = k;
    if constexpr (UseHistogram) {
        // Thread i owns the i-th largest bucket during the scan.
        __shared__ int hist[1 << kBucketBits];
        __shared__ unsigned cutoff_bucket;
        hist[lane] = 0;
        __syncthreads();
        for (int i = lane; i < cols; i += kThreads)
            atomicAdd(&hist[ordered_key(row[i]) >> kLowBits], 1);
        __syncthreads();
        const unsigned bucket = (1 << kBucketBits) - 1 - lane;
        const int count = hist[bucket];
        int above;
        Scan(scan_temp).ExclusiveSum(count, above);
        if (above < k && k - above <= count) {
            cutoff_bucket = bucket;
            broadcast = k - above;
        }
        __syncthreads();
        cutoff = cutoff_bucket << kLowBits;
        rank = broadcast;
        __syncthreads();
    }

    const unsigned prefix = cutoff >> kLowBits;
    for (int bit = UseHistogram ? kLowBits - 1 : 31; bit >= 0; --bit) {
        const unsigned candidate = cutoff | (1u << bit);
        int count = 0;
        for (int i = lane; i < cols; i += kThreads) {
            const unsigned key = ordered_key(row[i]);
            count += key >= candidate && (!UseHistogram || (key >> kLowBits) == prefix);
        }
        if (block_sum(count, reduce_temp, broadcast) >= rank) cutoff = candidate;
    }

    int greater = 0;
    for (int i = lane; i < cols; i += kThreads)
        greater += ordered_key(row[i]) > cutoff;
    int ties_left = k - block_sum(greater, reduce_temp, broadcast);
    int written = 0;
    for (int start = 0; start < cols; start += kThreads) {
        const int i = start + lane;
        const unsigned key = i < cols ? ordered_key(row[i]) : 0;
        const int tied = i < cols && key == cutoff;
        int tie_rank, tied_total;
        Scan(scan_temp).ExclusiveSum(tied, tie_rank, tied_total);
        __syncthreads();
        const int take = i < cols && (key > cutoff || (tied && tie_rank < ties_left));
        int slot, selected;
        Scan(scan_temp).ExclusiveSum(take, slot, selected);
        if (take) out[written + slot] = i;
        __syncthreads();
        ties_left -= min(tied_total, ties_left);
        written += selected;
    }
}
} // namespace

void launch_topk_select(const float* scores, int* indices, int rows, int cols, int k, int version) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (version == 0)
        select_rows<false><<<rows, kThreads, 0, stream>>>(scores, indices, cols, k);
    else
        select_rows<true><<<rows, kThreads, 0, stream>>>(scores, indices, cols, k);
}
