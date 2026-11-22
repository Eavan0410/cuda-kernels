// v1 handles one block of 256 values. v2 is a multi-block exercise.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cmath>

#define CUDA_CHECK(call)                                          \
  do                                                              \
  {                                                               \
    cudaError_t err = call;                                       \
    if (err != cudaSuccess)                                       \
    {                                                             \
      fprintf(stderr, "CUDA err: %s\n", cudaGetErrorString(err)); \
      exit(1);                                                    \
    }                                                             \
  } while (0)

__global__ void reduce_v1_kernel(const float *input, float *output, int n)
{
  __shared__ float smem[256];
  int tid = threadIdx.x;
  smem[tid] = input[tid];
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1)
  {
    if (tid < s)
    {
      smem[tid] += smem[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0)
  {
    output[0] = smem[0];
  }
}

// Each block writes one partial sum. The CPU combines the partials.
__global__ void reduce_v2_kernel(const float *input, float *partial, int n)
{
  __shared__ float smem[256];
  int tid = threadIdx.x;

  // TODO: global index.
  int gid = /* ___1___ */;

  // TODO: value for a lane past the end.
  smem[tid] = (gid < n) ? input[gid] : /* ___2___ */;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1)
  {
    if (tid < s)
    {
      smem[tid] += smem[tid + s];
    }
    __syncthreads();
  }

  // TODO: where this block writes its sum.
  if (tid == 0)
  {
    partial[/* ___3___ */] = smem[0];
  }
}

int main()
{
  // Use a length that leaves a partial last block.
  const int n = 1000003;
  const int BLOCK = 256;

  // TODO: round up the number of blocks.
  const int grid = /* ___4___ */;

  size_t bytes = n * sizeof(float);
  float *h_input = (float *)malloc(bytes);
  float *h_partial = (float *)malloc(grid * sizeof(float));
  srand(0);
  for (int i = 0; i < n; i++)
  {
    h_input[i] = (float)rand() / RAND_MAX;
  }

  float *d_input, *d_partial;
  CUDA_CHECK(cudaMalloc(&d_input, bytes));
  CUDA_CHECK(cudaMalloc(&d_partial, grid * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));

  reduce_v2_kernel<<<grid, BLOCK>>>(d_input, d_partial, n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(h_partial, d_partial, grid * sizeof(float), cudaMemcpyDeviceToHost));
  double gpu_sum = 0.0;
  for (int b = 0; b < grid; b++) gpu_sum += h_partial[b];

  // Use double for the CPU reference sum.
  double ref = 0.0;
  for (int i = 0; i < n; i++) ref += h_input[i];

  // Compare with a tolerance because the summation order differs.
  double rel_err = fabs(gpu_sum - ref) / fabs(ref);
  printf("n=%d grid=%d  gpu=%.6f  ref=%.6f  rel_err=%.3e\n", n, grid, gpu_sum, ref, rel_err);
  printf(rel_err < 1e-5 ? "PASS\n" : "FAIL\n");

  CUDA_CHECK(cudaFree(d_input));
  CUDA_CHECK(cudaFree(d_partial));
  free(h_input);
  free(h_partial);
  return 0;
}
