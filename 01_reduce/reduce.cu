#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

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

int main()
{
  int n = 256;
  size_t bytes = n * sizeof(float);

  float *h_input = (float *)malloc(bytes);
  for (int i = 0; i < n; i++)
  {
    h_input[i] = 1.0f;
  }

  float h_output = 0.0f;

  float *d_input, *d_output;
  CUDA_CHECK(cudaMalloc(&d_input, bytes));
  CUDA_CHECK(cudaMalloc(&d_output, sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));

  reduce_v1_kernel<<<1, 256>>>(d_input, d_output, n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(&h_output, d_output, sizeof(float), cudaMemcpyDeviceToHost));
  float h_expected = 0.0f;
  for (int i = 0; i < n; i++)
  {
    h_expected += h_input[i];
  }
  printf("actual value:%lf\n,reference value:%lf\n", h_output, h_expected);
  (h_output == h_expected) ? printf("PASS\n") : printf("FAIL\n");

  CUDA_CHECK(cudaFree(d_input));
  CUDA_CHECK(cudaFree(d_output));

  free(h_input);
  return 0;
}