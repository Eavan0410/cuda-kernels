#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                           \
   do                                                                                              \
   {                                                                                               \
      cudaError_t err = call;                                                                      \
      if (err != cudaSuccess)                                                                      \
      {                                                                                            \
         fprintf(stderr, "cuda error at %s:%d:%s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
         exit(1);                                                                                  \
      }                                                                                            \
   } while (0)

__global__ void vec_add_kernel(const float *a, const float *b, float *c, int n)
{
   int i = blockIdx.x * blockDim.x + threadIdx.x;
   if (i < n)
   {
      c[i] = a[i] + b[i];
   }
}

int main()
{
   int n = 1 << 26;
   float *h_a = (float *)malloc(n * sizeof(float));
   float *h_b = (float *)malloc(n * sizeof(float));
   float *h_c = (float *)malloc(n * sizeof(float));
   for (int k = 0; k < n; k++)
   {
      h_a[k] = k % 1024;
      h_b[k] = 2 * (k % 1024);
   }

   float *d_a, *d_b, *d_c;
   CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
   CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
   CUDA_CHECK(cudaMalloc(&d_c, n * sizeof(float)));

   CUDA_CHECK(cudaMemcpy(d_a, h_a, n * sizeof(float), cudaMemcpyHostToDevice));
   CUDA_CHECK(cudaMemcpy(d_b, h_b, n * sizeof(float), cudaMemcpyHostToDevice));

   // int threads=256;
   // int blocks =(n+threads-1)/threads;
   // vec_add_kernel<<<blocks,threads>>>(d_a,d_b,d_c,n);

   int threads = 256;
   int blocks = (n + threads - 1) / threads;

   for (int w = 0; w < 5; w++)
   {
      vec_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
   }
   CUDA_CHECK(cudaGetLastError());
   CUDA_CHECK(cudaDeviceSynchronize());

   cudaEvent_t start, stop;
   CUDA_CHECK(cudaEventCreate(&start));
   CUDA_CHECK(cudaEventCreate(&stop));

   int iters = 100;
   CUDA_CHECK(cudaEventRecord(start));
   for (int it = 0; it < iters; it++)
   {
      vec_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
   }
   CUDA_CHECK(cudaEventRecord(stop));
   CUDA_CHECK(cudaEventSynchronize(stop));

   float total_ms = 0;
   CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
   float avg_ms = total_ms / iters;

   double bytes = 3 * n * sizeof(float);
   double gbps = bytes / (avg_ms * 1e6);
   double util = gbps * 100 / 336;

   printf("avg time: %.2f us, bandwidth: %.1f GB/s, utilization: %.1f%%\n",
          avg_ms * 1000, gbps, util);

   CUDA_CHECK(cudaEventDestroy(start));
   CUDA_CHECK(cudaEventDestroy(stop));
   CUDA_CHECK(cudaGetLastError());
   CUDA_CHECK(cudaDeviceSynchronize());
   CUDA_CHECK(cudaMemcpy(h_c, d_c, n * sizeof(float), cudaMemcpyDeviceToHost));
   printf("kernel finish running\n");

   bool signal = true;
   for (int t = 0; t < n; t = t + 1)
   {
      if (h_c[t] != 3 * (t % 1024))
      {
         printf("mismatch at %d,got %f,expected %d\n", t, h_c[t], 3 * t);
         signal = false;
         break;
      }
   }
   if (signal)
   {
      printf("PASS\n");
   }
   else
   {
      printf("Fail\n");
   }

   CUDA_CHECK(cudaFree(d_a));
   CUDA_CHECK(cudaFree(d_b));
   CUDA_CHECK(cudaFree(d_c));
   free(h_a);
   free(h_b);
   free(h_c);
   return 0;
}
