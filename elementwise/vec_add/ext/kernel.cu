#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>  
#include "kernel.h"

__global__ void vec_add_kernel(const float *a, const float *b, float *c, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) {
    c[i] = a[i] + b[i];}
}

void launch_vec_add(const float* a, const float *b, float *c, int n) {
    int threads = 256;
    int blocks  = (n+threads-1)/threads;
    vec_add_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(a,b,c,n);
}