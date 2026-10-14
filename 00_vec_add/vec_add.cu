#include<cstdio>
#include<cstdlib>
#include<cuda_runtime.h>

#define CUDA_CHECK(call)\
   do {\
    cudaError_t err=call;\
    if (err != cudaSuccess){\
       fprintf(stderr,"cuda error at %s:%d:%s\n",__FILE__,__LINE__,cudaGetErrorString(err));\
       exit (1);\
   } \
   }while(0)

   __global__ void vec_add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x+ threadIdx.x;
    if (i<n) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    int n = 1000;
    // 1. 用 cudaMalloc 分配三个数组的显存（用 CUDA_CHECK 包住）
    float* d_a,* d_b,* d_c;
    CUDA_CHECK(cudaMalloc(&d_a,n*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b,n*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c,n*sizeof(float)));

    // 2. 计算 block 数：threads = 256，blocks = ?
    int threads=256;
    int blocks =(n+ threads-1)/threads;
    // 3. 启动 kernel：vec_add_kernel<<<blocks, threads>>>(...)
    vec_add_kernel<<<blocks,threads>>>(d_a,d_b,d_c,n);
    // 4. 启动 kernel 后检查错误：CUDA_CHECK(cudaGetLastError())
    CUDA_CHECK(cudaGetLastError());
    // 5. 等 GPU 执行完：CUDA_CHECK(cudaDeviceSynchronize())
    CUDA_CHECK(cudaDeviceSynchronize());
    // 6. 用 cudaFree 释放显存
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    printf("kernel 运行完成\n");
    return 0;
}
