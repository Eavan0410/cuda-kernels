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

   int main() {
    CUDA_CHECK(cudaSetDevice(99));
    printf("不应该打印到这里\n");
    return 0;
}