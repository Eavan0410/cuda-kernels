#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <float.h>
#include <cuda_runtime.h>

#define CEIL(a, b) (((a) + (b) - 1) / (b))

static void _cudaCheck(cudaError_t error, const char *file, int line) {
    if (error != cudaSuccess) {
        printf("[CUDA ERROR] at file %s(line %d):\n%s\n", file, line, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

#define cudaCheck(err) _cudaCheck(err, __FILE__, __LINE__)

template <typename Function>
static float time_record(int repeats, Function run) {
    float total_time = 0.0f;
    for (int repeat = 0; repeat <= repeats; ++repeat) {
        cudaEvent_t start, stop;
        cudaCheck(cudaEventCreate(&start));
        cudaCheck(cudaEventCreate(&stop));
        cudaCheck(cudaEventRecord(start));
        run();
        cudaCheck(cudaEventRecord(stop));
        cudaCheck(cudaEventSynchronize(stop));

        float elapsed_time;
        cudaCheck(cudaEventElapsedTime(&elapsed_time, start, stop));
        if (repeat > 0) total_time += elapsed_time;
        cudaCheck(cudaEventDestroy(start));
        cudaCheck(cudaEventDestroy(stop));
    }
    return total_time;
}

void max_cpu(float* input, float* output, int N) {
    *output =  *(std::max_element(input, input + N));
}

__device__ static float atomicMax(float* address, float val) {
    int* address_as_i = (int*)address;
    int old = *address_as_i;
    int assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_i, assumed, __float_as_int(fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}

__global__ void max_kernel(float* input, float* output, int N) {
    __shared__ float s_mem[32];
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int warpId = threadIdx.x / warpSize;
    int laneId = threadIdx.x % warpSize;

    // Use -FLT_MAX for lanes past the end so they don't affect the max.
    float val = (idx < N) ? input[idx] : (-FLT_MAX);
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    if (laneId == 0) s_mem[warpId] = val;
    __syncthreads();

	if (warpId == 0) {
        int warpNum = blockDim.x / warpSize;
        val = (laneId < warpNum) ? s_mem[laneId] : (-FLT_MAX);
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
        }
        if (laneId == 0) atomicMax(output, val);
    }
}


int main() {
    size_t N = 12800;
    constexpr size_t BLOCK_SIZE = 128;
    const int repeat_times = 10;

    float* input  = (float*)malloc(sizeof(float) * N);
    for (size_t i = 0; i < N; ++i) {
        input[i] = N - i;
    }
    float* output_ref = (float*)malloc(1 * sizeof(float));
    float total_time_h = time_record(repeat_times, [&] { max_cpu(input, output_ref, N); });
    printf("[max_cpu]: total_time_h = %f ms\n", total_time_h / repeat_times);

    float* output = (float*)malloc(1 * sizeof(float));
    float* input_device  = nullptr;
    float* output_device = nullptr;

    cudaMalloc(&input_device, N * sizeof(float));
    cudaMalloc(&output_device, 1 * sizeof(float));
    cudaMemcpy(input_device, input, N * sizeof(float), cudaMemcpyHostToDevice);
    const float initial_max = -FLT_MAX;
    cudaCheck(cudaMemcpy(output_device, &initial_max, sizeof(initial_max), cudaMemcpyHostToDevice));

    int block_size = BLOCK_SIZE;
    int grid_size  = CEIL(N, BLOCK_SIZE);
    float total_time_1 = time_record(repeat_times, [&] { max_kernel<<<grid_size, block_size>>>(input_device, output_device, N); });
    printf("[max_kernel]: total_time_1 = %f ms\n", total_time_1 / repeat_times);
    cudaMemcpy(output, output_device, 1 * sizeof(float), cudaMemcpyDeviceToHost);

    printf("output = %f, output_ref = %f\n", *output, *output_ref);

    free(input);
    free(output);
    free(output_ref);
    cudaFree(input_device);
    cudaFree(output_device);
    return 0;
}
