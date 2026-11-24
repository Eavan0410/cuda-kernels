# CUDA Kernels

English · [简体中文](README.zh-CN.md)

A collection of standalone CUDA kernels and benchmarks for learning GPU performance optimization. The examples cover coalesced memory access, warp-level reductions, tiled matrix multiplication, and fused attention with online softmax.

## Quick start

The build commands target an NVIDIA L4 (`sm_89`) and use CUDA Toolkit 12.8 on Linux. The standalone examples compile directly with `nvcc`. SGEMM and SGEMV link against cuBLAS.

From the repository root, build and run Vector Add and tiled attention.

```bash
mkdir -p build-l4

nvcc -O3 -arch=sm_89 elementwise/vec_add/vec_add.cu -o build-l4/vec_add
./build-l4/vec_add

nvcc -O3 -arch=sm_89 fused_kernel/flashattention/flashattention.cu -o build-l4/flashattention
./build-l4/flashattention
```

Vector Add checks the output and reports mean kernel time and effective bandwidth. The attention example uses FP64 to compare the tiled result against a CPU reference and reports mean kernel time and maximum absolute error. It computes non-causal scaled dot-product attention without storing the full score matrix.

## Kernels

| Kernel | Implementation |
| --- | --- |
| [Vector Add](elementwise/vec_add/vec_add.cu) | Coalesced grid-stride loop |
| [Max](reduction/max/max.cu) | Warp shuffle and block reduction |
| [Sum](reduction/sum/sum.cu) | Shared-memory, warp-shuffle, and vectorized reduction variants |
| [Vector Softmax](reduction/softmax/softmax.cu) | Separate reduction and normalization passes |
| [Matrix Softmax](reduction/softmax_matrix/softmax_matrix.cu) | Warp-level row and column reductions |
| [Transpose](transpose/transpose.cu) | Coalesced access, shared-memory padding, and swizzling |
| [SGEMV](matmul/gemv/sgemv_k32.cu) | Warp-level reduction with a cuBLAS baseline |
| [SGEMM](matmul/sgemm/README.md) | Seven FP32 variants, from a naive kernel to vectorized loads and double buffering, with a cuBLAS baseline |
| [FlashAttention-style example](fused_kernel/flashattention/flashattention.cu) | One block per query, tiled scores, and online softmax |

## Build the other examples

Run these commands from the repository root after creating `build-l4/`.

```bash
nvcc -O3 -arch=sm_89 reduction/max/max.cu -o build-l4/max
nvcc -O3 -arch=sm_89 reduction/sum/sum.cu -o build-l4/sum
nvcc -O3 -arch=sm_89 reduction/softmax/softmax.cu -o build-l4/softmax
nvcc -O3 -arch=sm_89 reduction/softmax_matrix/softmax_matrix.cu -o build-l4/softmax_matrix
nvcc -O3 -arch=sm_89 transpose/transpose.cu -o build-l4/transpose
nvcc -O3 -arch=sm_89 matmul/gemv/sgemv_k32.cu -lcublas -o build-l4/sgemv_k32
nvcc -O3 -arch=sm_89 matmul/sgemm/sgemm.cu -lcublas -o build-l4/sgemm

./build-l4/sgemm 0   # cuBLAS baseline
./build-l4/sgemm 7   # Double-buffered kernel
```

Run `bash matmul/sgemm/tools/test.sh` to benchmark cuBLAS and all seven SGEMM variants. The script writes per-variant logs to `matmul/sgemm/build-l4/benchmarks/`.

## PyTorch extension

Vector Add has an optional PyTorch extension. Use an environment with PyTorch 2.9.0 built for CUDA 12.8 and a matching CUDA Toolkit.

```bash
cd elementwise/vec_add/ext
python setup.py build_ext --inplace
python test_vec_add.py
```

## Profiling

The repository does not yet include measured L4 benchmark results. To collect a Vector Add profile after the five warm-up launches, run Nsight Compute from the repository root.

```bash
ncu --kernel-name vec_add_kernel --launch-skip 5 --launch-count 1 ./build-l4/vec_add
```

The reported percentage of peak uses the L4's [300 GB/s theoretical memory bandwidth][l4-specs].

## Acknowledgments

- The SGEMM example was adapted from [NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE). Another design reference is [Optimizing SGEMM on NVIDIA Turing GPUs](https://github.com/yzhaiustc/Optimizing-SGEMM-on-NVIDIA-Turing-GPUs).
- The SGEMV example references [How to Optimize in GPU](https://github.com/Liu-xiandong/How_to_optimize_in_GPU/blob/master/sgemv/Sgemv_v0.cu).

[l4-specs]: https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf


## PyTorch extensions (`ext/`)

Each operator's `ext/` folder follows the same layout: `kernel.cu` (kernel body left as TODO, launch config defaults to a v0 setup), `kernel.h`, `bindings.cpp` (input checks + pybind11), `setup.py` (sm_86 + sm_89, `-lineinfo`) and `test_*.py` (float64 reference, correctness cases incl. tails / numerical stability / invalid inputs, then a benchmark against PyTorch). Shared helpers live in `common/bench_utils.py`.

Operators: reduce sum/max, softmax, LayerNorm, RMSNorm, fused add + RMSNorm, SGEMM, FlashAttention forward, decode PagedAttention (fp32, simplified cache layout).

```bash
cd reduction/reduce/ext
python setup.py build_ext --inplace
python test_reduce.py          # correctness first, benchmark only if all cases pass
python test_reduce.py --quick  # correctness only
```

`reference/ai_ext_kernels/` holds AI-generated kernels kept for comparison only.
