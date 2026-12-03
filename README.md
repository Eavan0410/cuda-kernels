# CUDA Kernels

English · [简体中文](README.zh-CN.md)

This branch contains development kernels and standalone examples. The six-operator version is on [main](https://github.com/Eavan0410/cuda-kernels/tree/main).

Hand-written CUDA kernels, built with one workflow for every operator: a PyTorch reference sets the accuracy bar, the host and kernel code is bound to PyTorch with pybind11, each kernel is improved over several versions, and performance is checked against both a Roofline estimate and Nsight Compute. All numbers were measured on an NVIDIA L4.

Some kernels extend my own homework for Columbia COMS 6998 High Performance Machine Learning (HW3). This is noted below and in each operator's `RESULTS.md`.

Current focus is low precision and Tensor Cores (BF16 GEMM, BF16 FlashAttention, MoE routing, fused SwiGLU). See [ROADMAP.md](ROADMAP.md) for the plan and status.

## Results (NVIDIA L4, fp32)

| Operator | Best version | Result | Baseline |
| --- | --- | --- | --- |
| [Reduce Sum](reduction/reduce_sum&max/ext/RESULTS.md) | v1 warp shuffle | **90.2%** of peak bandwidth (ncu DRAM throughput 97.8%) | `torch.sum` 86.0% |
| [Reduce Max](reduction/reduce_sum&max/ext/RESULTS.md) | v1 warp shuffle | **91.2%** of peak bandwidth | `torch.max` 86.0% |
| [Vector Add](elementwise/vec_add/ext/RESULTS.md) | v0 | **83.1%** of peak bandwidth | `torch.add` 78.7% |
| [SGEMM](matmul/sgemm/README.md) | v2 2×2 register blocking | **31.7%** of cuBLAS at 1024³, **65.1%** at K=32 | cuBLAS (TF32 off) |
| [FlashAttention forward](fused_kernel/flashattention/README.md) | v0 | online softmax, no S×S score matrix in memory; not tuned yet | PyTorch SDPA |

Bandwidth utilization = minimum bytes moved ÷ time ÷ 300 GB/s. Timing uses CUDA events, 10 warm-up runs and the mean of 100 timed runs.

## Operators carried over from main

| Operator | Status |
| --- | --- |
| [Vector Add](elementwise/vec_add/ext/) | V0–V1, vectorized loads in V1 |
| [FlashAttention](fused_kernel/flashattention/README.md) | Non-causal FP32 V0; V1 unimplemented |
| [SGEMM](matmul/sgemm/README.md) | V0–V2; float4 and ping-pong buffering unimplemented |
| [MoE top-k softmax](moe/topk_softmax/ext/) | V0–V1; L4 benchmarks pending |
| [Reduce Sum / Max](reduction/reduce_sum&max/ext/) | V0–V3 |
| [Softmax](reduction/softmax/ext/) | V0–V2; V1/V2 pending L4 validation |

## Kernels in development

| Operator | Status |
| --- | --- |
| [LayerNorm](fused_kernel/LayerNorm/ext/) | CUDA kernel unimplemented |
| [RMSNorm](fused_kernel/RMSNorm/ext/) | CUDA kernel unimplemented |
| [Fused Add + RMSNorm](fused_kernel/fused_norm_residual/ext/) | CUDA kernel unimplemented |
| [PagedAttention](fused_kernel/pageattention/ext/) | CUDA kernel unimplemented |
| [SwiGLU](fused_kernel/SwiGLU/ext/) | CUDA kernel unimplemented |
| [Router GEMM](matmul/router_gemm/ext/) | CUDA kernel unimplemented |
| [MoE Align](moe/moe_align/ext/) | CUDA kernel unimplemented |
| [FP8 Quantization](quantization/fp8_quant/ext/) | CUDA kernel unimplemented |
| [BF16 GEMM](matmul/gemm_bf16/) | Triton wrapper and tests available; kernel incomplete |

## Standalone examples and references

- [Transpose](transpose/README.md) has its own build and run commands.
- Other standalone examples include [vec_add](elementwise/vec_add/vec_add.cu), [flashattention](fused_kernel/flashattention/flashattention.cu), [sgemv_k32](matmul/gemv/sgemv_k32.cu).
- [reference/](reference/) contains implementations for comparison.

## Inside each `ext/`

| File | Purpose |
| --- | --- |
| `kernel.cu` | kernels for each version (`xxx_v0`, `xxx_v1`, ...) and the host launcher that picks one by `version` |
| `kernel.h` | launcher declaration and number of versions |
| `bindings.cpp` | input checks (`TORCH_CHECK`) and the pybind11 binding; choose a version with `version=` |
| `setup.py` | builds the Python module (sm_86 + sm_89, with `-lineinfo`) |
| `test_*.py` | float64 reference, accuracy tests (tails, numerical edge cases, bad inputs), and a timing table for all versions |
| `RESULTS.md` | setup, per-version numbers, ncu metrics and notes |

## Quick start

Needs CUDA 12.8 and a matching PyTorch (2.9.0+cu128 here).

```bash
cd matmul/sgemm/ext
python setup.py build_ext --inplace
python test_sgemm.py               # all versions; timing only runs if every accuracy check passes
python test_sgemm.py --quick       # accuracy only
python test_sgemm.py --version 2   # v2 only
```

The reduce folder name contains `&`, so quote it: `cd "reduction/reduce_sum&max/ext"`.

The L4 runner covers the six shared CUDA operators and also attempts the unfinished Triton BF16 GEMM test.

```bash
bash tools/run_all_l4.sh            # output in results/L4/
bash tools/run_all_l4.sh --no-ncu
```

In `results/L4/`, the `ncu_*.txt` files without `_noclock` were captured before `--clock-control none` was added, so ncu locked the SM clock at about 800 MHz; their percentages are fine, their durations are not comparable with the benchmark.

Profiling one version with ncu (`--clock-control none` keeps the normal clocks, so the timing matches the benchmark):

```bash
sudo -E env "PATH=$PATH" $(which ncu) --clock-control none -k regex:reduce_sum_v1 \
  --launch-skip 1 --launch-count 1 --section SpeedOfLight --section MemoryWorkloadAnalysis \
  $(which python) tools/ncu_one.py reduce_sum 1
```

## Credits

- SGEMM v1/v2 and FlashAttention v0 are ported from my own Columbia COMS 6998 HPML HW3 (Part A matmul, Part C2 tiled attention), changed to raw-pointer / multi-head / fp32 interfaces and added to the shared tests.
- `matmul/gemv/sgemv_k32.cu` follows [How to Optimize in GPU](https://github.com/Liu-xiandong/How_to_optimize_in_GPU/blob/master/sgemv/Sgemv_v0.cu).
- The L4 memory bandwidth of 300 GB/s comes from the [NVIDIA Ada GPU architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf).
