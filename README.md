# CUDA Kernels

English · [简体中文](README.zh-CN.md)

Hand-written CUDA kernels for common LLM operators, each one bound to PyTorch, checked against a float64 reference, and improved over several versions. Every kernel is analysed with a roofline estimate first and then checked with Nsight Compute. All numbers below were measured on an NVIDIA L4 (sm_89, 300 GB/s, 48 MB L2).

## Results

### Memory-bound operators (fp32)

Bandwidth utilization = minimum bytes moved ÷ kernel time ÷ 300 GB/s. Each of these benchmarks moves at least 134 MB, so the data cannot stay in the 48 MB L2.

| Operator | Best version | Shape (rows × N) | Bandwidth | PyTorch baseline |
| --- | --- | --- | --- | --- |
| [Sum](reduction/sum/ext/RESULTS.md) | v1, warp shuffle | 2²⁶ elements | **91.2%** (ncu DRAM throughput 97.8%) | `torch.sum` 86.0% |
| [Max](reduction/max/ext/RESULTS.md) | v1, warp shuffle | 2²⁶ elements | **91.3%** | `torch.max` 86.0% |
| [Vector Add](elementwise/vec_add/ext/RESULTS.md) | v0 | 2²⁶ elements | **83.1%** | `torch.add` 78.6% |
| [RMSNorm](fused_kernel/RMSNorm/ext/RESULTS.md) | v1, one block per row | 4096 × 8192 | **79.7%** | `F.rms_norm` 63.1% |
| | v3, one warp per row | 262144 × 128 | **79.2%** | `F.rms_norm` 77.7% |
| [LayerNorm](fused_kernel/LayerNorm/ext/RESULTS.md) | v1, one block per row | 4096 × 8192 | **79.2%** | `F.layer_norm` 65.3% |
| | v3, warp Welford | 262144 × 128 | **78.9%** | `F.layer_norm` 69.5% |
| [Softmax](reduction/softmax/ext/RESULTS.md) | v0, one block per row | 4096 × 4096 | **79.6%** | `torch.softmax` 78.0% |
| | v2, online softmax | 262144 × 128 | **78.2%** | `torch.softmax` 77.3% |

About 80% is close to the practical limit on the L4 for kernels that read and write the same amount of data; PyTorch's own kernels stop at the same level. Sum and Max go higher because they only read.

RMSNorm is about 3.5× faster than the usual multi-kernel PyTorch version (`x * rsqrt(mean(x²) + eps) * w`), which reaches 22–23%.

### MoE routing: fused softmax + top-k (end-to-end time)

[MoE top-k softmax](moe/topk_softmax/ext/RESULTS.md) does softmax over the experts, picks the top k and renormalizes, all in one kernel with one warp per token, for fp32 and bf16 logits. Expert ids match the reference bit for bit, including ties. PyTorch needs `softmax → topk → div`, three or more kernels.

| Tokens × experts, k | dtype | This kernel | PyTorch | Speedup |
| --- | --- | ---: | ---: | ---: |
| 64 × 256, k = 8 | fp32 | 10.0 us | 57.8 us | 5.8× |
| 4096 × 128, k = 8 | fp32 | 17.2 us | 72.6 us | 4.2× |
| 16384 × 256, k = 8 | fp32 | 55.8 us | 500.5 us | **9.0×** |
| 16384 × 256, k = 8 | bf16 | 54.9 us | 498.9 us | **9.1×** |

The inputs are at most 16 MB and stay in L2, so this table compares time rather than bandwidth; both sides are measured the same way (warm cache).

### Matrix multiply and attention (compute-bound, optimization in progress)

| Kernel | Shape | Result | Reference |
| --- | --- | --- | --- |
| [SGEMM](matmul/sgemm/ext/RESULTS.md) v2 | 1024³ | 4.04 TFLOPS | cuBLAS 12.14 TFLOPS (33%) |
| SGEMM v2 | 4096³ | 2.65 TFLOPS | cuBLAS 12.26 TFLOPS (22%) |
| SGEMM v2 | M = N = 4096, K = 32 (memory-bound) | 60.8% bandwidth | cuBLAS 85.1% |
| SGEMM v1 | M = 16, N = K = 4096 (memory-bound) | 50.1% bandwidth | cuBLAS 79.8% |
| [FlashAttention](fused_kernel/flashattention/ext/RESULTS.md) v0 | B = 4, H = 8, S = 1024, D = 64 | 0.41 TFLOPS | SDPA 8.07 TFLOPS (5%) |

SGEMM uses 32 × 32 output tiles, which gives only 8 FLOP/byte of reuse; ncu confirms it is limited by DRAM (94% throughput at 4096³). The next version takes the tile sizes as template parameters and picks them per shape (128 × 128 with 8 × 8 per thread for large squares, narrow tiles for M = 16). FlashAttention v0 handles one query per block, so every block re-reads K and V; v1 will share each K/V tile across many queries.

What each version changes, and the ncu numbers, are in each operator's `RESULTS.md` or `README.md`. Raw logs are in [results/L4](results/L4/).

## How each kernel is built

1. Write a float64 PyTorch reference and the tests first: odd sizes and tails, unaligned pointers, large or constant inputs, and invalid arguments.
2. Write the host launcher and the kernel, and bind them to PyTorch with pybind11. Several versions live side by side and are selected with `version=`.
3. Estimate the bound with a roofline calculation, then check it with Nsight Compute (`--clock-control none`, so ncu timing matches the benchmark).
4. Benchmark every version against PyTorch with CUDA events (10 warm-up runs, mean of 100 runs). `benchmark_cold` in `common/bench_utils.py` flushes L2 before each run for small, latency-sensitive shapes.

## Layout

| Path | Contents |
| --- | --- |
| `common/bench_utils.py` | shared helpers: GPU peak table, timing, accuracy checks, version selection |
| `<category>/<operator>/ext/` | `kernel.cu`, `kernel.h`, `bindings.cpp`, `setup.py`, `test_*.py` for one operator |
| `tools/run_all_l4.sh` | builds and tests every operator, then runs ncu on three kernels; output in `results/L4/` |
| `tools/ncu_one.py` | runs one version of one operator, for ncu |

## Quick start

Needs CUDA 12.8 and a matching PyTorch (2.9.0+cu128 here).

```bash
cd fused_kernel/RMSNorm/ext
python setup.py build_ext --inplace
python test_rmsnorm.py               # accuracy for every version, then timing
python test_rmsnorm.py --quick       # accuracy only
```

Most tests also accept `--version k`. To run everything on an L4:

```bash
bash tools/run_all_l4.sh             # add --no-ncu to skip profiling
```

## Next

- [Exact Top-k Selection](reduction/topk/README.md) — exact radix selection, histogram refinement and shared-memory candidate compaction. L4 validation pending.
- [GQA Flash-Decoding](attention/decode/README.md) — BF16 decode with split-K, tile-level online softmax and CTA-level KV reuse. L4 validation pending.
- Memory-bound GEMM shapes (M = 16, N = K = 4096 and K = 32) to about 80% bandwidth
- Fused residual add + RMSNorm
- Pick the RMSNorm / LayerNorm / Softmax kernel by row length; bf16 and fp16 through templates

## Credits

- GQA Flash-Decoding and exact Top-k selection build on ideas explored for the Jiukun GPU Kernel Competition.
- SGEMM v1/v2 and FlashAttention v0 are ported from my own homework for Columbia COMS 6998 High Performance Machine Learning (HW3, Part A matmul and Part C2 tiled attention), then changed to raw-pointer, multi-head, fp32 interfaces and added to the shared tests.
- The L4 bandwidth of 300 GB/s is from the [NVIDIA Ada GPU architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf).
