# CUDA Kernels

English · [简体中文](README.zh-CN.md)

Hand-written CUDA kernels for common LLM operators, each one bound to PyTorch, checked against a float64 reference, and improved over several versions. Every kernel is analysed with a roofline estimate first and then checked with Nsight Compute. All numbers below were measured on an NVIDIA L4 (sm_89, 300 GB/s, 48 MB L2).

## Results

### Memory-bound operators (fp32)

Bandwidth utilization = minimum bytes moved ÷ kernel time ÷ 300 GB/s. Each of these benchmarks moves at least 134 MB, so the data cannot stay in the 48 MB L2.

| Operator | Best version | Shape (rows × N) | Bandwidth | PyTorch baseline |
| --- | --- | --- | --- | --- |
| [Sum](reduction/sum/ext/RESULTS.md) | v1, warp shuffle | 2²⁶ elements | **91.2%** (ncu DRAM throughput 97.8%) | `torch.sum` 86.0% |
| [Max](reduction/max/ext/RESULTS.md) | v1, warp shuffle | 2²⁶ elements | **91.3%** (ncu DRAM throughput 97.7%) | `torch.max` 86.0% |
| [Vector Add](elementwise/vec_add/ext/RESULTS.md) | v0 | 2²⁶ elements | **83.1%** (ncu DRAM throughput 92.1%) | `torch.add` 78.6% |
| [RMSNorm](fused_kernel/RMSNorm/ext/RESULTS.md) | v1, one block per row | 4096 × 8192 | **79.7%** (ncu DRAM throughput 90.3%) | `F.rms_norm` 63.1% |
| | v3, one warp per row | 262144 × 128 | **79.2%** (ncu DRAM throughput 91.1%) | `F.rms_norm` 77.7% |
| [LayerNorm](fused_kernel/LayerNorm/ext/RESULTS.md) | v1, one block per row | 4096 × 8192 | **79.2%** (ncu DRAM throughput 90.6%) | `F.layer_norm` 65.3% |
| | v3, warp Welford | 262144 × 128 | **78.9%** (ncu DRAM throughput 91.0%) | `F.layer_norm` 69.5% |
| [Softmax](reduction/softmax/ext/RESULTS.md) | v0, one block per row | 4096 × 4096 | **79.6%** (ncu DRAM throughput 90.4%) | `torch.softmax` 78.0% |
| | v2, online softmax | 262144 × 128 | **78.2%** (ncu DRAM throughput 91.8%) | `torch.softmax` 77.3% |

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

### Decode attention: GQA Flash-Decoding (BF16)

[GQA Flash-Decoding](attention/decode/README.md) runs one decode step of grouped-query attention (head dim 128, BF16 inputs, FP32 accumulation). The KV sequence is split across CTAs, and a second kernel merges the partial results. The best version, v3, loads each K/V tile once per CTA and shares it across up to 8 query heads of the same group, with `cp.async` double buffering. All versions pass 52/52 accuracy checks, including T = 1, odd T, an empty batch and unaligned inputs.

v3 time vs `F.scaled_dot_product_attention(..., enable_gqa=True)`, B = 1, warm cache, 8 splits at T = 512 and 32 splits otherwise (speedup = SDPA time ÷ v3 time):

| Hq / Hkv | T = 512 | T = 8192 | T = 65536 |
| --- | ---: | ---: | ---: |
| 32 / 8 (Llama 3 8B) | 18.4 vs 41.9 us (**2.3×**) | 82.6 vs 42.3 us (0.51×) | 1057 vs 1035 us (0.98×) |
| 28 / 4 (Qwen2.5-7B) | 18.3 vs 41.6 us (**2.3×**) | 81.9 vs 41.7 us (0.51×) | 801 vs 525 us (0.66×) |
| 12 / 2 | 18.2 vs 41.2 us (**2.3×**) | 66.2 vs 42.0 us (0.63×) | 491 vs 271 us (0.55×) |

- **Short context:** SDPA takes about 42 us at every length up to 8192, which looks like a fixed cost; v3 is 2.3× faster at T = 512.
- **Long context (T = 65536):** K and V take 268 MB for 32 / 8, so this is a real DRAM test. v3 reaches 254 GB/s, **84.6%** of the L4 bandwidth, against 86.5% for SDPA.
- **Fewer KV heads:** v3 launches B × Hkv × splits CTAs, which is only 64 (12 / 2) or 128 (28 / 4) on the 58 SMs, so memory is not kept busy. The kernel accepts up to 128 splits, but the benchmark stops at 32.
- **T = 8192** fits in the 48 MB L2 under a warm cache, so the effective bandwidth of v3 (407 GB/s) is above the DRAM peak, and SDPA is still 2× faster there.
- **K/V sharing:** at the same 32 splits and T = 8192, v3 takes 82.6 us against 118.1 us for v1, which reads K/V once per query head (1.43×).

Effective bandwidth counts one logical read of K and V plus Q and the output; it is not measured with ncu. Full log: [results/L4/decode_baseline.txt](results/L4/decode_baseline.txt).

### Exact top-k selection (fp32)

[Exact Top-k](reduction/topk/README.md) returns the indices of the k largest scores in each row, in ascending index order. Ties go to the lower index and NaN ranks last, so the result is bit for bit the same as a stable sort. v1 finds the cutoff with a 256-bin histogram on the top byte of an order-preserving key, then refines the other 24 bits inside that bin. All versions pass 29/29 checks, including all ties, signed zeros, a NaN cutoff, k = 0 and k = n.

Range over uniform, concentrated and tied inputs, k = 512, warm cache:

| Rows × cols | v1 | Stable sort (same output) | `torch.topk` (unsorted, tie order not fixed) |
| --- | ---: | ---: | ---: |
| 8 × 4096 | 33.7 us | 112.7–113.6 us (**3.4×**) | 25.3–32.3 us |
| 64 × 4096 | 40.6–40.7 us | 113.9–115.5 us (**2.8×**) | 45.0–60.1 us |
| 64 × 32768 | 364–373 us | 768–826 us (**2.1–2.3×**) | 111–134 us |

v1 is 2.1–3.4× faster than the stable sort that gives the same output, and 1.1–1.5× faster than `torch.topk` at 64 × 4096. On long rows `torch.topk` is about 3× faster, because each row here is handled by a single CTA: 64 rows give only 64 CTAs for 58 SMs. v2 compacts the cutoff bin in shared memory, but only when the bin holds at most 2,048 keys; most test rows fall back, so v2 is no faster than v1 (and slower at 64 × 4096, 52 us). Full log: [results/L4/topk_baseline.txt](results/L4/topk_baseline.txt).

### Matrix multiply and attention (compute-bound, optimization in progress)

| Kernel | Shape | Result | Reference |
| --- | --- | --- | --- |
| [SGEMM](matmul/sgemm/ext/RESULTS.md) v2 | 1024³ | 4.04 TFLOPS | cuBLAS 12.14 TFLOPS (33%) |
| SGEMM v2 | 4096³ | 2.65 TFLOPS | cuBLAS 12.26 TFLOPS (22%) |
| SGEMM v2 | M = N = 4096, K = 32 (memory-bound) | 60.8% bandwidth (ncu DRAM throughput 65.8%) | cuBLAS 85.1% |
| SGEMM v1 | M = 16, N = K = 4096 (memory-bound) | 50.1% bandwidth (ncu DRAM throughput 88.2%) | cuBLAS 79.8% |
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
| `tools/run_all_l4.sh` | builds and tests every operator, then runs ncu on the main kernels; output in `results/L4/` |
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

- GQA Flash-Decoding: try up to 128 splits and choose the split count from B × Hkv and T, so shapes with few KV heads fill the 58 SMs; profile v3 and the merge kernel with ncu; then v4 with BF16 Tensor Cores
- Top-k: several CTAs per row for long rows (32768 columns and more)
- Memory-bound GEMM shapes (M = 16, N = K = 4096 and K = 32) to about 80% bandwidth
- Fused residual add + RMSNorm
- Pick the RMSNorm / LayerNorm / Softmax kernel by row length; bf16 and fp16 through templates

## Credits

- SGEMM v1/v2 and FlashAttention v0 are ported from my own homework for Columbia COMS 6998 High Performance Machine Learning (HW3, Part A matmul and Part C2 tiled attention), then changed to raw-pointer, multi-head, fp32 interfaces and added to the shared tests.
- The L4 bandwidth of 300 GB/s is from the [NVIDIA Ada GPU architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf).
