# CUDA Kernels: work in progress

English · [简体中文](README.zh-CN.md)

This branch holds kernels that are still being written. Finished kernels, their L4 results and the full description of the workflow are on [main](https://github.com/Eavan0410/cuda-kernels/tree/main).

Operators that are already on main (Vector Add, Sum, Max, Softmax, SGEMM, FlashAttention, MoE top-k softmax) are also kept here so that new kernels can be tested next to them. Their documentation and results are maintained on main.

## In progress

For each operator below, the PyTorch reference, the tests and the pybind11 binding are ready; the CUDA kernel is not written yet.

| Operator | What it computes | Planned versions |
| --- | --- | --- |
| [Fused Add + RMSNorm](fused_kernel/fused_norm_residual/ext/) | `h = x + residual`, then RMSNorm of `h`; also returns `h` as the next residual | build on RMSNorm v1 / v3 so `h` never goes back to memory between the two steps |
| [SwiGLU](fused_kernel/SwiGLU/ext/) | `silu(gate) * up` on a `[M, 2D]` bf16 input, fp32 math | scalar → 16-byte vector loads → several vectors per thread |
| [Router GEMM](matmul/router_gemm/ext/) | `x @ wᵀ` with very few tokens (M = 1–64), few experts, long K; bf16 in, fp32 out | one warp per output with a warp reduction along K, then vector loads |
| [MoE Align](moe/moe_align/ext/) | groups token ids by expert and pads each group to the block size used by the expert GEMM | counting + prefix sum + scatter |
| [FP8 Quantization](quantization/fp8_quant/ext/) | per-token-group FP8 (E4M3) quantization with one scale per group | one warp per group, then vector loads |
| [PagedAttention](fused_kernel/pageattention/ext/) | decode attention over a paged KV cache with GQA (fp32, simplified cache layout) | one block per (sequence, head) → warp per page → split along tokens for long sequences |

## Standalone example

- [Transpose](transpose/README.md): shared-memory matrix transpose with its own build commands.

## Running a test

Needs CUDA 12.8 and a matching PyTorch (2.9.0+cu128 here). Every operator folder has the same layout as on main.

```bash
cd fused_kernel/fused_norm_residual/ext
python setup.py build_ext --inplace
python test_fused_norm_residual.py --quick
```

Until a kernel is written, its test reports the version as not implemented.

## Credits

- SGEMM v1/v2 and FlashAttention v0 are ported from my own homework for Columbia COMS 6998 High Performance Machine Learning (HW3, Part A matmul and Part C2 tiled attention).
