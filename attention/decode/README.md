# GQA Flash-Decoding

Single-query grouped-query attention for contiguous BF16 inputs on CUDA.
Q has shape `[B, Hq, 128]`. K and V have shape `[B, Hkv, T, 128]` in HND
layout. Consecutive query heads share a KV head. All T keys are visible
to the query. The output has the shape and dtype of Q.

| Version | Implementation | Kernel entry points |
| --- | --- | --- |
| v0 | `splits=1`. One warp per query head, with FP32 online softmax and direct output. | `decode_v0_kernel` |
| v1 | `splits>1`. Warps process 64-token KV tiles in round-robin order across splits. A separate kernel merges the partial output, maximum and denominator in FP32. | `decode_v1_kernel` + `decode_merge_kernel` |
| v2 | One online-softmax rescale per 8-token tile. Each lane reads four contiguous BF16 values at once for 8-byte-aligned inputs. | `decode_v2_kernel` |
| v3 | Share each K/V tile across up to eight query heads in a CTA. Prefetch the next tile via double-buffered `cp.async` when K/V are 16-byte aligned, with a cooperative scalar copy otherwise. | `decode_v3_kernel` |
| Planned v4 | BF16 Tensor Core path with up to eight query heads packed per KV group and in-register transpose for PV. | |

```bash
cd attention/decode/ext
python setup.py build_ext --inplace
python test_flash_decoding.py --quick      # Check all versions.
python test_flash_decoding.py              # Check and benchmark all versions.
python test_flash_decoding.py --version 3  # Check and benchmark v3 only.
python test_flash_decoding.py --flashinfer  # Optional, requires FlashInfer.
```

Use `decode(q, k, v, splits=1, version=0)` for v0 or
`decode(q, k, v, splits=4, version=1)` for v1. V2 and v3 accept one or
multiple splits and use `decode_merge_kernel` only for multiple splits.
With `version=None`, the extension selects v0 for one split and v1 for
multiple splits.

The benchmark covers head configurations 32/8 (Llama 3 8B), 12/2 and
28/4 (Qwen2.5-7B) with the same BF16 inputs across split counts. Latency
includes merge on all multi-split runs. Effective bandwidth counts one logical read of K
and V and the Q input and output. It excludes intermediate traffic and
does not represent hardware-measured DRAM bandwidth. L4 results are summarised in the [top-level README](../../README.md); the full log is [results/L4/decode_baseline.txt](../../results/L4/decode_baseline.txt).
