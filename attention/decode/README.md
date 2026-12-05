# GQA Flash-Decoding

Single-query grouped-query attention for contiguous BF16 inputs on CUDA.
Q has shape `[B, Hq, 128]`. K and V have shape `[B, Hkv, T, 128]` in HND
layout. Consecutive query heads share a KV head. All T keys are visible
to the query. The output has the shape and dtype of Q.

| Version | Implementation |
| --- | --- |
| v0 | `splits=1`. One warp per query head, with FP32 online softmax and direct output. |
| v1 | `splits>1`. Each warp processes the 64-token KV tiles assigned to its split in round-robin order. A separate kernel merges the partial output, maximum and denominator in FP32. |
| Planned v2 | BF16 Tensor Core path with up to eight query heads packed per KV group. |

```bash
cd attention/decode/ext
python setup.py build_ext --inplace
python test_flash_decoding.py --quick
python test_flash_decoding.py
python test_flash_decoding.py --flashinfer  # Optional, requires FlashInfer.
```

The benchmark covers head configurations 32/8 (Llama 3 8B), 12/2 and
28/4 (Qwen2.5-7B) with the same BF16 inputs across split counts. Latency
includes merge for v1. Effective bandwidth counts one logical read of K
and V and the Q input and output. It excludes intermediate traffic and
does not represent hardware-measured DRAM bandwidth. L4 results are pending.
