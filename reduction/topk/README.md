# Exact Top-k Selection

Selects the largest `k` scores per row of a contiguous CUDA FP32 matrix.
The extension returns INT32 indices in ascending index order. Ties select
lower indices first. Signed zeros compare equal, and NaNs rank below
numeric scores.

| Version | Cutoff search | Kernel entry point |
| --- | --- | --- |
| v0 | Tests 32 bits of an order-preserving FP32 key using block reductions. | `topk_v0_kernel` |
| v1 | Uses a 256-bin histogram of the high byte to locate the cutoff bin, then refines the lower 24 bits using the original keys in that bin. | `topk_v1_kernel` |
| v2 | Compact up to 2,048 cutoff-bin keys in shared memory. Refine the exact cutoff and count ties there. Use v1's search when the bin is larger. | `topk_v2_kernel` |

All versions compact selected indices using block scans. The v1 refinement
scans row entries and only counts keys in the cutoff bin. The regression
suite includes unequal scores in a single cutoff bin, the v2 capacity
boundary, all ties, signed
zeros, and widths that are not multiples of the block size.

The v2 compact path reads the score row three times for histogram,
compaction and output. Benchmarks report cutoff-bin sizes and fallback
rows. Each CTA handles one row, so small row counts limit parallelism.

```bash
cd reduction/topk/ext
python setup.py build_ext --inplace
python test_topk_select.py --quick      # Check all versions.
python test_topk_select.py              # Check and benchmark all versions.
python test_topk_select.py --version 2  # Check and benchmark v2 only.
```

Use `select(scores, k, version=...)` with version 0, 1 or 2.

The warm-cache benchmark times selection on precomputed scores with
uniform, concentrated and tied inputs. The PyTorch stable-sort baseline
uses the same tie-breaking, index order and output dtype for these finite
inputs. The raw `torch.topk` number is reported separately. L4 results are summarised in the [top-level README](../../README.md); the full log is [results/L4/topk_baseline.txt](../../results/L4/topk_baseline.txt).
