# Exact Top-k Selection

Selects the largest `k` scores per row of a contiguous CUDA FP32 matrix.
The extension returns INT32 indices in ascending index order. Ties select
lower indices first. Signed zeros compare equal, and NaNs rank below
numeric scores.

| Version | Cutoff search |
| --- | --- |
| v0 | Tests 32 bits of an order-preserving FP32 key using block reductions. |
| v1 | Uses a 256-bin histogram of the high byte to locate the cutoff bin, then refines the lower 24 bits using the original keys in that bin. |

Both paths compact selected indices using block scans. The v1 refinement
scans row entries and only counts keys in the cutoff bin. The regression
suite includes unequal scores in a single cutoff bin, all ties, signed
zeros, and widths that are not multiples of the block size.

```bash
cd reduction/topk/ext
python setup.py build_ext --inplace
python test_topk_select.py --quick
python test_topk_select.py
```

The warm-cache benchmark times selection on precomputed scores with
uniform, concentrated and tied inputs. The PyTorch stable-sort baseline
uses the same tie-breaking, index order and output dtype for these finite
inputs. The raw `torch.topk` number is reported separately. L4 results are pending.
