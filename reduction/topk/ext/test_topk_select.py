import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, run  # noqa: E402

import topk_select_ext  # noqa: E402


def reference(scores, k):
    # Stable numeric order with NaNs placed below negative infinity.
    values = torch.where(scores.isnan(), -torch.inf, scores)
    order = values.argsort(dim=-1, descending=True, stable=True)
    order = order.gather(-1, scores.isnan().gather(-1, order).to(torch.int32).argsort(stable=True))
    return order[:, :k].sort(dim=-1).values.to(torch.int32)


def test_select(ck, versions):
    narrow_bucket = torch.zeros((1, 4096), device="cuda")
    narrow_bucket[:, :513] = 1.0
    narrow_bucket[:, 512] = 1.006
    special = torch.tensor([[float("nan"), -float("inf"), -0.0, 0.0, 1.0,
                             float("inf"), float("nan")]], device="cuda")
    for name, scores, k in [
        ("signed scores and tail", torch.randn(3, 4099, device="cuda"), 512),
        ("all ties", torch.ones(3, 259, device="cuda"), 7),
        ("cutoff bucket at capacity", torch.ones(1, 2048, device="cuda"), 512),
        ("cutoff bucket over capacity", torch.ones(1, 2049, device="cuda"), 512),
        ("narrow cutoff bucket", narrow_bucket, 512),
        ("nonfinite scores and signed zeros", special, 5),
        ("NaN cutoff", special, 6),
        ("k=n", special, 7),
        ("k=0", special, 0),
    ]:
        expected = reference(scores, k)
        for version in versions:
            ck.exact(f"v{version} {name}", topk_select_ext.select(scores, k, version), expected)
    ck.expect_error("k exceeds row width", lambda: topk_select_ext.select(special, 8))
    ck.expect_error("unsupported version", lambda: topk_select_ext.select(
        special, 1, topk_select_ext.NUM_VERSIONS))


def stable_indices(scores, k):
    # Benchmark inputs are finite. Match tie-breaking, output order and dtype.
    ranked = scores.argsort(dim=-1, descending=True, stable=True)
    return ranked[:, :k].sort(dim=-1).values.to(torch.int32)


def perf(versions):
    for rows, cols, k in [(8, 4096, 512), (64, 4096, 512), (64, 32768, 512)]:
        distributions = [
            ("uniform", torch.rand(rows, cols, device="cuda")),
            ("concentrated", 1.0 + 0.007 * torch.rand(rows, cols, device="cuda")),
            ("ties", torch.randint(0, 4, (rows, cols), device="cuda").float()),
        ]
        for name, scores in distributions:
            print(f"{rows} × {cols}, k={k}, {name}, warm cache")
            # These benchmark distributions are nonnegative, so the sign flip
            # affects every high byte equally.
            cutoff = torch.topk(scores, k).values[:, -1:].contiguous()
            bucket_sizes = ((scores.view(torch.int32) >> 24) ==
                            (cutoff.view(torch.int32) >> 24)).sum(dim=1)
            print(f"  cutoff bucket min/max: {bucket_sizes.min().item()}/{bucket_sizes.max().item()}, "
                  f"v2 fallback: {(bucket_sizes > 2048).sum().item()}/{rows} rows")
            for version in versions:
                ms = benchmark(topk_select_ext.select, scores, k, version)
                print(f"  v{version}: {1000 * ms:.2f} us")
            stable = benchmark(stable_indices, scores, k)
            raw = benchmark(lambda: torch.topk(scores, k, sorted=False))
            print(f"  PyTorch stable sort + index sort: {1000 * stable:.2f} us")
            print(f"  torch.topk (unsorted, values + indices): {1000 * raw:.2f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--version", type=int, choices=range(topk_select_ext.NUM_VERSIONS))
    args = parser.parse_args()
    versions = range(topk_select_ext.NUM_VERSIONS) if args.version is None else (args.version,)
    sections = [("exact selection", lambda ck: test_select(ck, versions))]
    sys.exit(run(sections, Checker(), lambda: perf(versions), ["--quick"] if args.quick else []))
