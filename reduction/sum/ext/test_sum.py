"""Test sum reduction correctness and performance on CUDA."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, clean_argv, report, run, selected_versions  # noqa: E402

import sum_ext as ext  # noqa: E402

# 尾部专门挑 32 / 256 / 4 的倍数附近
SIZES = [1, 2, 31, 32, 33, 255, 256, 257, 1000, 4097, 65535, 65537, 1 << 20, (1 << 20) + 3]


def versions():
    x = torch.ones(8, device="cuda")
    return selected_versions(lambda version: ext.sum(x, version), ext.NUM_VERSIONS)


def test_sum(ck):
    for v in versions():
        print(f"  --- sum v{v} ---")
        # 全 1 输入：答案就是 n，2^24 以内 fp32 能精确表示整数 → 一个都不能差（抓边界 bug）
        for n in SIZES + [1 << 24]:
            x = torch.ones(n, device="cuda")
            ck.close(f"v{v} ones n={n}", ext.sum(x, v), torch.tensor(float(n)), atol=0, rtol=0)
        # 随机数：求和顺序不同 → 误差在 fp32 舍入量级之内即可
        for n in SIZES:
            x = torch.randn(n, device="cuda")
            atol = 1e-6 * x.abs().sum().item() + 1e-6
            ck.close(f"v{v} randn n={n}", ext.sum(x, v), x.double().sum(), atol=atol, rtol=0)


def test_invalid(ck):
    ck.expect_error("CPU tensor", lambda: ext.sum(torch.randn(100)))
    ck.expect_error("float16", lambda: ext.sum(torch.randn(100, device="cuda").half()))
    ck.expect_error("non-contiguous", lambda: ext.sum(torch.randn(200, device="cuda")[::2]))
    ck.expect_error("empty", lambda: ext.sum(torch.empty(0, device="cuda")))
    ck.expect_error("version 越界", lambda: ext.sum(torch.randn(10, device="cuda"), 99))


def perf():
    n = 1 << 26
    x = torch.randn(n, device="cuda")
    bytes_moved = n * x.element_size()
    print(f"n = {n}，理论访存 {bytes_moved / 1e6:.0f} MB（带宽 bound）")
    for version in versions():
        report(f"sum v{version}", benchmark(ext.sum, x, version), bytes_moved)
    report("torch.sum", benchmark(torch.sum, x), bytes_moved)


if __name__ == "__main__":
    sections = [
        ("Sum（每个已实现版本）", test_sum),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
