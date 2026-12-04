"""Test max reduction correctness and performance on CUDA."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, clean_argv, report, run, selected_versions  # noqa: E402

import max_ext as ext  # noqa: E402

# 尾部专门挑 32 / 256 / 4 的倍数附近
SIZES = [1, 2, 31, 32, 33, 255, 256, 257, 1000, 4097, 65535, 65537, 1 << 20, (1 << 20) + 3]


def versions():
    x = torch.ones(8, device="cuda")
    return selected_versions(lambda version: ext.max(x, version), ext.NUM_VERSIONS)


def test_max(ck):
    for v in versions():
        print(f"  --- max v{v} ---")
        for n in SIZES:
            x = torch.randn(n, device="cuda")
            ck.close(f"v{v} randn n={n}", ext.max(x, v), x.max(), atol=0, rtol=0)
        for n in [257, 65537]:  # 最大值在尾部 / 头部
            x = torch.randn(n, device="cuda")
            x[-1] = 100.0
            ck.close(f"v{v} max at tail n={n}", ext.max(x, v), x.max(), atol=0, rtol=0)
            x = torch.randn(n, device="cuda")
            x[0] = 100.0
            ck.close(f"v{v} max at head n={n}", ext.max(x, v), x.max(), atol=0, rtol=0)
        x = -torch.rand(10000, device="cuda") - 1.0  # 全负数：初值写成 0 的 bug 会暴露
        ck.close(f"v{v} all negative n=10000", ext.max(x, v), x.max(), atol=0, rtol=0)


def test_invalid(ck):
    ck.expect_error("CPU tensor", lambda: ext.max(torch.randn(100)))
    ck.expect_error("float16", lambda: ext.max(torch.randn(100, device="cuda").half()))
    ck.expect_error("non-contiguous", lambda: ext.max(torch.randn(200, device="cuda")[::2]))
    ck.expect_error("empty", lambda: ext.max(torch.empty(0, device="cuda")))
    ck.expect_error("version 越界", lambda: ext.max(torch.randn(10, device="cuda"), 99))


def perf():
    n = 1 << 26
    x = torch.randn(n, device="cuda")
    bytes_moved = n * x.element_size()
    print(f"n = {n}，理论访存 {bytes_moved / 1e6:.0f} MB（带宽 bound）")
    for version in versions():
        report(f"max v{version}", benchmark(ext.max, x, version), bytes_moved)
    report("torch.max", benchmark(torch.max, x), bytes_moved)


if __name__ == "__main__":
    sections = [
        ("Max（每个已实现版本）", test_max),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
