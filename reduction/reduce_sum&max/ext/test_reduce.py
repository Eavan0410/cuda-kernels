"""

Reduce Sum / Max 的测试（边角料）。

编译：python setup.py build_ext --inplace
运行：python test_reduce.py          # 精度 + 性能
      python test_reduce.py --quick  # 只跑精度
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import reduce_ext  # noqa: E402

# 尾部专门挑 32 / 256 / 4 的倍数附近
SIZES = [
    1,
    2,
    31,
    32,
    33,
    255,
    256,
    257,
    1000,
    4097,
    65535,
    65537,
    1 << 20,
    (1 << 20) + 3,
]


# ---------------- 参考实现：float64，作为金标准 ----------------
def ref_sum(x):
    return x.double().sum()


def ref_max(x):
    return x.max()


# ---------------- 精度测试 ----------------
def test_sum_exact(ck):
    # 全 1 输入：答案就是 n，fp32 在 2^24 以内能精确表示整数 → 要求一个都不能差。
    # 漏掉尾部 1 个元素、或者多加了越界元素，这里都会立刻 FAIL。
    for n in SIZES + [1 << 24]:
        x = torch.ones(n, device="cuda")
        ck.close(
            f"sum ones n={n}",
            reduce_ext.reduce_sum(x),
            torch.tensor(float(n)),
            atol=0,
            rtol=0,
        )


def test_sum_random(ck):
    # 随机数：求和顺序不同 → 只要求误差在 fp32 舍入量级之内
    for n in SIZES:
        x = torch.randn(n, device="cuda")
        atol = 1e-6 * x.abs().sum().item() + 1e-6
        ck.close(
            f"sum randn n={n}", reduce_ext.reduce_sum(x), ref_sum(x), atol=atol, rtol=0
        )


def test_max(ck):
    for n in SIZES:
        x = torch.randn(n, device="cuda")
        ck.close(
            f"max randn n={n}", reduce_ext.reduce_max(x), ref_max(x), atol=0, rtol=0
        )
    # 最大值放在最后一个位置（尾部）和第一个位置
    for n in [257, 65537]:
        x = torch.randn(n, device="cuda")
        x[-1] = 100.0
        ck.close(
            f"max at tail n={n}", reduce_ext.reduce_max(x), ref_max(x), atol=0, rtol=0
        )
        x = torch.randn(n, device="cuda")
        x[0] = 100.0
        ck.close(
            f"max at head n={n}", reduce_ext.reduce_max(x), ref_max(x), atol=0, rtol=0
        )
    # 全负数：初值写成 0 的 bug 会在这里暴露
    x = -torch.rand(10000, device="cuda") - 1.0
    ck.close(
        "max all negative n=10000", reduce_ext.reduce_max(x), ref_max(x), atol=0, rtol=0
    )


def test_invalid(ck):
    ck.expect_error("CPU tensor", lambda: reduce_ext.reduce_sum(torch.randn(100)))
    ck.expect_error(
        "float16", lambda: reduce_ext.reduce_sum(torch.randn(100, device="cuda").half())
    )
    ck.expect_error(
        "non-contiguous",
        lambda: reduce_ext.reduce_sum(torch.randn(200, device="cuda")[::2]),
    )
    ck.expect_error(
        "empty", lambda: reduce_ext.reduce_max(torch.empty(0, device="cuda"))
    )


# ---------------- 性能 ----------------
def perf():
    n = 1 << 26
    x = torch.randn(n, device="cuda")
    bytes_moved = n * 4  # 只读一遍 x
    print(f"n = {n}，理论访存 {bytes_moved / 1e6:.0f} MB（带宽 bound）")
    report("reduce_ext.reduce_sum", benchmark(reduce_ext.reduce_sum, x), bytes_moved)
    report("torch.sum", benchmark(torch.sum, x), bytes_moved)
    report("reduce_ext.reduce_max", benchmark(reduce_ext.reduce_max, x), bytes_moved)
    report("torch.max", benchmark(torch.max, x), bytes_moved)


if __name__ == "__main__":
    sections = [
        ("Sum：全 1 精确测试（抓边界 bug）", test_sum_exact),
        ("Sum：随机数", test_sum_random),
        ("Max", test_max),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
