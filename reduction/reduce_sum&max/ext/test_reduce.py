"""
Name: Eavan Chen   UNI: yc4941
Reduce Sum / Max 的测试（边角料，多版本）。

编译：python setup.py build_ext --inplace
运行：python test_reduce.py              # 所有已实现版本：精度 + 性能对比表
      python test_reduce.py --quick      # 只跑精度
      python test_reduce.py --version 2  # 只测某一个版本
还没实现的版本（kernel.cu 的 switch 里没有对应 case）会显示 SKIP。
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import reduce_ext  # noqa: E402

# 尾部专门挑 32 / 256 / 4 的倍数附近
SIZES = [1, 2, 31, 32, 33, 255, 256, 257, 1000, 4097, 65535, 65537, 1 << 20, (1 << 20) + 3]

OPS = {"sum": reduce_ext.reduce_sum, "max": reduce_ext.reduce_max}


def implemented_versions(op):
    """试着用每个版本跑一个小输入，抛 "not implemented" 的就算没写。"""
    x = torch.ones(8, device="cuda")
    vs = []
    for v in range(reduce_ext.NUM_VERSIONS):
        try:
            OPS[op](x, v)
            vs.append(v)
        except RuntimeError as e:
            if "not implemented" not in str(e):
                raise
    return vs


def selected(op):
    vs = implemented_versions(op)
    if "--version" in sys.argv:
        want = int(sys.argv[sys.argv.index("--version") + 1])
        vs = [v for v in vs if v == want]
    return vs


# ---------------- 参考实现：float64，作为金标准 ----------------
def ref_sum(x):
    return x.double().sum()


def ref_max(x):
    return x.max()


# ---------------- 精度测试 ----------------
def test_sum(ck):
    vs = selected("sum")
    skipped = [v for v in range(reduce_ext.NUM_VERSIONS) if v not in implemented_versions("sum")]
    if skipped:
        print(f"  [SKIP] sum v{skipped} 还没实现")
    for v in vs:
        print(f"  --- sum v{v} ---")
        # 全 1 输入：答案就是 n，2^24 以内 fp32 能精确表示整数 → 一个都不能差（抓边界 bug）
        for n in SIZES + [1 << 24]:
            x = torch.ones(n, device="cuda")
            ck.close(f"v{v} ones n={n}", reduce_ext.reduce_sum(x, v), torch.tensor(float(n)), atol=0, rtol=0)
        # 随机数：求和顺序不同 → 误差在 fp32 舍入量级之内即可
        for n in SIZES:
            x = torch.randn(n, device="cuda")
            atol = 1e-6 * x.abs().sum().item() + 1e-6
            ck.close(f"v{v} randn n={n}", reduce_ext.reduce_sum(x, v), ref_sum(x), atol=atol, rtol=0)


def test_max(ck):
    vs = selected("max")
    skipped = [v for v in range(reduce_ext.NUM_VERSIONS) if v not in implemented_versions("max")]
    if skipped:
        print(f"  [SKIP] max v{skipped} 还没实现")
    for v in vs:
        print(f"  --- max v{v} ---")
        for n in SIZES:
            x = torch.randn(n, device="cuda")
            ck.close(f"v{v} randn n={n}", reduce_ext.reduce_max(x, v), ref_max(x), atol=0, rtol=0)
        for n in [257, 65537]:  # 最大值在尾部 / 头部
            x = torch.randn(n, device="cuda")
            x[-1] = 100.0
            ck.close(f"v{v} max at tail n={n}", reduce_ext.reduce_max(x, v), ref_max(x), atol=0, rtol=0)
            x = torch.randn(n, device="cuda")
            x[0] = 100.0
            ck.close(f"v{v} max at head n={n}", reduce_ext.reduce_max(x, v), ref_max(x), atol=0, rtol=0)
        x = -torch.rand(10000, device="cuda") - 1.0  # 全负数：初值写成 0 的 bug 会暴露
        ck.close(f"v{v} all negative n=10000", reduce_ext.reduce_max(x, v), ref_max(x), atol=0, rtol=0)


def test_invalid(ck):
    ck.expect_error("CPU tensor", lambda: reduce_ext.reduce_sum(torch.randn(100)))
    ck.expect_error("float16", lambda: reduce_ext.reduce_sum(torch.randn(100, device="cuda").half()))
    ck.expect_error("non-contiguous", lambda: reduce_ext.reduce_sum(torch.randn(200, device="cuda")[::2]))
    ck.expect_error("empty", lambda: reduce_ext.reduce_max(torch.empty(0, device="cuda")))
    ck.expect_error("version 越界", lambda: reduce_ext.reduce_sum(torch.randn(10, device="cuda"), 99))


# ---------------- 性能：所有版本一张表 ----------------
def perf():
    n = 1 << 26
    x = torch.randn(n, device="cuda")
    bytes_moved = n * 4  # 只读一遍 x
    print(f"n = {n}，理论访存 {bytes_moved / 1e6:.0f} MB（带宽 bound）")
    for op, torch_fn in [("sum", torch.sum), ("max", torch.max)]:
        print(f"[{op}]")
        for v in selected(op):
            report(f"reduce_{op} v{v}", benchmark(OPS[op], x, v), bytes_moved)
        report(f"torch.{op}", benchmark(torch_fn, x), bytes_moved)
    print("把这张表抄进 RESULTS.md（注明 GPU），每一版的提升就是简历和面试用的数据。")


if __name__ == "__main__":
    sections = [
        ("Sum（每个已实现版本）", test_sum),
        ("Max（每个已实现版本）", test_max),
        ("非法输入", test_invalid),
    ]
    argv = [a for a in sys.argv[1:] if a not in ("--version",) and not a.isdigit()]
    sys.exit(run(sections, Checker(), perf, argv))
