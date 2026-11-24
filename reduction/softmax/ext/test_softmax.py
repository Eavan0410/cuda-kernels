"""
Name: Eavan Chen   UNI: yc4941
Softmax（最后一维）的测试（边角料）。

编译：python setup.py build_ext --inplace
运行：python test_softmax.py [--quick]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import softmax_ext  # noqa: E402

ATOL, RTOL = 1e-6, 1e-5


# ---------------- 参考实现：float64 safe softmax ----------------
def ref_softmax(x):
    x = x.double()
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)


# ---------------- 精度测试 ----------------
def test_shapes(ck):
    shapes = [
        (1, 1),        # N=1：输出必须是 1
        (1, 16),
        (2, 33),       # N 不是 32 的倍数
        (4, 127),      # N 不是 4 的倍数（float4 尾部）
        (16, 1024),
        (32, 4096),
        (7, 5000),     # N 比 blockDim 大很多：每个线程要处理多个元素
        (3, 4, 100),   # 3 维输入：前两维会被合并成 M=12
        (1000, 32),    # 行很多、每行很短
    ]
    for shape in shapes:
        x = torch.randn(*shape, device="cuda")
        ck.close(f"shape {shape}", softmax_ext.softmax(x), ref_softmax(x), ATOL, RTOL)


def test_stability(ck):
    # 不减 max 的 naive 版本会在这里溢出成 inf / nan
    x = torch.randn(8, 1024, device="cuda") * 10 + 1e4
    ck.close("large values (~1e4)", softmax_ext.softmax(x), ref_softmax(x), ATOL, RTOL)
    x = torch.randn(8, 1024, device="cuda") * 10 - 1e4
    ck.close("large negative (~-1e4)", softmax_ext.softmax(x), ref_softmax(x), ATOL, RTOL)
    # 一行里有一个特别大的值：结果接近 one-hot
    x = torch.randn(4, 777, device="cuda")
    x[:, 500] = 80.0
    ck.close("near one-hot", softmax_ext.softmax(x), ref_softmax(x), ATOL, RTOL)
    # 每一行加起来必须是 1
    x = torch.randn(64, 3000, device="cuda")
    s = softmax_ext.softmax(x).sum(dim=-1)
    ck.close("row sums == 1", s, torch.ones_like(s), 1e-5, 0)


def test_invalid(ck):
    ck.expect_error("CPU tensor", lambda: softmax_ext.softmax(torch.randn(4, 16)))
    ck.expect_error("float16", lambda: softmax_ext.softmax(torch.randn(4, 16, device="cuda").half()))
    ck.expect_error("non-contiguous", lambda: softmax_ext.softmax(torch.randn(16, 4, device="cuda").t()))


# ---------------- 性能 ----------------
def perf():
    for M, N in [(4096, 4096), (32768, 128), (512, 32768)]:
        x = torch.randn(M, N, device="cuda")
        bytes_moved = 2 * M * N * 4  # 读 x 一次 + 写 out 一次（理想情况）
        print(f"[M={M}, N={N}]")
        report("softmax_ext.softmax", benchmark(softmax_ext.softmax, x), bytes_moved)
        report("torch.softmax", benchmark(lambda t: torch.softmax(t, dim=-1), x), bytes_moved)


if __name__ == "__main__":
    sections = [
        ("各种形状", test_shapes),
        ("数值稳定性", test_stability),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
