"""
Softmax（最后一维）的测试（多版本）。

编译：python setup.py build_ext --inplace
运行：python test_softmax.py [--quick] [--version k]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, clean_argv, report, run, selected_versions  # noqa: E402

import softmax_ext  # noqa: E402

ATOL, RTOL = 1e-6, 1e-5


def probe(v):
    softmax_ext.softmax(torch.zeros(2, 8, device="cuda"), v)


# ---------------- 参考实现：float64 safe softmax ----------------
def ref_softmax(x):
    x = x.double()
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)


SHAPES = [
    (1, 1),        # N=1：输出必须是 1
    (1, 16),
    (2, 33),       # N 不是 32 的倍数
    (4, 127),      # N 不是 4 的倍数
    (16, 1024),
    (32, 4096),
    (7, 5000),     # N 比 blockDim 大很多
    (3, 4, 100),   # 3 维输入：前两维合并成 M=12
    (1000, 32),    # 行很多、每行很短
]


def test_versions(ck):
    for v in selected_versions(probe, softmax_ext.NUM_VERSIONS):
        print(f"  --- v{v} ---")
        for shape in SHAPES:
            x = torch.randn(*shape, device="cuda")
            ck.close(f"v{v} shape {shape}", softmax_ext.softmax(x, v), ref_softmax(x), ATOL, RTOL)
        # 数值稳定性：不减 max 会溢出成 inf / nan
        x = torch.randn(8, 1024, device="cuda") * 10 + 1e4
        ck.close(f"v{v} large values (~1e4)", softmax_ext.softmax(x, v), ref_softmax(x), ATOL, RTOL)
        x = torch.randn(8, 1024, device="cuda") * 10 - 1e4
        ck.close(f"v{v} large negative (~-1e4)", softmax_ext.softmax(x, v), ref_softmax(x), ATOL, RTOL)
        x = torch.randn(4, 777, device="cuda")
        x[:, 500] = 80.0
        ck.close(f"v{v} near one-hot", softmax_ext.softmax(x, v), ref_softmax(x), ATOL, RTOL)
        x = torch.randn(64, 3000, device="cuda")
        s = softmax_ext.softmax(x, v).sum(dim=-1)
        ck.close(f"v{v} row sums == 1", s, torch.ones_like(s), 1e-5, 0)


def test_invalid(ck):
    ck.expect_error("CPU tensor", lambda: softmax_ext.softmax(torch.randn(4, 16)))
    ck.expect_error("float16", lambda: softmax_ext.softmax(torch.randn(4, 16, device="cuda").half()))
    ck.expect_error("non-contiguous", lambda: softmax_ext.softmax(torch.randn(16, 4, device="cuda").t()))
    ck.expect_error("version 越界", lambda: softmax_ext.softmax(torch.randn(4, 16, device="cuda"), 99))


def perf():
    versions = selected_versions(probe, softmax_ext.NUM_VERSIONS)
    # 形状选择：读 + 写的总字节数都在 ~100 MB 以上，远大于 L4 的 48 MB L2，
    # 否则热缓存计时测到的是 L2 带宽（会出现 >100% of BW 的假数字）
    for M, N in [(4096, 4096), (262144, 128), (512, 32768)]:
        x = torch.randn(M, N, device="cuda")
        bytes_moved = 2 * M * N * 4  # 理想情况：读 x 一次 + 写 out 一次
        print(f"[M={M}, N={N}]")
        for v in versions:
            report(f"softmax v{v}", benchmark(softmax_ext.softmax, x, v), bytes_moved)
        report("torch.softmax", benchmark(lambda t: torch.softmax(t, dim=-1), x), bytes_moved)


if __name__ == "__main__":
    sections = [("各版本精度", test_versions), ("非法输入", test_invalid)]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
