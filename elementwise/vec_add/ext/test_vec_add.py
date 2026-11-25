"""
Vector Add 的测试（边角料，多版本）。

编译：python setup.py build_ext --inplace
运行：python test_vec_add.py [--quick] [--version k]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, clean_argv, report, run, selected_versions  # noqa: E402

import vec_add_ext as ext  # noqa: E402

SIZES = [1, 2, 3, 4, 5, 31, 32, 33, 255, 256, 257, 1000, 4097, 65537, 1 << 20, (1 << 20) + 3]


def probe(v):
    x = torch.ones(8, device="cuda")
    ext.vec_add(x, x, v)


def test_correctness(ck):
    for v in selected_versions(probe, ext.NUM_VERSIONS):
        print(f"  --- v{v} ---")
        for n in SIZES:
            a = torch.randn(n, device="cuda")
            b = torch.randn(n, device="cuda")
            ck.close(f"v{v} n={n}", ext.vec_add(a, b, v), a.double() + b.double(), 1e-6, 1e-6)


def test_invalid(ck):
    a = torch.randn(100, device="cuda")
    ck.expect_error("CPU tensor", lambda: ext.vec_add(a.cpu(), a.cpu()))
    ck.expect_error("shape mismatch", lambda: ext.vec_add(a, a[:50]))
    ck.expect_error("float16", lambda: ext.vec_add(a.half(), a.half()))
    ck.expect_error("version 越界", lambda: ext.vec_add(a, a, 99))


def perf():
    n = 1 << 26
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    bytes_moved = 3 * n * 4  # 读 a、读 b、写 c
    print(f"n = {n}，理论访存 {bytes_moved / 1e6:.0f} MB（带宽 bound）")
    for v in selected_versions(probe, ext.NUM_VERSIONS):
        report(f"vec_add v{v}", benchmark(ext.vec_add, a, b, v), bytes_moved)
    report("torch a + b", benchmark(torch.add, a, b), bytes_moved)


if __name__ == "__main__":
    sections = [("各版本精度", test_correctness), ("非法输入", test_invalid)]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
