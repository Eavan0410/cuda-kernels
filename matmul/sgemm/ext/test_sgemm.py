"""
Name: Eavan Chen   UNI: yc4941
SGEMM 的测试（边角料）。

编译：python setup.py build_ext --inplace
运行：python test_sgemm.py [--quick]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import sgemm_ext  # noqa: E402

# 关掉 TF32：否则 torch.matmul 在 Ampere/Ada 上偷偷用 TF32 Tensor Core，
# 精度只有 ~1e-3，性能对比也不公平（你写的是纯 FP32）
torch.backends.cuda.matmul.allow_tf32 = False


# ---------------- 参考实现：float64 ----------------
def ref_matmul(A, B):
    return A.double() @ B.double()


def tol(K):
    # 一个 C 元素是 K 个乘积相加，fp32 舍入误差大约随 K 增长
    return 1e-6 * K + 1e-5, 1e-4


# ---------------- 精度测试 ----------------
def test_shapes(ck):
    cases = [
        (1, 1, 1),
        (16, 16, 16),
        (32, 64, 128),
        (33, 65, 129),         # 都不是 16/32 的倍数
        (127, 255, 63),
        (128, 256, 512),
        (1, 4096, 1024),       # M=1：其实就是 GEMV
        (1024, 1024, 1024),
    ]
    for M, N, K in cases:
        A = torch.randn(M, K, device="cuda")
        B = torch.randn(K, N, device="cuda")
        atol, rtol = tol(K)
        ck.close(f"M={M} N={N} K={K}", sgemm_ext.matmul(A, B), ref_matmul(A, B), atol, rtol)


def test_lecture_shapes(ck):
    # 陪跑讲义里的两种"不方正"的 shape：切分方式和方阵完全不同
    for M, N, K, note in [(16, 4096, 4096, "窄 M（讲义 1）"), (4096, 4096, 32, "浅 K（讲义 2）")]:
        A = torch.randn(M, K, device="cuda")
        B = torch.randn(K, N, device="cuda")
        atol, rtol = tol(K)
        ck.close(f"M={M} N={N} K={K} {note}", sgemm_ext.matmul(A, B), ref_matmul(A, B), atol, rtol)


def test_invalid(ck):
    A = torch.randn(8, 4, device="cuda")
    B = torch.randn(4, 8, device="cuda")
    ck.expect_error("CPU tensor", lambda: sgemm_ext.matmul(A.cpu(), B.cpu()))
    ck.expect_error("内维不匹配", lambda: sgemm_ext.matmul(A, A))
    ck.expect_error("转置后不连续", lambda: sgemm_ext.matmul(B.t(), B))
    ck.expect_error("3-D 输入", lambda: sgemm_ext.matmul(A[None], B))


# ---------------- 性能 ----------------
def perf():
    for M, N, K in [(1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096),
                    (16, 4096, 4096), (4096, 4096, 32)]:
        A = torch.randn(M, K, device="cuda")
        B = torch.randn(K, N, device="cuda")
        flops = 2.0 * M * N * K
        bytes_min = (M * K + K * N + M * N) * 4  # 每个矩阵只碰一次的理想访存
        ai = flops / bytes_min
        print(f"[M={M}, N={N}, K={K}]  计算强度 AI = {ai:.1f} FLOP/byte")
        ms_mine = benchmark(sgemm_ext.matmul, A, B)
        ms_cublas = benchmark(torch.matmul, A, B)
        report("sgemm_ext.matmul", ms_mine, bytes_min, flops)
        report("cuBLAS (torch.matmul)", ms_cublas, bytes_min, flops)
        print(f"  → 你的 kernel 达到 cuBLAS 的 {ms_cublas / ms_mine * 100:.1f}%")


if __name__ == "__main__":
    sections = [
        ("各种形状（含非整除尾部）", test_shapes),
        ("讲义 shape", test_lecture_shapes),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
