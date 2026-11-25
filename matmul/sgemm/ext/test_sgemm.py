"""
SGEMM 的测试（边角料，多版本）。

编译：python setup.py build_ext --inplace
运行：python test_sgemm.py [--quick] [--version k]
某版本不支持的形状（例如 v1/v2 要求 M、N、K 是 tile 的整数倍）显示 SKIP，不算 FAIL。
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, clean_argv, report, run, selected_versions  # noqa: E402

import sgemm_ext  # noqa: E402

# 关掉 TF32：否则 torch.matmul 在 Ampere/Ada 上用 TF32 Tensor Core，精度和速度都不是纯 FP32
torch.backends.cuda.matmul.allow_tf32 = False


def probe(v):
    A = torch.ones(32, 32, device="cuda")
    sgemm_ext.matmul(A, A, v)


def ref_matmul(A, B):
    return A.double() @ B.double()


def tol(K):
    return 1e-6 * K + 1e-5, 1e-4


def try_matmul(A, B, v):
    """返回 C；该版本不支持这个形状时返回 None。"""
    try:
        return sgemm_ext.matmul(A, B, v)
    except RuntimeError as e:
        if "unsupported shape" in str(e):
            return None
        raise


CORRECTNESS_CASES = [
    (1, 1, 1), (16, 16, 16), (32, 32, 32), (32, 64, 128),
    (33, 65, 129), (127, 255, 63),          # 非整除尾部
    (64, 96, 160), (128, 256, 512),
    (1, 4096, 1024),                          # M=1：GEMV
    (16, 4096, 4096),                         # 窄 M（讲义 1）
    (4096, 4096, 32),                         # 浅 K（讲义 2）
    (1024, 1024, 1024),
]


def test_correctness(ck):
    for v in selected_versions(probe, sgemm_ext.NUM_VERSIONS):
        print(f"  --- v{v} ---")
        skipped = []
        for M, N, K in CORRECTNESS_CASES:
            A = torch.randn(M, K, device="cuda")
            B = torch.randn(K, N, device="cuda")
            C = try_matmul(A, B, v)
            if C is None:
                skipped.append((M, N, K))
                continue
            atol, rtol = tol(K)
            ck.close(f"v{v} M={M} N={N} K={K}", C, ref_matmul(A, B), atol, rtol)
        if skipped:
            print(f"  [SKIP] v{v} 不支持的形状: {skipped}")


def test_invalid(ck):
    A = torch.randn(8, 4, device="cuda")
    B = torch.randn(4, 8, device="cuda")
    ck.expect_error("CPU tensor", lambda: sgemm_ext.matmul(A.cpu(), B.cpu()))
    ck.expect_error("内维不匹配", lambda: sgemm_ext.matmul(A, A))
    ck.expect_error("转置后不连续", lambda: sgemm_ext.matmul(B.t(), B))
    ck.expect_error("version 越界", lambda: sgemm_ext.matmul(A, B, 99))


PERF_SHAPES = [(1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096),
               (16, 4096, 4096), (4096, 4096, 32)]


def perf():
    versions = selected_versions(probe, sgemm_ext.NUM_VERSIONS)
    for M, N, K in PERF_SHAPES:
        A = torch.randn(M, K, device="cuda")
        B = torch.randn(K, N, device="cuda")
        flops = 2.0 * M * N * K
        bytes_min = (M * K + K * N + M * N) * 4
        print(f"[M={M}, N={N}, K={K}]  AI = {flops / bytes_min:.1f} FLOP/byte")
        ms_cublas = benchmark(torch.matmul, A, B)
        for v in versions:
            if try_matmul(A, B, v) is None:
                print(f"  sgemm v{v:<23d} SKIP（形状不支持）")
                continue
            ms = benchmark(sgemm_ext.matmul, A, B, v)
            report(f"sgemm v{v}", ms, bytes_min, flops)
            print(f"  {'':28s} → cuBLAS 的 {ms_cublas / ms * 100:.1f}%")
        report("cuBLAS (torch.matmul)", ms_cublas, bytes_min, flops)


if __name__ == "__main__":
    sections = [("各版本精度", test_correctness), ("非法输入", test_invalid)]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
