"""
BF16 GEMM（Triton）的测试。

运行：python test_gemm_bf16.py [--quick]
Triton 不需要单独编译：第一次调用时 JIT 编译 + autotune，会慢几十秒，之后有缓存。
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from bench_utils import Checker, benchmark, poison_copy, report, run  # noqa: E402

from gemm_bf16 import gemm_bf16, gemm_bf16_kernel  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
RTOL, ATOL = 1e-2, 1e-2   # BF16 输出本身只有约 3 位有效数字


def ref(a, b):
    """FP32 参考：输入是同一份 BF16 数据，转成 FP32 后做矩阵乘。"""
    return a.float() @ b.float()


def make(M, N, K):
    a = torch.randn(M, K, device="cuda").bfloat16()
    b = torch.randn(K, N, device="cuda").bfloat16()
    return a, b


CASES = [
    (1, 64, 64), (16, 16, 16), (64, 64, 64),
    (33, 65, 129), (127, 255, 63),            # 非整除尾部
    (128, 256, 512), (1024, 1024, 1024),
    (16, 4096, 4096),                          # 窄 M（decode / Router GEMM 类形状）
    (4096, 4096, 32),                          # 浅 K
    (2048, 2048, 2048),
]


def test_correctness(ck):
    for M, N, K in CASES:
        a, b = make(M, N, K)
        ck.close(f"M={M} N={N} K={K}", gemm_bf16(a, b), ref(a, b), ATOL, RTOL)
    a, b = make(512, 768, 1024)
    ck.similar("cos / SQNR（512×768×1024）", gemm_bf16(a, b), ref(a, b), min_cos=0.99999, min_sqnr_db=40)


def test_strides(ck):
    a, b = make(256, 384, 512)
    bt = b.t().contiguous().t()        # 和 b 数值相同，但内存是列优先
    ck.close("B 为非连续（转置视图）", gemm_bf16(a, bt), ref(a, b), ATOL, RTOL)
    at = a.t().contiguous().t()
    ck.close("A 为非连续（转置视图）", gemm_bf16(at, b), ref(a, b), ATOL, RTOL)


def test_poison(ck):
    # 输入周围的显存全是 NaN：mask 写错或漏写 other=0.0，读到范围外就会得到 NaN
    for M, N, K in [(33, 65, 129), (127, 255, 63), (16, 4096, 4096)]:
        a, b = make(M, N, K)
        pa, pb = poison_copy(a, mode="rows"), poison_copy(b, mode="rows")
        ck.close(f"越界检测 M={M} N={N} K={K}", gemm_bf16(pa, pb), ref(a, b), ATOL, RTOL)


def test_selfcheck(ck):
    a, b = make(1024, 1024, 1024)
    ck.close("cuBLAS BF16 vs 参考（自检容差）", torch.matmul(a, b), ref(a, b), ATOL, RTOL)


def test_invalid(ck):
    a, b = make(64, 64, 64)
    ck.expect_error("float32 输入", lambda: gemm_bf16(a.float(), b.float()))
    ck.expect_error("CPU tensor", lambda: gemm_bf16(a.cpu(), b.cpu()))
    ck.expect_error("内维不匹配", lambda: gemm_bf16(a, b[:32]))


PERF = [(1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096), (8192, 8192, 8192),
        (16, 4096, 4096), (64, 4096, 4096), (4096, 4096, 32)]


def perf():
    print("(cuBLAS 基线为 torch.matmul 的 BF16 路径；第一次遇到某个形状时会先 autotune)")
    for M, N, K in PERF:
        a, b = make(M, N, K)
        flops = 2.0 * M * N * K
        bytes_min = (M * K + K * N + M * N) * 2
        gemm_bf16(a, b)  # 触发 autotune
        ms = benchmark(gemm_bf16, a, b)
        ms_cublas = benchmark(torch.matmul, a, b)
        print(f"[M={M}, N={N}, K={K}]  AI = {flops / bytes_min:.1f} FLOP/byte  best: {gemm_bf16_kernel.best_config}")
        report("gemm_bf16 (Triton)", ms, bytes_min, flops, kind="bf16")
        report("cuBLAS (torch.matmul)", ms_cublas, bytes_min, flops, kind="bf16")
        print(f"  {'':28s} → cuBLAS 的 {ms_cublas / ms * 100:.1f}%")


if __name__ == "__main__":
    sections = [
        ("精度", test_correctness),
        ("非连续输入", test_strides),
        ("越界读检测（输入周围填 NaN）", test_poison),
        ("容差自检", test_selfcheck),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
