"""
小 M Router GEMM 的测试（边角料，多版本）。

编译：python setup.py build_ext --inplace
运行：python test_router_gemm.py [--quick] [--version k]
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import (Checker, benchmark, benchmark_contest, clean_argv, poison_copy, report, run,  # noqa: E402
                         selected_versions)

import router_gemm_ext as ext  # noqa: E402

ATOL, RTOL = 1e-3, 1e-3  # fp32 累加 7168 项，舍入误差约 1e-4 量级


def probe(v):
    ext.router_gemm(torch.zeros(2, 16, dtype=torch.bfloat16, device="cuda"),
                    torch.zeros(4, 16, dtype=torch.bfloat16, device="cuda"), v)


def call(x, w, v):
    try:
        return ext.router_gemm(x, w, v)
    except RuntimeError as e:
        if "unsupported shape" in str(e):
            return None
        raise


# ---------------- 参考实现：float64 ----------------
def ref_router_gemm(x, w):
    return (x.double() @ w.double().t()).float()


def make(M, N, K):
    x = torch.randn(M, K, device="cuda").bfloat16()
    w = (torch.randn(N, K, device="cuda") * 0.02).bfloat16()  # 接近真实模型里路由权重的量级
    return x, w


CASES = [  # (M, N, K)
    (1, 8, 64),
    (1, 256, 7168),     # DeepSeek-V3 decode，单 token
    (3, 60, 1000),      # K 不是 8 的倍数 → v1/v2 跳过
    (16, 256, 7168),
    (32, 128, 4096),    # M 取到 v2 的上限
    (33, 256, 7168),    # M 超过 v2 上限 → v2 跳过
    (64, 64, 2048),
    (7, 160, 5120),     # N 不是 2 的幂
]


def test_versions(ck):
    for v in selected_versions(probe, ext.NUM_VERSIONS):
        print(f"  --- v{v} ---")
        for M, N, K in CASES:
            x, w = make(M, N, K)
            out = call(x, w, v)
            tag = f"v{v} M={M} N={N} K={K}"
            if out is None:
                print(f"  [SKIP] {tag:<44s} unsupported shape")
                continue
            ck.close(tag, out, ref_router_gemm(x, w), ATOL, RTOL)
        # 越界读：x / w 周围填满 NaN，读出界就会 FAIL
        x, w = make(5, 64, 1024)
        out = call(poison_copy(x), poison_copy(w), v)
        if out is not None:
            ck.close(f"v{v} poisoned neighbors", out, ref_router_gemm(x, w), ATOL, RTOL)
        # 批不变：同一个 token 单独算和放在一批里算，结果逐位相同
        x, w = make(16, 256, 7168)
        alone = call(x[3:4].contiguous(), w, v)
        batch = call(x, w, v)
        if alone is not None and batch is not None:
            ck.exact(f"v{v} batch-invariant (row 3, M=1 vs M=16)", batch[3:4], alone)


def test_invalid(ck):
    x, w = make(4, 8, 64)
    ck.expect_error("CPU tensor", lambda: ext.router_gemm(x.cpu(), w.cpu()))
    ck.expect_error("float32", lambda: ext.router_gemm(x.float(), w.float()))
    ck.expect_error("K mismatch", lambda: ext.router_gemm(x, w[:, :32].contiguous()))
    ck.expect_error("w non-contiguous", lambda: ext.router_gemm(x, w.t().contiguous().t()))
    ck.expect_error("version 越界", lambda: ext.router_gemm(x, w, 99))


def perf():
    versions = selected_versions(probe, ext.NUM_VERSIONS)
    for M, N, K in [(1, 256, 7168), (8, 256, 7168), (32, 256, 7168), (64, 128, 4096)]:
        x, w = make(M, N, K)
        bytes_moved = N * K * 2 + M * K * 2 + M * N * 4
        flops = 2 * M * N * K
        print(f"[M={M}, N={N}, K={K}]  (热缓存均值 | 冷缓存中位数)")
        for v in versions:
            if call(x, w, v) is None:
                continue
            report(f"router_gemm v{v}", benchmark(ext.router_gemm, x, w, v), bytes_moved, flops, kind="bf16")
            report(f"router_gemm v{v} (contest)", benchmark_contest(ext.router_gemm, x, w, v), bytes_moved, flops,
                   kind="bf16")
        report("F.linear bf16 (cuBLAS, bf16 out)", benchmark(F.linear, x, w), bytes_moved, flops, kind="bf16")
        report("F.linear bf16 (contest)", benchmark_contest(F.linear, x, w), bytes_moved, flops, kind="bf16")


if __name__ == "__main__":
    sections = [("各版本精度", test_versions), ("非法输入", test_invalid)]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
