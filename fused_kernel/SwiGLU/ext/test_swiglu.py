"""
SwiGLU（silu_and_mul）的测试（边角料，多版本）。

编译：python setup.py build_ext --inplace
运行：python test_swiglu.py [--quick] [--version k]
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import (Checker, benchmark, benchmark_contest, clean_argv, poison_copy, report, run,  # noqa: E402
                         selected_versions)

import swiglu_ext as ext  # noqa: E402

# 输出是 bf16：允许和参考值差 1–2 个 bf16 刻度（相对 2^-8 ≈ 0.4%）
ATOL, RTOL = 1e-3, 1e-2


def probe(v):
    ext.silu_and_mul(torch.zeros(2, 16, dtype=torch.bfloat16, device="cuda"), v)


def call(x, v):
    try:
        return ext.silu_and_mul(x, v)
    except RuntimeError as e:
        if "unsupported shape" in str(e):
            return None
        raise


# ---------------- 参考实现：fp32 计算，最后转 bf16 ----------------
def ref_swiglu(x):
    D = x.shape[1] // 2
    g, u = x[:, :D].float(), x[:, D:].float()
    return (F.silu(g) * u).bfloat16()


CASES = [  # (M, D)
    (1, 8),
    (1, 2048),
    (7, 1000),      # D 不是 8 的倍数 → v1/v2 跳过
    (3, 4),
    (64, 2048),     # DeepSeek-V3 MoE 专家的中间维度
    (33, 18432),    # DeepSeek-V3 dense FFN 的中间维度
    (4096, 2048),
    (1000, 7),
]


def test_versions(ck):
    for v in selected_versions(probe, ext.NUM_VERSIONS):
        print(f"  --- v{v} ---")
        for M, D in CASES:
            x = torch.randn(M, 2 * D, device="cuda").bfloat16()
            out = call(x, v)
            tag = f"v{v} M={M} D={D}"
            if out is None:
                print(f"  [SKIP] {tag:<44s} unsupported shape")
                continue
            ck.close(tag, out, ref_swiglu(x), ATOL, RTOL)
        # 极端的 gate：exp 溢出成 inf 时 silu 应该得到 -0 / g，而不是 NaN
        x = torch.randn(16, 2 * 256, device="cuda").bfloat16()
        x[:, :8] = -100.0
        x[:, 8:16] = 100.0
        x[:, 16:24] = -1e4
        out = call(x, v)
        if out is not None:
            ck.close(f"v{v} extreme gates (±100, -1e4)", out, ref_swiglu(x), ATOL, RTOL)
        # 越界读
        x = torch.randn(9, 2 * 512, device="cuda").bfloat16()
        out = call(poison_copy(x), v)
        if out is not None:
            ck.close(f"v{v} poisoned neighbors", out, ref_swiglu(x), ATOL, RTOL)


def test_invalid(ck):
    x = torch.randn(4, 64, device="cuda").bfloat16()
    ck.expect_error("CPU tensor", lambda: ext.silu_and_mul(x.cpu()))
    ck.expect_error("float32", lambda: ext.silu_and_mul(x.float()))
    ck.expect_error("odd last dim", lambda: ext.silu_and_mul(torch.randn(4, 63, device="cuda").bfloat16()))
    ck.expect_error("non-contiguous", lambda: ext.silu_and_mul(torch.randn(64, 4, device="cuda").bfloat16().t()))
    ck.expect_error("version 越界", lambda: ext.silu_and_mul(x, 99))


def torch_swiglu(x):
    D = x.shape[1] // 2
    return F.silu(x[:, :D]) * x[:, D:]


def perf():
    versions = selected_versions(probe, ext.NUM_VERSIONS)
    for M, D in [(16, 2048), (4096, 2048), (16384, 2048), (4096, 9216)]:
        x = torch.randn(M, 2 * D, device="cuda").bfloat16()
        bytes_moved = M * 2 * D * 2 + M * D * 2  # 读 [gate | up] + 写 out
        print(f"[M={M}, D={D}]  (热缓存均值 | 冷缓存中位数)")
        for v in versions:
            if call(x, v) is None:
                continue
            report(f"swiglu v{v}", benchmark(ext.silu_and_mul, x, v), bytes_moved)
            report(f"swiglu v{v} (contest)", benchmark_contest(ext.silu_and_mul, x, v), bytes_moved)
        report("torch silu*mul (bf16)", benchmark(torch_swiglu, x), bytes_moved)


if __name__ == "__main__":
    sections = [("各版本精度", test_versions), ("非法输入", test_invalid)]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
