"""
FlashAttention 前向的测试（边角料，多版本）。

编译：python setup.py build_ext --inplace
运行：python test_flashattention.py [--quick] [--version k]
某版本不支持的设置（例如 v0 不支持 causal）显示 SKIP，不算 FAIL。
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, clean_argv, report, run, selected_versions  # noqa: E402

import flashattention_ext as ext  # noqa: E402

ATOL, RTOL = 1e-4, 1e-4
torch.backends.cuda.matmul.allow_tf32 = False


def probe(v):
    q = torch.randn(1, 1, 8, 16, device="cuda")
    ext.flash_attn_fwd(q, q, q, False, None, v)


def try_fa(q, k, v, causal, ver, scale=None):
    """返回输出；该版本不支持这个设置时返回 None。"""
    try:
        return ext.flash_attn_fwd(q, k, v, causal, scale, ver)
    except RuntimeError as e:
        if "unsupported" in str(e):
            return None
        raise


# ---------------- 参考实现：float64，显式构造 S×S 分数矩阵 ----------------
def ref_attention(q, k, v, causal=False, scale=None):
    q, k, v = q.double(), k.double(), v.double()
    S, D = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(D) if scale is None else scale
    s = (q @ k.transpose(-1, -2)) * scale
    if causal:
        mask = torch.ones(S, S, dtype=torch.bool, device=q.device).triu(1)
        s = s.masked_fill(mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def make(B, H, S, D):
    return [torch.randn(B, H, S, D, device="cuda") for _ in range(3)]


CASES = [
    (1, 1, 1, 64),      # S=1
    (1, 1, 64, 64),     # 正好一块
    (1, 2, 100, 64),    # S 不是 64 的倍数
    (2, 4, 257, 32),
    (1, 2, 64, 16),     # 小 D
    (1, 2, 200, 128),   # D=128
    (2, 8, 512, 64),
    (1, 1, 2048, 64),   # HW3 的规模
]


def test_versions(ck):
    for ver in selected_versions(probe, ext.NUM_VERSIONS):
        print(f"  --- v{ver} ---")
        for causal in (False, True):
            skipped = 0
            for B, H, S, D in CASES:
                q, k, v = make(B, H, S, D)
                out = try_fa(q, k, v, causal, ver)
                if out is None:
                    skipped += 1
                    continue
                tag = f"v{ver} {'causal ' if causal else ''}B={B} H={H} S={S} D={D}"
                ck.close(tag, out, ref_attention(q, k, v, causal), ATOL, RTOL)
            if skipped:
                print(f"  [SKIP] v{ver} {'causal' if causal else 'non-causal'}：{skipped} 个用例不支持")
        q, k, v = make(1, 2, 100, 64)
        out = try_fa(q, k, v, False, ver, 0.05)
        if out is not None:
            ck.close(f"v{ver} custom scale=0.05", out, ref_attention(q, k, v, scale=0.05), ATOL, RTOL)
        q, k, v = make(1, 2, 300, 64)
        out = try_fa(q * 20, k, v, False, ver)
        if out is not None:
            ck.close(f"v{ver} large scores (q×20)", out, ref_attention(q * 20, k, v), ATOL, RTOL)


def test_selfcheck(ck):
    q, k, v = make(1, 2, 300, 64)
    ck.close("ref vs F.sdpa causal (自检)", F.scaled_dot_product_attention(q, k, v, is_causal=True),
             ref_attention(q, k, v, causal=True), ATOL, RTOL)


def test_invalid(ck):
    q, k, v = make(1, 2, 16, 64)
    ck.expect_error("CPU tensor", lambda: ext.flash_attn_fwd(q.cpu(), k.cpu(), v.cpu()))
    ck.expect_error("D=256 超出限制", lambda: ext.flash_attn_fwd(*make(1, 1, 16, 256)))
    ck.expect_error("q/k 形状不同", lambda: ext.flash_attn_fwd(q, k[:, :1], v))
    ck.expect_error("version 越界", lambda: ext.flash_attn_fwd(q, k, v, False, None, 99))


# ---------------- 性能 ----------------
PERF_CASES = [(1, 1, 2048, 64, False),    # HW3 的规模（单头）
              (4, 8, 1024, 64, False),
              (4, 8, 1024, 64, True),
              (1, 16, 4096, 64, False),
              (2, 8, 2048, 128, False)]


def perf():
    print("(baseline 是 PyTorch SDPA 的 fp32 路径；fp32 下官方 flash 后端不可用)")
    versions = selected_versions(probe, ext.NUM_VERSIONS)
    for B, H, S, D, causal in PERF_CASES:
        q, k, v = make(B, H, S, D)
        flops = 4.0 * B * H * S * S * D * (0.5 if causal else 1.0)
        bytes_min = 4 * B * H * S * D * 4
        print(f"[B={B} H={H} S={S} D={D} causal={causal}]")
        ms_sdpa = benchmark(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, is_causal=causal), q, k, v)
        for ver in versions:
            if try_fa(q, k, v, causal, ver) is None:
                print(f"  flash_attn v{ver:<18d} SKIP（不支持）")
                continue
            ms = benchmark(lambda a, b, c: ext.flash_attn_fwd(a, b, c, causal, None, ver), q, k, v)
            report(f"flash_attn v{ver}", ms, bytes_min, flops)
            print(f"  {'':28s} → SDPA 耗时的 {ms_sdpa / ms * 100:.1f}%（>100% 表示比 SDPA 快）")
        report("F.scaled_dot_product_attention", ms_sdpa, bytes_min, flops)


if __name__ == "__main__":
    sections = [
        ("各版本精度", test_versions),
        ("参考实现自检", test_selfcheck),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
