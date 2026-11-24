"""
Name: Eavan Chen   UNI: yc4941
FlashAttention 前向的测试（边角料）。

编译：python setup.py build_ext --inplace
运行：python test_flashattention.py [--quick]
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import flashattention_ext as ext  # noqa: E402

ATOL, RTOL = 1e-4, 1e-4
torch.backends.cuda.matmul.allow_tf32 = False


# ---------------- 参考实现：float64，显式构造 S×S 分数矩阵 ----------------
def ref_attention(q, k, v, causal=False, scale=None):
    q, k, v = q.double(), k.double(), v.double()
    S, D = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(D) if scale is None else scale
    s = (q @ k.transpose(-1, -2)) * scale             # [B, H, S, S]
    if causal:
        mask = torch.ones(S, S, dtype=torch.bool, device=q.device).triu(1)  # j > i
        s = s.masked_fill(mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    return p @ v


def make(B, H, S, D):
    return [torch.randn(B, H, S, D, device="cuda") for _ in range(3)]


# ---------------- 精度测试 ----------------
CASES = [
    (1, 1, 1, 64),      # S=1
    (1, 1, 32, 64),     # 正好一块
    (1, 2, 100, 64),    # S 不是 32 的倍数（最后一块不满）
    (2, 4, 257, 32),
    (1, 2, 64, 16),     # 小 D
    (1, 2, 200, 128),   # D=128：shared memory > 48KB 的路径
    (2, 8, 512, 64),
]


def test_noncausal(ck):
    for B, H, S, D in CASES:
        q, k, v = make(B, H, S, D)
        ck.close(f"B={B} H={H} S={S} D={D}", ext.flash_attn_fwd(q, k, v), ref_attention(q, k, v), ATOL, RTOL)


def test_causal(ck):
    for B, H, S, D in CASES:
        q, k, v = make(B, H, S, D)
        ck.close(f"causal B={B} H={H} S={S} D={D}", ext.flash_attn_fwd(q, k, v, causal=True),
                 ref_attention(q, k, v, causal=True), ATOL, RTOL)


def test_misc(ck):
    q, k, v = make(1, 2, 100, 64)
    ck.close("custom scale=0.05", ext.flash_attn_fwd(q, k, v, scale=0.05),
             ref_attention(q, k, v, scale=0.05), ATOL, RTOL)
    # 分数很大：online softmax 的 max 修正写错会在这里溢出
    q, k, v = make(1, 2, 300, 64)
    ck.close("large scores (q×20)", ext.flash_attn_fwd(q * 20, k, v), ref_attention(q * 20, k, v), ATOL, RTOL)
    # 参考实现语义自检：和 PyTorch 官方 SDPA 对比
    ck.close("ref vs F.sdpa causal (自检)", F.scaled_dot_product_attention(q, k, v, is_causal=True),
             ref_attention(q, k, v, causal=True), ATOL, RTOL)


def test_invalid(ck):
    q, k, v = make(1, 2, 16, 64)
    ck.expect_error("CPU tensor", lambda: ext.flash_attn_fwd(q.cpu(), k.cpu(), v.cpu()))
    ck.expect_error("D=256 超出 v0 限制", lambda: ext.flash_attn_fwd(*make(1, 1, 16, 256)))
    ck.expect_error("q/k 形状不同", lambda: ext.flash_attn_fwd(q, k[:, :1], v))
    ck.expect_error("3-D 输入", lambda: ext.flash_attn_fwd(q[0], k[0], v[0]))


# ---------------- 性能 ----------------
def perf():
    print("(baseline 是 PyTorch SDPA 的 fp32 路径；fp32 下官方 flash 后端不可用，用的是 efficient/math 后端)")
    for B, H, S, D, causal in [(4, 8, 1024, 64, False), (4, 8, 1024, 64, True), (1, 16, 4096, 64, True),
                               (2, 8, 2048, 128, False)]:
        q, k, v = make(B, H, S, D)
        flops = 4.0 * B * H * S * S * D * (0.5 if causal else 1.0)  # QKᵀ 和 PV 两个 GEMM
        bytes_min = 4 * B * H * S * D * 4  # 读 Q/K/V、写 O 各一次
        print(f"[B={B} H={H} S={S} D={D} causal={causal}]")
        report("flash_attn_fwd (你的)", benchmark(lambda a, b, c: ext.flash_attn_fwd(a, b, c, causal), q, k, v),
               bytes_min, flops)
        report("F.scaled_dot_product_attention",
               benchmark(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, is_causal=causal), q, k, v),
               bytes_min, flops)


if __name__ == "__main__":
    sections = [
        ("非 causal", test_noncausal),
        ("causal", test_causal),
        ("scale / 大分数 / 自检", test_misc),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
