"""
BF16 → FP8（e4m3fn）按 token 分组动态量化的测试（边角料，多版本）。
需要 torch ≥ 2.1（有 torch.float8_e4m3fn）。

编译：python setup.py build_ext --inplace
运行：python test_fp8_quant.py [--quick] [--version k]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, benchmark_contest, clean_argv, report, run, selected_versions  # noqa: E402

import fp8_quant_ext as ext  # noqa: E402

FP8_MAX = 448.0
MIN_AMAX = 1e-10


def probe(v):
    ext.per_token_group_quant(torch.zeros(2, 128, dtype=torch.bfloat16, device="cuda"), 128, v)


# ---------------- 参考实现：fp32 ----------------
def ref_quant(x, G):
    M, K = x.shape
    xg = x.float().view(M, K // G, G)
    scale = xg.abs().amax(dim=-1).clamp(min=MIN_AMAX) / FP8_MAX
    q = (xg / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(M, K)
    return q, scale


def dequant(q, scale, G):
    M, K = q.shape
    return (q.float().view(M, K // G, G) * scale[..., None]).view(M, K)


def check(ck, tag, x, G, v):
    q, s = ext.per_token_group_quant(x, G, v)
    rq, rs = ref_quant(x, G)
    ck.exact(f"{tag} dtype", torch.tensor(q.dtype == torch.float8_e4m3fn), torch.tensor(True))
    ck.close(f"{tag} scales", s, rs, 0.0, 1e-6)
    # 和参考实现的反量化结果比：允许极少数元素因为舍入差 1 个 FP8 刻度
    ck.similar(f"{tag} dequant vs ref", dequant(q, s, G), dequant(rq, rs, G), min_cos=0.99999, min_sqnr_db=40.0)
    # 和原始输入比：e4m3 只有 3 位尾数，整体误差约 3%（SQNR 约 29 dB）
    ck.similar(f"{tag} dequant vs x", dequant(q, s, G), x.float(), min_cos=0.998, min_sqnr_db=25.0)


CASES = [  # (M, K, G)
    (1, 128, 128),
    (7, 256, 128),
    (3, 96, 32),
    (16, 2048, 64),
    (33, 7168, 128),      # DeepSeek-V3 hidden
    (5, 4096, 4096),      # G = K：按 token 量化
    (4096, 7168, 128),
]


def test_versions(ck):
    for v in selected_versions(probe, ext.NUM_VERSIONS):
        print(f"  --- v{v} ---")
        for M, K, G in CASES:
            x = torch.randn(M, K, device="cuda").bfloat16()
            check(ck, f"v{v} M={M} K={K} G={G}", x, G, v)
        # 全 0 的组：不能出 NaN，量化结果是 0
        x = torch.zeros(4, 256, dtype=torch.bfloat16, device="cuda")
        q, s = ext.per_token_group_quant(x, 128, v)
        ck.exact(f"v{v} zero groups -> q == 0", q.float(), torch.zeros(4, 256, device="cuda"))
        ck.close(f"v{v} zero groups scale", s, torch.full_like(s, MIN_AMAX / FP8_MAX), 0.0, 1e-6)
        # 离群值：组里有一个特别大的数，它必须正好映射到 ±448
        x = torch.randn(8, 512, device="cuda").bfloat16()
        x[:, 7] = 1e4
        x[:, 300] = -3e3
        q, s = ext.per_token_group_quant(x, 128, v)
        ck.exact(f"v{v} outlier -> +448", q[:, 7].float(), torch.full((8,), FP8_MAX, device="cuda"))
        ck.exact(f"v{v} outlier -> -448", q[:, 300].float(), torch.full((8,), -FP8_MAX, device="cuda"))
        check(ck, f"v{v} with outliers", x, 128, v)


def test_invalid(ck):
    x = torch.randn(4, 256, device="cuda").bfloat16()
    ck.expect_error("CPU tensor", lambda: ext.per_token_group_quant(x.cpu(), 128))
    ck.expect_error("float32", lambda: ext.per_token_group_quant(x.float(), 128))
    ck.expect_error("non-contiguous", lambda: ext.per_token_group_quant(x.t().contiguous().t(), 4))
    ck.expect_error("K % G != 0", lambda: ext.per_token_group_quant(x, 96))
    ck.expect_error("G 不是 8 的倍数", lambda: ext.per_token_group_quant(x, 4))
    ck.expect_error("version 越界", lambda: ext.per_token_group_quant(x, 128, 99))


def torch_quant(x, G):
    return ref_quant(x, G)


def perf():
    versions = selected_versions(probe, ext.NUM_VERSIONS)
    for M, K, G in [(16, 7168, 128), (4096, 7168, 128), (16384, 2048, 128)]:
        x = torch.randn(M, K, device="cuda").bfloat16()
        bytes_moved = M * K * 2 + M * K * 1 + M * (K // G) * 4  # 读 bf16 + 写 fp8 + 写 scale
        print(f"[M={M}, K={K}, G={G}]  (热缓存均值 | 冷缓存中位数)")
        for v in versions:
            report(f"fp8_quant v{v}", benchmark(ext.per_token_group_quant, x, G, v), bytes_moved)
            report(f"fp8_quant v{v} (contest)", benchmark_contest(ext.per_token_group_quant, x, G, v), bytes_moved)
        report("torch 写法（多个 kernel）", benchmark(torch_quant, x, G), bytes_moved)


if __name__ == "__main__":
    sections = [("各版本精度", test_versions), ("非法输入", test_invalid)]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
