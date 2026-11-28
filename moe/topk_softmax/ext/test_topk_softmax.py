"""
MoE 路由 softmax + top-k 的测试（边角料，多版本）。

编译：python setup.py build_ext --inplace
运行：python test_topk_softmax.py [--quick] [--version k]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, benchmark_cold, clean_argv, report, run, selected_versions  # noqa: E402

import topk_ext  # noqa: E402

ATOL, RTOL = 1e-6, 1e-5


def probe(v):
    topk_ext.topk_softmax(torch.zeros(2, 8, device="cuda"), 2, True, v)


# ---------------- 参考实现：float64 softmax → top-k → 可选归一化 ----------------
# bf16 只有 8 位尾数，同一行里出现相同 logits 很常见 → 并列必须按「编号小的在前」排；
# torch.topk 不保证这一点，所以用 stable 降序排序：值相同的元素保持原来的先后（编号小的在前）
def ref_topk_softmax(logits, k, renormalize):
    p = torch.softmax(logits.double(), dim=-1)  # bf16 → double 是精确的，参考和 kernel 看到的是同一批数
    w, ids = torch.sort(p, dim=-1, descending=True, stable=True)
    w, ids = w[:, :k], ids[:, :k]
    if renormalize:
        w = w / w.sum(dim=-1, keepdim=True)
    return w, ids.int()


CASES = [  # (T, E, K)
    (1, 8, 2),
    (7, 16, 4),       # T 不是 WARPS_PER_BLOCK 的倍数
    (33, 60, 6),      # E 不是 32 的倍数
    (64, 64, 8),      # DeepSeek-V2-Lite / Qwen 类
    (100, 128, 8),
    (5, 160, 6),      # E 不是 2 的幂
    (256, 256, 8),    # DeepSeek-V3 的专家数，E 取到上限
    (3, 32, 32),      # K = E：全选
    (1000, 8, 1),
]


DTYPES = [torch.float32, torch.bfloat16]
DT = {torch.float32: "fp32", torch.bfloat16: "bf16"}


def test_versions(ck):
    for v in selected_versions(probe, topk_ext.NUM_VERSIONS):
        for dt in DTYPES:
            print(f"  --- v{v} {DT[dt]} ---")
            for T, E, K in CASES:
                for renorm in (True, False):
                    x = torch.randn(T, E, device="cuda").to(dt)
                    w, ids = topk_ext.topk_softmax(x, K, renorm, v)
                    rw, rids = ref_topk_softmax(x, K, renorm)
                    tag = f"v{v} {DT[dt]} T={T} E={E} K={K} renorm={int(renorm)}"
                    ck.exact(f"{tag} ids", ids, rids.to(ids.device))
                    ck.close(f"{tag} weights", w, rw, ATOL, RTOL)
            # 并列：所有 logits 相同时，应选编号最小的 K 个，权重都是 1/K（renorm）
            x = torch.zeros(4, 64, device="cuda", dtype=dt)
            w, ids = topk_ext.topk_softmax(x, 8, True, v)
            ck.exact(f"v{v} {DT[dt]} ties -> smallest ids", ids, torch.arange(8, device="cuda", dtype=torch.int32).expand(4, 8))
            ck.close(f"v{v} {DT[dt]} ties weights == 1/K", w, torch.full_like(w, 1 / 8), ATOL, RTOL)
            # 数值稳定性：不减 max 会溢出
            # bf16 在 1e4 附近的间距是 64 → 这组用例在 bf16 下会有大量并列，顺便查并列规则
            for shift in (1e4, -1e4):
                x = (torch.randn(16, 128, device="cuda") * 10 + shift).to(dt)
                w, ids = topk_ext.topk_softmax(x, 8, False, v)
                rw, rids = ref_topk_softmax(x, 8, False)
                ck.exact(f"v{v} {DT[dt]} logits ~{shift:+.0e} ids", ids, rids)
                ck.close(f"v{v} {DT[dt]} logits ~{shift:+.0e} weights", w, rw, ATOL, RTOL)
            # 起始地址不是 16 字节对齐（连续张量，但从第 1 个元素开始）：v1 必须退回逐个读，结果仍要对
            base = torch.randn(64 * 128 + 1, device="cuda").to(dt)
            x = base[1:].view(64, 128)
            w, ids = topk_ext.topk_softmax(x, 8, True, v)
            rw, rids = ref_topk_softmax(x, 8, True)
            ck.exact(f"v{v} {DT[dt]} misaligned base ids", ids, rids)
            ck.close(f"v{v} {DT[dt]} misaligned base weights", w, rw, ATOL, RTOL)
            # 输出类型：不论输入是什么，weights 固定 fp32、ids 固定 int32
            w, ids = topk_ext.topk_softmax(torch.randn(4, 64, device="cuda").to(dt), 4, True, v)
            ok = w.dtype == torch.float32 and ids.dtype == torch.int32
            ck.exact(f"v{v} {DT[dt]} out dtypes fp32/int32", torch.tensor(ok), torch.tensor(True))


def test_invalid(ck):
    x = torch.randn(4, 16, device="cuda")
    ck.expect_error("CPU tensor", lambda: topk_ext.topk_softmax(x.cpu(), 2))
    ck.expect_error("float16（只支持 fp32 / bf16）", lambda: topk_ext.topk_softmax(x.half(), 2))
    ck.expect_error("non-contiguous", lambda: topk_ext.topk_softmax(torch.randn(16, 4, device="cuda").t(), 2))
    ck.expect_error("1-D", lambda: topk_ext.topk_softmax(torch.randn(16, device="cuda"), 2))
    ck.expect_error("k > E", lambda: topk_ext.topk_softmax(x, 17))
    ck.expect_error("k = 0", lambda: topk_ext.topk_softmax(x, 0))
    ck.expect_error(f"k > {topk_ext.MAX_K}",
                    lambda: topk_ext.topk_softmax(torch.randn(4, 64, device="cuda"), topk_ext.MAX_K + 1))
    ck.expect_error(f"E > {topk_ext.MAX_EXPERTS}",
                    lambda: topk_ext.topk_softmax(torch.randn(4, topk_ext.MAX_EXPERTS + 1, device="cuda"), 2))
    ck.expect_error("version 越界", lambda: topk_ext.topk_softmax(x, 2, True, 99))


def torch_topk_softmax(x, k):
    w, ids = torch.topk(torch.softmax(x, dim=-1), k, dim=-1)
    return w / w.sum(dim=-1, keepdim=True), ids


def perf():
    versions = selected_versions(probe, topk_ext.NUM_VERSIONS)
    for T, E, K in [(64, 256, 8), (4096, 128, 8), (16384, 256, 8)]:
        for dt in DTYPES:
            x = torch.randn(T, E, device="cuda").to(dt)
            bytes_moved = T * E * x.element_size() + T * K * 8  # 读 logits 一次 + 写 weights / ids
            print(f"[T={T}, E={E}, K={K}, {DT[dt]}]  (热缓存均值 | 冷缓存中位数)")
            for v in versions:
                report(f"topk_softmax v{v}", benchmark(topk_ext.topk_softmax, x, K, True, v), bytes_moved)
                report(f"topk_softmax v{v} (cold)", benchmark_cold(topk_ext.topk_softmax, x, K, True, v), bytes_moved)
            report("torch softmax+topk+div", benchmark(torch_topk_softmax, x, K), bytes_moved)


if __name__ == "__main__":
    sections = [("各版本精度", test_versions), ("非法输入", test_invalid)]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
