"""
moe_align_block_size 的测试（边角料，多版本）。

编译：python setup.py build_ext --inplace
运行：python test_moe_align.py [--quick] [--version k]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, benchmark_contest, clean_argv, report, run, selected_versions  # noqa: E402

import moe_align_ext as ext  # noqa: E402

GARBAGE = -7  # 输出先填这个值：kernel 漏写的位置会原样留下，测试就能发现


def probe(v):
    ext.moe_align_block_size(torch.zeros(2, 2, dtype=torch.int32, device="cuda"), 4, 16, v)


# ---------------- 参考实现（CPU，int64）----------------
def ref_align(topk_ids, E, BM):
    flat = topk_ids.flatten().long().cpu()
    numel = flat.numel()
    cnt = torch.bincount(flat, minlength=E)
    pad = (cnt + BM - 1) // BM * BM
    off = torch.zeros(E + 1, dtype=torch.long)
    off[1:] = torch.cumsum(pad, 0)
    maxp = numel + E * (BM - 1)
    sorted_ids = torch.full((maxp,), numel, dtype=torch.long)
    expert_ids = torch.full(((maxp + BM - 1) // BM,), -1, dtype=torch.long)
    order = torch.argsort(flat, stable=True)  # 按专家分组，组内槽位编号从小到大
    start = 0
    for e in range(E):
        c = int(cnt[e])
        sorted_ids[off[e]:off[e] + c] = order[start:start + c]
        expert_ids[off[e] // BM:off[e + 1] // BM] = e
        start += c
    return sorted_ids.int(), expert_ids.int(), cnt, off


def run_out(topk_ids, E, BM, v):
    numel = topk_ids.numel()
    maxp = numel + E * (BM - 1)
    opt = dict(dtype=torch.int32, device=topk_ids.device)
    s = torch.full((maxp,), GARBAGE, **opt)
    b = torch.full(((maxp + BM - 1) // BM,), GARBAGE, **opt)
    n = torch.full((1,), GARBAGE, **opt)
    ext.moe_align_block_size_out(topk_ids, E, BM, s, b, n, v)
    return s, b, n


def check(ck, tag, out, ref, E, v):
    s, b, n = (t.cpu() for t in out)
    rs, rb, cnt, off = ref
    ck.exact(f"{tag} num_tokens_post_pad", n, off[-1:].int())
    ck.exact(f"{tag} expert_ids", b, rb)
    if v == 0:  # v0：同一专家内部的顺序不固定，排序后再比
        s = s.clone()
        for e in range(E):
            seg = slice(int(off[e]), int(off[e] + cnt[e]))
            s[seg] = s[seg].sort().values
    ck.exact(f"{tag} sorted_token_ids", s, rs)


def routed(T, K, E):
    """模拟真实路由：每个 token 选 K 个不同的专家"""
    return torch.rand(T, E, device="cuda").topk(K, dim=-1).indices.int()


CASES = [  # (T, K, E, BM)
    (1, 1, 8, 16),
    (1, 8, 256, 64),      # decode：大部分专家是空的
    (7, 2, 8, 16),
    (64, 6, 60, 32),      # E 不是 2 的幂
    (33, 4, 16, 1),       # BM = 1：不补齐
    (256, 8, 256, 128),   # DeepSeek-V3 形状
    (4096, 8, 128, 64),
    (4096, 8, 256, 128),
]


def test_versions(ck):
    for v in selected_versions(probe, ext.NUM_VERSIONS):
        print(f"  --- v{v} ---")
        for T, K, E, BM in CASES:
            ids = routed(T, K, E)
            check(ck, f"v{v} T={T} K={K} E={E} BM={BM}", run_out(ids, E, BM, v), ref_align(ids, E, BM), E, v)
        # 负载极不均：所有槽位都去专家 3
        ids = torch.full((512, 1), 3, dtype=torch.int32, device="cuda")
        check(ck, f"v{v} all -> expert 3", run_out(ids, 64, 64, v), ref_align(ids, 64, 64), 64, v)
        # 大量空专家：只用前 1/4 的专家
        ids = torch.randint(0, 16, (300, 4), dtype=torch.int32, device="cuda")
        check(ck, f"v{v} only 16/64 experts used", run_out(ids, 64, 32, v), ref_align(ids, 64, 32), 64, v)
        # 返回新 tensor 的接口
        ids = routed(100, 8, 128)
        check(ck, f"v{v} allocating API", ext.moe_align_block_size(ids, 128, 64, v), ref_align(ids, 128, 64), 128, v)
        # 确定性：v1 起同一输入两次结果逐位相同
        if v >= 1:
            ids = routed(2048, 8, 256)
            a, b = run_out(ids, 256, 128, v)[0], run_out(ids, 256, 128, v)[0]
            ck.exact(f"v{v} deterministic", a, b)


def test_invalid(ck):
    ids = routed(4, 2, 8)
    ck.expect_error("CPU tensor", lambda: ext.moe_align_block_size(ids.cpu(), 8, 16))
    ck.expect_error("int64", lambda: ext.moe_align_block_size(ids.long(), 8, 16))
    ck.expect_error("1-D", lambda: ext.moe_align_block_size(ids.flatten(), 8, 16))
    ck.expect_error(f"E > {ext.MAX_EXPERTS}", lambda: ext.moe_align_block_size(ids, ext.MAX_EXPERTS + 1, 16))
    ck.expect_error("block_size = 0", lambda: ext.moe_align_block_size(ids, 8, 0))
    ck.expect_error("out buffer 太短",
                    lambda: ext.moe_align_block_size_out(ids, 8, 16, torch.empty(3, dtype=torch.int32, device="cuda"),
                                                         torch.empty(8, dtype=torch.int32, device="cuda"),
                                                         torch.empty(1, dtype=torch.int32, device="cuda")))
    ck.expect_error("version 越界", lambda: ext.moe_align_block_size(ids, 8, 16, 99))


def torch_align(ids, E, BM):
    """GPU 上的 PyTorch 写法（多个 kernel），只当速度参照"""
    flat = ids.flatten()
    cnt = torch.bincount(flat, minlength=E)
    pad = (cnt + BM - 1) // BM * BM
    order = torch.argsort(flat, stable=True)
    return order, torch.cumsum(pad, 0)


def perf():
    versions = selected_versions(probe, ext.NUM_VERSIONS)
    for T, K, E, BM in [(16, 8, 256, 64), (4096, 8, 256, 128), (16384, 8, 128, 64)]:
        ids = routed(T, K, E)
        numel = T * K
        maxp = numel + E * (BM - 1)
        bytes_moved = numel * 4 + maxp * 4 + (maxp // BM + 1) * 4
        print(f"[T={T}, K={K}, E={E}, BM={BM}]  (热缓存均值 | 冷缓存中位数)")
        for v in versions:
            report(f"moe_align v{v}", benchmark(ext.moe_align_block_size, ids, E, BM, v), bytes_moved)
            report(f"moe_align v{v} (contest)", benchmark_contest(ext.moe_align_block_size, ids, E, BM, v), bytes_moved)
        report("torch bincount+argsort", benchmark(torch_align, ids, E, BM), bytes_moved)


if __name__ == "__main__":
    sections = [("各版本精度", test_versions), ("非法输入", test_invalid)]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
