"""
Name: Eavan Chen   UNI: yc4941
PagedAttention（decode，FP32，简化 cache 布局）的测试（边角料）。

编译：python setup.py build_ext --inplace
运行：python test_pageattention.py [--quick]

测试数据的两个小心机：
  1. 物理块号是随机打乱的：block_tables 写错（比如直接用逻辑块号）一定会 FAIL
  2. 所有"不该读"的位置（最后一个块里 t >= seq_len 的槽位、没分配出去的物理块）都填 NaN：
     多读一个位置，softmax 就会变成 NaN
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import pageattention_ext as ext  # noqa: E402

ATOL, RTOL = 1e-4, 1e-4
torch.backends.cuda.matmul.allow_tf32 = False


def build_cache(seq_lens, num_heads, num_kv_heads, head_size, block_size, extra_blocks=3):
    """按 vLLM 的思路造一个分页 KV cache，返回 query / key_cache / value_cache / block_tables / seq_lens。"""
    dev = "cuda"
    blocks_per_seq = [math.ceil(L / block_size) for L in seq_lens]
    max_blocks = max(blocks_per_seq)
    num_blocks = sum(blocks_per_seq) + extra_blocks

    shape = (num_blocks, block_size, num_kv_heads, head_size)
    key_cache = torch.full(shape, float("nan"), device=dev)
    value_cache = torch.full(shape, float("nan"), device=dev)

    perm = torch.randperm(num_blocks).tolist()  # 物理块随机分配
    block_tables = torch.zeros(len(seq_lens), max_blocks, dtype=torch.int32)
    cursor = 0
    for s, L in enumerate(seq_lens):
        for b in range(blocks_per_seq[s]):
            phys = perm[cursor]
            cursor += 1
            block_tables[s, b] = phys
            n_valid = min(block_size, L - b * block_size)  # 这个块里真正有数据的槽位
            key_cache[phys, :n_valid] = torch.randn(n_valid, num_kv_heads, head_size, device=dev)
            value_cache[phys, :n_valid] = torch.randn(n_valid, num_kv_heads, head_size, device=dev)
        # block_tables 里没用到的表项填一个"没分配出去的"物理块（里面全是 NaN）
        block_tables[s, blocks_per_seq[s]:] = perm[-1]

    query = torch.randn(len(seq_lens), num_heads, head_size, device=dev)
    return (query, key_cache, value_cache, block_tables.to(dev),
            torch.tensor(seq_lens, dtype=torch.int32, device=dev))


# ---------------- 参考实现：float64，逐序列把分页的 K/V 拼回连续再算 ----------------
def gather_kv(cache, block_tables, s, L, block_size):
    n_blocks = math.ceil(L / block_size)
    phys = block_tables[s, :n_blocks].long()
    return cache[phys].reshape(-1, cache.shape[2], cache.shape[3])[:L]  # [L, num_kv_heads, D]


def ref_paged_attention(query, key_cache, value_cache, block_tables, seq_lens, scale=None):
    num_seqs, num_heads, D = query.shape
    num_kv_heads, block_size = key_cache.shape[2], key_cache.shape[1]
    group = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(D) if scale is None else scale
    out = torch.empty(num_seqs, num_heads, D, dtype=torch.float64, device=query.device)
    for s in range(num_seqs):
        L = int(seq_lens[s])
        k = gather_kv(key_cache, block_tables, s, L, block_size).double()
        v = gather_kv(value_cache, block_tables, s, L, block_size).double()
        k = k.repeat_interleave(group, dim=1)  # GQA：kv 头复制给对应的 query 头 → [L, H, D]
        v = v.repeat_interleave(group, dim=1)
        q = query[s].double()                                  # [H, D]
        logits = torch.einsum("hd,lhd->hl", q, k) * scale      # [H, L]
        p = torch.softmax(logits, dim=-1)
        out[s] = torch.einsum("hl,lhd->hd", p, v)
    return out


# ---------------- 精度测试 ----------------
CONFIGS = [
    # (seq_lens, num_heads, num_kv_heads, head_size, block_size, 说明)
    ([1], 1, 1, 64, 16, "单序列 L=1"),
    ([1, 15, 16, 17], 8, 8, 128, 16, "MHA，块边界附近"),
    ([100, 513, 1000], 32, 8, 128, 16, "GQA 4:1，长短混合"),
    ([33, 64, 7], 16, 2, 64, 32, "GQA 8:1，block_size=32"),
    ([2048], 4, 4, 128, 16, "长序列 2048"),
]


def test_configs(ck):
    for seq_lens, H, KVH, D, bs, note in CONFIGS:
        args = build_cache(seq_lens, H, KVH, D, bs)
        ck.close(f"{note}", ext.paged_attention(*args), ref_paged_attention(*args), ATOL, RTOL)


def test_misc(ck):
    args = build_cache([50, 70], 8, 8, 64, 16)
    ck.close("custom scale=0.05", ext.paged_attention(*args, scale=0.05),
             ref_paged_attention(*args, scale=0.05), ATOL, RTOL)
    # 参考实现自检：所有序列等长、物理块按顺序排时，应和普通 SDPA 一致
    q, kc, vc, bt, sl = build_cache([64, 64], 4, 4, 64, 16, extra_blocks=0)
    ref = ref_paged_attention(q, kc, vc, bt, sl)
    k = torch.stack([gather_kv(kc, bt, s, 64, 16) for s in range(2)]).transpose(1, 2)  # [S, H, L, D]
    v = torch.stack([gather_kv(vc, bt, s, 64, 16) for s in range(2)]).transpose(1, 2)
    sdpa = F.scaled_dot_product_attention(q[:, :, None, :], k, v)[:, :, 0, :]
    ck.close("ref vs F.sdpa (自检)", sdpa, ref, ATOL, RTOL)


def test_invalid(ck):
    q, kc, vc, bt, sl = build_cache([20], 8, 8, 64, 16)
    ck.expect_error("CPU tensor", lambda: ext.paged_attention(q.cpu(), kc, vc, bt, sl))
    ck.expect_error("block_tables 不是 int32", lambda: ext.paged_attention(q, kc, vc, bt.long(), sl))
    ck.expect_error("num_heads 不是 kv 头的整数倍", lambda: ext.paged_attention(q[:, :6], kc[:, :, :4].contiguous(),
                                                                          vc[:, :, :4].contiguous(), bt, sl))
    ck.expect_error("seq_len 超出 block_tables 容量",
                    lambda: ext.paged_attention(q, kc, vc, bt, torch.tensor([999], dtype=torch.int32, device="cuda")))


# ---------------- 性能 ----------------
def torch_gather_sdpa(query, key_cache, value_cache, block_tables, seq_len, block_size, group):
    """fp32 baseline：先把分页 K/V gather 成连续张量，再调 SDPA（要求所有序列等长）。"""
    n_blocks = math.ceil(seq_len / block_size)
    phys = block_tables[:, :n_blocks].long()                              # [S, nb]
    k = key_cache[phys].flatten(1, 2)[:, :seq_len].transpose(1, 2)        # [S, KVH, L, D]
    v = value_cache[phys].flatten(1, 2)[:, :seq_len].transpose(1, 2)
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    return F.scaled_dot_product_attention(query[:, :, None, :], k, v)[:, :, 0, :]


def perf():
    for num_seqs, L, H, KVH, D, bs in [(32, 1024, 32, 8, 128, 16), (8, 4096, 32, 8, 128, 16)]:
        q, kc, vc, bt, sl = build_cache([L] * num_seqs, H, KVH, D, bs, extra_blocks=0)
        # decode 是带宽 bound：主要时间花在把 K/V 从显存读出来
        bytes_moved = (2 * num_seqs * L * KVH * D + 2 * num_seqs * H * D) * 4
        flops = 4.0 * num_seqs * H * L * D
        print(f"[num_seqs={num_seqs} L={L} H={H} KVH={KVH} D={D} block_size={bs}]")
        report("paged_attention (你的)", benchmark(ext.paged_attention, q, kc, vc, bt, sl), bytes_moved, flops)
        report("gather + SDPA (PyTorch)",
               benchmark(lambda: torch_gather_sdpa(q, kc, vc, bt, L, bs, H // KVH)), bytes_moved, flops)


if __name__ == "__main__":
    sections = [
        ("各种配置（MHA / GQA / 块边界 / 长序列）", test_configs),
        ("scale / 参考实现自检", test_misc),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
