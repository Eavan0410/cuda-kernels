"""
给 ncu 用的小脚本：只把某个算子的某个版本跑 2 次（第 1 次 warmup，第 2 次被 ncu 抓取）。

用法（在仓库根目录）：
  python tools/ncu_one.py reduce_sum 1
  python tools/ncu_one.py sgemm 2
  python tools/ncu_one.py topk_softmax 1
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXT_DIRS = {
    "vec_add": ROOT / "elementwise/vec_add/ext",
    "reduce_sum": ROOT / "reduction/reduce_sum&max/ext",
    "reduce_max": ROOT / "reduction/reduce_sum&max/ext",
    "sgemm": ROOT / "matmul/sgemm/ext",
    "flash_attn": ROOT / "fused_kernel/flashattention/ext",
    "topk_softmax": ROOT / "moe/topk_softmax/ext",
}


def main():
    op, ver = sys.argv[1], int(sys.argv[2])
    sys.path.insert(0, str(EXT_DIRS[op]))
    torch.backends.cuda.matmul.allow_tf32 = False

    if op == "vec_add":
        import vec_add_ext as ext
        a = torch.randn(1 << 26, device="cuda")
        b = torch.randn(1 << 26, device="cuda")
        call = lambda: ext.vec_add(a, b, ver)  # noqa: E731
    elif op in ("reduce_sum", "reduce_max"):
        import reduce_ext as ext
        x = torch.randn(1 << 26, device="cuda")
        fn = ext.reduce_sum if op == "reduce_sum" else ext.reduce_max
        call = lambda: fn(x, ver)  # noqa: E731
    elif op == "sgemm":
        import sgemm_ext as ext
        A = torch.randn(4096, 4096, device="cuda")
        B = torch.randn(4096, 4096, device="cuda")
        call = lambda: ext.matmul(A, B, ver)  # noqa: E731
    elif op == "flash_attn":
        import flashattention_ext as ext
        q, k, v = (torch.randn(4, 8, 1024, 64, device="cuda") for _ in range(3))
        call = lambda: ext.flash_attn_fwd(q, k, v, False, None, ver)  # noqa: E731
    elif op == "topk_softmax":
        import topk_ext as ext
        x = torch.randn(16384, 256, device="cuda").to(torch.bfloat16)
        call = lambda: ext.topk_softmax(x, 8, True, ver)  # noqa: E731
    else:
        raise SystemExit(f"unknown op {op}")

    call()
    torch.cuda.synchronize()
    call()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
