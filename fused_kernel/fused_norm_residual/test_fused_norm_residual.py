"""
Name: Eavan Chen   UNI: yc4941
Fused Residual Add + RMSNorm 的测试（边角料）。

编译：python setup.py build_ext --inplace
运行：python test_fused_norm_residual.py [--quick]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import fused_norm_residual_ext as ext  # noqa: E402

ATOL, RTOL = 1e-5, 1e-4
EPS = 1e-6


# ---------------- 参考实现：float64 ----------------
def ref_fused(x, residual, weight, eps=EPS):
    h = x.double() + residual.double()
    out = h * torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + eps) * weight.double()
    return out, h


# 不融合的 fp32 PyTorch 写法：add 一个 kernel + RMSNorm 若干 kernel，用来对比融合收益
def torch_unfused_fp32(x, residual, weight, eps=EPS):
    h = x + residual
    return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * weight, h


def make(shape):
    return (torch.randn(*shape, device="cuda"), torch.randn(*shape, device="cuda"),
            torch.randn(shape[-1], device="cuda"))


# ---------------- 精度测试 ----------------
def test_shapes(ck):
    shapes = [(3, 1), (1, 16), (2, 33), (4, 127), (8, 512), (16, 2048), (32, 4096),
              (5, 10000), (2, 3, 1536)]
    for shape in shapes:
        x, r, w = make(shape)
        x_copy, r_copy = x.clone(), r.clone()
        out, res_out = ext.fused_add_rmsnorm(x, r, w, EPS)
        ref_out, ref_res = ref_fused(x, r, w)
        ck.close(f"out          {shape}", out, ref_out, ATOL, RTOL)
        ck.close(f"residual_out {shape}", res_out, ref_res, 1e-6, 1e-6)
        # 这个接口不应该改动输入（原地版本留到接 vLLM 时再做）
        ck.close(f"x 未被改写   {shape}", x, x_copy, 0, 0)
        ck.close(f"residual 未被改写 {shape}", r, r_copy, 0, 0)


def test_invalid(ck):
    x, r, w = make((4, 16))
    ck.expect_error("CPU tensor", lambda: ext.fused_add_rmsnorm(x.cpu(), r.cpu(), w.cpu()))
    ck.expect_error("x/residual 形状不同", lambda: ext.fused_add_rmsnorm(x, r[:2], w))
    ck.expect_error("weight 长度不对", lambda: ext.fused_add_rmsnorm(x, r, w[:8]))


# ---------------- 性能 ----------------
def perf():
    for M, N in [(4096, 4096), (16384, 1536)]:
        x, r, w = make((M, N))
        # 融合后的理想访存：读 x、读 residual、写 out、写 residual_out、读 weight
        bytes_moved = (4 * M * N + N) * 4
        print(f"[M={M}, N={N}]  (GB/s 都按融合后的理想访存量算)")
        report("fused_add_rmsnorm (你的)", benchmark(ext.fused_add_rmsnorm, x, r, w), bytes_moved)
        report("PyTorch 不融合写法", benchmark(torch_unfused_fp32, x, r, w), bytes_moved)


if __name__ == "__main__":
    sections = [
        ("各种形状", test_shapes),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
