"""
RMSNorm 的测试。

编译：python setup.py build_ext --inplace
运行：python test_rmsnorm.py [--quick]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import rmsnorm_ext  # noqa: E402

ATOL, RTOL = 1e-5, 1e-4
EPS = 1e-6


# ---------------- 参考实现：float64 ----------------
def ref_rmsnorm(x, weight, eps=EPS):
    x, w = x.double(), weight.double()
    ms = (x * x).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * w


# 性能对比用的 fp32 PyTorch 写法（就是 HuggingFace LlamaRMSNorm 的写法：多个小 kernel）
def torch_rmsnorm_fp32(x, weight, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def make(shape):
    return torch.randn(*shape, device="cuda"), torch.randn(shape[-1], device="cuda")


# ---------------- 精度测试 ----------------
def test_shapes(ck):
    shapes = [(3, 1), (1, 16), (2, 33), (4, 127), (9, 128), (8, 512), (16, 2048),
              (32, 4096),   # 7B 隐藏维度
              (8, 8192),    # 70B 隐藏维度
              (5, 10000), (2, 3, 1536), (1000, 64)]
    for shape in shapes:
        x, w = make(shape)
        expected = ref_rmsnorm(x, w)
        for version in range(rmsnorm_ext.NUM_VERSIONS):
            out = rmsnorm_ext.rms_norm(x, w, EPS, version)
            ck.close(f"v{version} shape {shape}", out, expected, ATOL, RTOL)


def test_unaligned(ck):
    x, w = make((9, 128))
    unaligned_x = torch.randn(x.numel() + 1, device="cuda")[1:].view_as(x)
    unaligned_w = torch.randn(w.numel() + 1, device="cuda")[1:]
    for x_in, w_in, name in [(unaligned_x, w, "input"), (x, unaligned_w, "weight")]:
        expected = ref_rmsnorm(x_in, w_in)
        for version in (2, 3):
            out = rmsnorm_ext.rms_norm(x_in, w_in, EPS, version)
            ck.close(f"v{version} unaligned {name}", out, expected, ATOL, RTOL)


def test_eps_and_scale(ck):
    x, w = make((8, 1024))
    ck.close("eps=1e-5", rmsnorm_ext.rms_norm(x, w, 1e-5), ref_rmsnorm(x, w, 1e-5), ATOL, RTOL)
    # 很小的输入：eps 对结果影响明显，eps 加错位置会在这里暴露
    x = x * 1e-3
    ck.close("small x (eps 起作用)", rmsnorm_ext.rms_norm(x, w, EPS), ref_rmsnorm(x, w), ATOL, RTOL)
    # 很大的输入
    x, w = make((8, 4096))
    x = x * 1e3
    ck.close("large x (×1e3)", rmsnorm_ext.rms_norm(x, w, EPS), ref_rmsnorm(x, w), ATOL, RTOL)
    if hasattr(torch.nn.functional, "rms_norm"):  # torch >= 2.4，自检参考实现语义
        x, w = make((8, 1024))
        ck.close("ref vs F.rms_norm (自检)", torch.nn.functional.rms_norm(x, (1024,), w, EPS),
                 ref_rmsnorm(x, w), ATOL, RTOL)


def test_invalid(ck):
    x, w = make((4, 16))
    ck.expect_error("CPU tensor", lambda: rmsnorm_ext.rms_norm(x.cpu(), w.cpu()))
    ck.expect_error("weight 长度不对", lambda: rmsnorm_ext.rms_norm(x, w[:8]))
    ck.expect_error("float16", lambda: rmsnorm_ext.rms_norm(x.half(), w))
    ck.expect_error("version 越界", lambda: rmsnorm_ext.rms_norm(x, w, version=rmsnorm_ext.NUM_VERSIONS))


# ---------------- 性能 ----------------
def perf():
    # 形状选择：读 + 写的总字节数都在 ~100 MB 以上，远大于 L4 的 48 MB L2，
    # 否则热缓存计时测到的是 L2 带宽（会出现 >100% of BW 的假数字）
    for M, N in [(262144, 128), (4096, 4096), (16384, 1536), (4096, 8192)]:
        x, w = make((M, N))
        bytes_moved = (2 * M * N + N) * 4  # 读 x + 写 out + 读 weight
        print(f"[M={M}, N={N}]")
        for version in range(rmsnorm_ext.NUM_VERSIONS):
            report(f"RMSNorm v{version}", benchmark(rmsnorm_ext.rms_norm, x, w, EPS, version),
                   bytes_moved)
        report("PyTorch 写法(多 kernel)", benchmark(torch_rmsnorm_fp32, x, w), bytes_moved)
        if hasattr(torch.nn.functional, "rms_norm"):
            report("F.rms_norm", benchmark(lambda a, b: torch.nn.functional.rms_norm(a, (N,), b, EPS), x, w),
                   bytes_moved)


if __name__ == "__main__":
    sections = [
        ("各种形状", test_shapes),
        ("未对齐输入与权重", test_unaligned),
        ("eps / 数值范围 / 自检", test_eps_and_scale),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
