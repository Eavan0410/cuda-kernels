"""
Name: Eavan Chen   UNI: yc4941
LayerNorm 的测试（边角料）。

编译：python setup.py build_ext --inplace
运行：python test_layernorm.py [--quick]
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, report, run  # noqa: E402

import layernorm_ext  # noqa: E402

ATOL, RTOL = 1e-4, 1e-4


# ---------------- 参考实现：float64，逐行公式 ----------------
def ref_layernorm(x, weight, bias, eps=1e-5):
    x, w, b = x.double(), weight.double(), bias.double()
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)  # 有偏方差（除以 N）
    return (x - mean) / torch.sqrt(var + eps) * w + b


def make(shape):
    N = shape[-1]
    x = torch.randn(*shape, device="cuda")
    w = torch.randn(N, device="cuda")
    b = torch.randn(N, device="cuda")
    return x, w, b


# ---------------- 精度测试 ----------------
def test_shapes(ck):
    shapes = [(3, 1), (1, 16), (2, 33), (4, 127), (8, 512), (16, 2048), (32, 4096),
              (4, 8192), (5, 10000), (2, 3, 768), (1000, 64)]
    for shape in shapes:
        x, w, b = make(shape)
        ck.close(f"shape {shape}", layernorm_ext.layer_norm(x, w, b, 1e-5), ref_layernorm(x, w, b), ATOL, RTOL)


def test_eps_and_torch(ck):
    x, w, b = make((8, 1024))
    ck.close("eps=1e-6", layernorm_ext.layer_norm(x, w, b, 1e-6), ref_layernorm(x, w, b, 1e-6), ATOL, RTOL)
    # 和 PyTorch 官方算子再对一次（确认参考实现的语义没写错）
    ck.close("ref vs F.layer_norm (自检)", F.layer_norm(x, (1024,), w, b, 1e-5), ref_layernorm(x, w, b), ATOL, RTOL)


def test_stability(ck):
    # 均值≈1000、方差≈1：单遍 E[x²]-E[x]² 会大数相减丢精度
    x, w, b = make((16, 4096))
    x = x + 1000.0
    # 容差放宽到 5e-3：正确的两遍算法也有 fp32 舍入；单遍公式的误差是 1e-1 量级，照样会 FAIL
    ck.close("mean≈1000 (大数相减)", layernorm_ext.layer_norm(x, w, b), ref_layernorm(x, w, b), 5e-3, 5e-3)
    # 常数行：方差为 0，输出应该等于 bias
    x = torch.full((4, 300), 3.0, device="cuda")
    _, w, b = make((4, 300))
    ck.close("constant rows (var=0)", layernorm_ext.layer_norm(x, w, b), ref_layernorm(x, w, b), ATOL, RTOL)


def test_invalid(ck):
    x, w, b = make((4, 16))
    ck.expect_error("CPU tensor", lambda: layernorm_ext.layer_norm(x.cpu(), w.cpu(), b.cpu()))
    ck.expect_error("weight 长度不对", lambda: layernorm_ext.layer_norm(x, w[:8], b))
    ck.expect_error("non-contiguous", lambda: layernorm_ext.layer_norm(torch.randn(16, 4, device="cuda").t(), w, b))


# ---------------- 性能 ----------------
def perf():
    for M, N in [(4096, 4096), (16384, 768), (1024, 8192)]:
        x, w, b = make((M, N))
        bytes_moved = (2 * M * N + 2 * N) * 4  # 读 x + 写 out + 读 weight/bias
        print(f"[M={M}, N={N}]")
        report("layernorm_ext.layer_norm", benchmark(layernorm_ext.layer_norm, x, w, b), bytes_moved)
        report("F.layer_norm", benchmark(lambda a, c, d: F.layer_norm(a, (N,), c, d), x, w, b), bytes_moved)


if __name__ == "__main__":
    sections = [
        ("各种形状", test_shapes),
        ("eps / 参考实现自检", test_eps_and_torch),
        ("数值稳定性", test_stability),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf))
