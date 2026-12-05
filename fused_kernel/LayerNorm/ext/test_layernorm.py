"""
LayerNorm 的测试。

编译：python setup.py build_ext --inplace
运行：python test_layernorm.py               # 所有版本：精度 + 性能
      python test_layernorm.py --quick       # 只测精度
      python test_layernorm.py --version 3   # 只测 v3
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, clean_argv, report, run, selected_versions  # noqa: E402

import layernorm_ext  # noqa: E402

ATOL, RTOL = 1e-4, 1e-4
EPS = 1e-5


# ---------------- 参考实现：float64，两遍公式 ----------------
def ref_layernorm(x, weight, bias, eps=EPS):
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


def unaligned(t):
    """内容随机、起始地址偏移 4 字节（不再 16 字节对齐）的同形状张量。"""
    return torch.randn(t.numel() + 1, device="cuda")[1:].view_as(t)


def versions():
    x, w, b = make((2, 128))
    return selected_versions(lambda v: layernorm_ext.layer_norm(x, w, b, EPS, v), layernorm_ext.NUM_VERSIONS)


# ---------------- 精度测试 ----------------
def test_shapes(ck):
    shapes = [(3, 1), (1, 16), (2, 33), (4, 127),
              (9, 128), (1000, 128),   # v3 专用路径（N == 128），M 不是 8 的倍数 → 最后一个 block 有空 warp
              (7, 130),                # N % 4 == 2：相邻行交替对齐 / 不对齐，v2 两条路径混着走
              (8, 512), (16, 2048), (32, 4096), (4, 8192), (5, 10000), (2, 3, 768), (1000, 64)]
    for v in versions():
        print(f"  --- layernorm v{v} ---")
        for shape in shapes:
            x, w, b = make(shape)
            ck.close(f"v{v} shape {shape}", layernorm_ext.layer_norm(x, w, b, EPS, v),
                     ref_layernorm(x, w, b), ATOL, RTOL)


def test_eps_and_torch(ck):
    # 和 PyTorch 官方算子对一次（确认参考实现的语义没写错）
    x, w, b = make((8, 1024))
    ck.close("ref vs F.layer_norm (自检)", F.layer_norm(x, (1024,), w, b, EPS), ref_layernorm(x, w, b), ATOL, RTOL)
    for v in versions():
        for shape in [(8, 1024), (8, 128)]:
            x, w, b = make(shape)
            ck.close(f"v{v} eps=1e-6 {shape}", layernorm_ext.layer_norm(x, w, b, 1e-6, v),
                     ref_layernorm(x, w, b, 1e-6), ATOL, RTOL)


def test_stability(ck):
    for v in versions():
        # 均值≈1000、方差≈1：fp32 单遍 E[x²]-E[x]² 会大数相减丢精度
        # 容差放宽到 5e-3：正确的两遍 / Welford 也有 fp32 舍入；单遍 fp32 公式的误差是 1e-1 量级，照样会 FAIL
        for shape in [(16, 4096), (16, 128)]:
            x, w, b = make(shape)
            x = x + 1000.0
            ck.close(f"v{v} mean≈1000 {shape}", layernorm_ext.layer_norm(x, w, b, EPS, v),
                     ref_layernorm(x, w, b), 5e-3, 5e-3)
        # 常数行：方差为 0，输出应该等于 bias（var 被舍入成负数时会出 NaN）
        for shape in [(4, 300), (4, 128)]:
            x = torch.full(shape, 3.0, device="cuda")
            _, w, b = make(shape)
            ck.close(f"v{v} constant rows {shape}", layernorm_ext.layer_norm(x, w, b, EPS, v),
                     ref_layernorm(x, w, b), ATOL, RTOL)


def test_unaligned(ck):
    # float4 版本必须先判断对齐；不对齐时应走标量路径，而不是读错或崩
    for v in versions():
        for shape in [(9, 128), (7, 130), (4, 1024)]:
            x, w, b = make(shape)
            cases = [("x", unaligned(x), w, b), ("weight", x, unaligned(w), b), ("bias", x, w, unaligned(b))]
            for name, x_in, w_in, b_in in cases:
                ck.close(f"v{v} unaligned {name} {shape}", layernorm_ext.layer_norm(x_in, w_in, b_in, EPS, v),
                         ref_layernorm(x_in, w_in, b_in), ATOL, RTOL)


def test_invalid(ck):
    x, w, b = make((4, 16))
    ck.expect_error("CPU tensor", lambda: layernorm_ext.layer_norm(x.cpu(), w.cpu(), b.cpu()))
    ck.expect_error("float16", lambda: layernorm_ext.layer_norm(x.half(), w, b))
    ck.expect_error("weight 长度不对", lambda: layernorm_ext.layer_norm(x, w[:8], b))
    ck.expect_error("bias 长度不对", lambda: layernorm_ext.layer_norm(x, w, b[:8]))
    ck.expect_error("non-contiguous", lambda: layernorm_ext.layer_norm(torch.randn(16, 4, device="cuda").t(), w, b))
    ck.expect_error("version 越界", lambda: layernorm_ext.layer_norm(x, w, b, EPS, layernorm_ext.NUM_VERSIONS))


# ---------------- 性能 ----------------
def perf():
    # 形状选择：读 + 写的总字节数都在 ~100 MB 以上，远大于 L4 的 48 MB L2，
    # 否则热缓存计时测到的是 L2 带宽（会出现 >100% of BW 的假数字）
    for M, N in [(262144, 128), (4096, 4096), (32768, 768), (4096, 8192)]:
        x, w, b = make((M, N))
        bytes_moved = (2 * M * N + 2 * N) * 4  # 读 x + 写 out + 读 weight/bias
        print(f"[M={M}, N={N}]")
        for v in versions():
            report(f"LayerNorm v{v}", benchmark(layernorm_ext.layer_norm, x, w, b, EPS, v), bytes_moved)
        report("F.layer_norm", benchmark(lambda a, c, d: F.layer_norm(a, (N,), c, d, EPS), x, w, b), bytes_moved)


if __name__ == "__main__":
    sections = [
        ("各种形状（每个已实现版本）", test_shapes),
        ("eps / 参考实现自检", test_eps_and_torch),
        ("数值稳定性", test_stability),
        ("未对齐输入", test_unaligned),
        ("非法输入", test_invalid),
    ]
    sys.exit(run(sections, Checker(), perf, clean_argv()))
