"""
CUDA 扩展使用的共用基准测试与精度校验工具。
  - GPU 峰值表：自动识别 3060 / 40·50 系 / L4 / H20 / H100 / H200 / B200，算带宽利用率、算力利用率
  - benchmark：warmup + CUDA Event 计时（热缓存、取平均）
  - benchmark_cold：每次清 L2、取中位数（冷缓存口径）
  - Checker：和 PyTorch 参考实现逐个对比，失败时打印第一个出错的位置，方便 debug

在测试文件里这样用：
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
    from bench_utils import Checker, benchmark, report, gpu_peaks
"""

import math
import os
import re
import sys

import torch

# 官方规格（FP32 指 CUDA Core 标量算力，不含 Tensor Core）。
# 3060 Laptop 的算力随功耗上限 (TGP) 变化很大，表中数值应按设备的 TGP 验证。
# 也可以用环境变量覆盖：PEAK_BW_GBPS=300 PEAK_FP32_TFLOPS=30.3 python test_xxx.py
_PEAKS = [
    # (名字匹配, 显示名, 带宽 GB/s, FP32 TFLOPS, BF16 Tensor Core TFLOPS, FP8 Tensor Core TFLOPS)
    # Tensor Core 一律 dense、FP32 累加；None = 未核实或不支持（3060 是 Ampere，没有 FP8）
    # 按顺序匹配，更具体的名字放前面（H100 PCIe/NVL 在 H100 前；H20 用 \b 避免匹配到 H200）。
    # 数据中心卡
    (r"B200", "B200", 8000.0, 75.0, 2250.0, 4500.0),
    (r"H200", "H200", 4800.0, 67.0, 989.0, 1979.0),
    (r"H100.*PCIe", "H100 PCIe", 2000.0, 51.0, 756.0, 1513.0),
    (r"H100.*NVL", "H100 NVL", 3900.0, 60.0, 835.0, None),
    (r"H100", "H100 SXM", 3350.0, 67.0, 989.0, 1979.0),
    (r"\bH20\b", "H20 96GB", 4000.0, 44.0, 148.0, 296.0),
    (r"\bL4\b", "L4", 300.0, 30.3, 121.0, 242.5),
    # 消费级卡（BF16 只有 FP32 累加，峰值是 FP16 累加的一半）
    (r"5090", "RTX 5090", 1792.0, 104.8, 209.5, None),
    (r"5080", "RTX 5080", 960.0, 56.3, 112.6, None),
    (r"4090", "RTX 4090", 1008.0, 82.6, 165.2, 330.3),
    (r"4080", "RTX 4080", 716.8, 48.7, 97.5, None),
    (r"3060", "RTX 3060 Laptop", 336.0, 12.7, None, None),
]


def gpu_peaks(kind="fp32"):
    """返回 (gpu 名字, 峰值带宽 GB/s, 峰值算力 TFLOPS)。kind = "fp32" / "bf16" / "fp8"。未知时为 None。
    环境变量可覆盖：PEAK_BW_GBPS / PEAK_FP32_TFLOPS / PEAK_BF16_TFLOPS / PEAK_FP8_TFLOPS"""
    if kind not in ("fp32", "bf16", "fp8"):
        raise ValueError(f"kind 只能是 fp32 / bf16 / fp8，收到 {kind!r}")
    name = torch.cuda.get_device_name()
    bw, peaks = None, {"fp32": None, "bf16": None, "fp8": None}
    for pattern, _, b, t32, tbf16, tfp8 in _PEAKS:
        if re.search(pattern, name):
            bw, peaks = b, {"fp32": t32, "bf16": tbf16, "fp8": tfp8}
            break
    bw = float(os.environ.get("PEAK_BW_GBPS", bw or 0)) or None
    tf = float(os.environ.get(f"PEAK_{kind.upper()}_TFLOPS", peaks[kind] or 0)) or None
    return name, bw, tf


def benchmark(fn, *args, warmup=10, iters=100):
    """先 warmup，再用 CUDA Event 计时 iters 次，返回平均毫秒数。"""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


_L2_FLUSH = None


def benchmark_cold(fn, *args, warmup=10, iters=100):
    """冷缓存计时：每个样本前清 L2（写 256 MB 缓冲），单次调用用一对 CUDA Event，
    取 iters 个样本的中位数（毫秒）。比 benchmark() 慢且数字偏大，但更接近真实推理里数据不在 L2 的情况。"""
    global _L2_FLUSH
    if _L2_FLUSH is None:
        _L2_FLUSH = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        _L2_FLUSH.zero_()
        start.record()
        fn(*args)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    samples.sort()
    return samples[len(samples) // 2]


def print_gpu_header():
    name, bw, tf = gpu_peaks()
    bw_s = f"{bw:.0f} GB/s" if bw else "未知(设 PEAK_BW_GBPS)"
    tf_s = f"{tf:.1f} TFLOPS" if tf else "未知(设 PEAK_FP32_TFLOPS)"
    print(f"GPU: {name} | 峰值带宽 {bw_s} | FP32 峰值 {tf_s}")


def report(label, ms, bytes_moved=None, flops=None, kind="fp32"):
    """打印一行：耗时、有效带宽(及占峰值%)、算力(及占 kind 峰值%)。kind = "fp32" / "bf16" / "fp8"。"""
    _, bw, tf = gpu_peaks(kind)
    line = f"  {label:<28s} {ms * 1000:10.1f} us"
    if bytes_moved is not None:
        gbps = bytes_moved / (ms * 1e6)
        line += f" | {gbps:8.1f} GB/s"
        if bw:
            line += f" ({gbps / bw * 100:5.1f}% of BW)"
            if gbps > bw:
                line += "  ⚠ 超过显存峰值：数据多半留在 L2 里，这个数不能当 DRAM 带宽用"
    if flops is not None:
        tflops = flops / (ms * 1e9)
        line += f" | {tflops:7.3f} TFLOPS"
        if tf:
            line += f" ({tflops / tf * 100:5.1f}% of {kind.upper()})"
    print(line)


class Checker:
    """收集每个测试用例的 PASS/FAIL；失败时打印第一个错误位置，最后给出汇总。"""

    def __init__(self):
        self.n_total = 0
        self.n_fail = 0

    def close(self, tag, out, ref, atol, rtol):
        self.n_total += 1
        ok, msg = True, ""
        if out.shape != ref.shape:
            ok, msg = (
                False,
                f"shape 不同: out {tuple(out.shape)} vs ref {tuple(ref.shape)}",
            )
        else:
            o = out.detach().double()
            r = ref.detach().double().to(o.device)
            if o.numel() == 0:
                max_abs = 0.0
            else:
                diff = (o - r).abs()
                max_abs = diff.max().item()
                bad = ~(diff <= atol + rtol * r.abs())  # NaN 也会被算作 bad
                if bad.any():
                    ok = False
                    idx = tuple(bad.nonzero()[0].tolist())
                    msg = (
                        f"首个错误位置 {idx}: out={o[idx].item():.6g} ref={r[idx].item():.6g} "
                        f"| 错误个数 {int(bad.sum())}/{o.numel()}"
                    )
            msg = f"max_abs_err={max_abs:.2e}" + ("  " + msg if msg else "")
        print(f"  [{'PASS' if ok else 'FAIL'}] {tag:<44s} {msg}")
        if not ok:
            self.n_fail += 1
        return ok

    def exact(self, tag, out, ref):
        """逐位相同（torch.equal）：批不变 / 确定性测试用，不允许任何误差。"""
        self.n_total += 1
        ref = ref.to(out.device)
        ok = out.shape == ref.shape and out.dtype == ref.dtype and torch.equal(out, ref)
        msg = ""
        if not ok:
            if out.shape != ref.shape or out.dtype != ref.dtype:
                msg = f"shape/dtype 不同: {tuple(out.shape)} {out.dtype} vs {tuple(ref.shape)} {ref.dtype}"
            else:
                diff = (out.double() - ref.double()).abs()
                n_bad = int((out != ref).sum())
                idx = tuple((out != ref).nonzero()[0].tolist())
                msg = f"{n_bad}/{out.numel()} 个元素不同，首个 {idx}，max_abs_diff={diff.max().item():.3e}"
        print(f"  [{'PASS' if ok else 'FAIL'}] {tag:<44s} {'bitwise equal' if ok else msg}")
        if not ok:
            self.n_fail += 1
        return ok

    def similar(self, tag, out, ref, min_cos=0.9999, min_sqnr_db=30.0):
        """余弦相似度 + SQNR（信噪比，dB）：FP8 / 低精度整体误差用。
        SQNR = 10·log10(‖ref‖² / ‖out − ref‖²)；30 dB ≈ 相对误差 3%，40 dB ≈ 1%。"""
        self.n_total += 1
        if out.shape != ref.shape:
            print(f"  [FAIL] {tag:<44s} shape 不同: out {tuple(out.shape)} vs ref {tuple(ref.shape)}")
            self.n_fail += 1
            return False
        o = out.detach().double().flatten()
        r = ref.detach().double().flatten().to(o.device)
        finite = bool(torch.isfinite(o).all())
        cos = torch.nn.functional.cosine_similarity(o, r, dim=0).item() if finite else float("nan")
        noise = ((o - r) ** 2).sum().item()
        signal = (r ** 2).sum().item()
        sqnr = float("inf") if noise == 0 else 10 * math.log10(max(signal, 1e-300) / noise)
        ok = finite and cos >= min_cos and sqnr >= min_sqnr_db
        print(f"  [{'PASS' if ok else 'FAIL'}] {tag:<44s} cos={cos:.6f} SQNR={sqnr:.1f} dB"
              f"{'' if finite else '  (有 NaN/Inf)'}")
        if not ok:
            self.n_fail += 1
        return ok

    def expect_error(self, tag, fn):
        """非法输入应当被 bindings.cpp 里的 TORCH_CHECK 拦截。"""
        self.n_total += 1
        try:
            fn()
        except RuntimeError as e:
            first = str(e).strip().splitlines()[0]
            print(f"  [PASS] {tag:<44s} 正确报错: {first[:70]}")
            return True
        print(f"  [FAIL] {tag:<44s} 应该报错但没有")
        self.n_fail += 1
        return False

    @property
    def all_passed(self):
        return self.n_fail == 0

    def summary(self):
        print(f"\n精度汇总: {self.n_total - self.n_fail}/{self.n_total} 通过")
        return 0 if self.all_passed else 1


def run(sections, checker, perf_fn, argv=None):
    """统一的 main：先跑精度；全部通过才跑性能（--quick 跳过性能）。"""
    argv = sys.argv[1:] if argv is None else argv
    torch.manual_seed(0)
    print_gpu_header()
    for title, fn in sections:
        print(f"\n=== {title} ===")
        fn(checker)
    code = checker.summary()
    if "--quick" in argv:
        return code
    if checker.all_passed:
        print("\n=== 性能 ===")
        perf_fn()
    else:
        print("精度没过，先不跑性能（先精度后性能）。")
    return code


# ---------------- 越界读检测：把输入放进一块填满 NaN 的更大显存里 ----------------
def poison_copy(t, pad=128, mode="flat"):
    """返回和 t 数值相同的张量，但它周围的显存全是 NaN。kernel 只要读到范围外的数据，结果就会变成 NaN。
    专门抓 Triton 里 tl.load(..., mask=...) 漏写 other=0.0、或 mask 写错的 bug。
      mode="flat"：整块数据前后各补 pad 个 NaN，返回连续张量（适合要求 contiguous 的 kernel）
      mode="rows"：只用于 2-D，每行右边补 pad 个 NaN、下面再补一行，返回非连续视图（stride(0) = 列数 + pad），
                   能抓到「列方向越界」——按行宽读多了的错误
    只适用于浮点类型。"""
    nan = float("nan")
    if mode == "flat":
        buf = torch.full((t.numel() + 2 * pad,), nan, dtype=t.dtype, device=t.device)
        view = buf[pad:pad + t.numel()].view(t.shape)
    elif mode == "rows":
        if t.dim() != 2:
            raise ValueError("mode='rows' 只支持 2-D 张量")
        r, c = t.shape
        buf = torch.full((r + 1, c + pad), nan, dtype=t.dtype, device=t.device)
        view = buf[:r, :c]
    else:
        raise ValueError(f"unknown mode {mode}")
    view.copy_(t)
    return view

# ---------------- 多版本工具（各 test 共用） ----------------
def implemented_versions(call, num_versions):
    """call(v) 用一个小输入跑版本 v；抛 "not implemented" 的算没写，其余异常照常抛出。"""
    vs = []
    for v in range(num_versions):
        try:
            call(v)
            vs.append(v)
        except RuntimeError as e:
            if "not implemented" not in str(e):
                raise
    return vs


def selected_versions(call, num_versions, argv=None):
    """已实现的版本；命令行带 --version k 时只保留 k。"""
    argv = sys.argv[1:] if argv is None else argv
    all_vs = implemented_versions(call, num_versions)
    vs = all_vs
    if "--version" in argv:
        want = int(argv[argv.index("--version") + 1])
        vs = [v for v in vs if v == want]
    missing = [v for v in range(num_versions) if v not in all_vs]
    if missing:
        print(f"  [SKIP] v{missing} 还没实现")
    return vs


def clean_argv(argv=None):
    """把 --version k 从参数里去掉，只留给 run() 判断 --quick。"""
    argv = sys.argv[1:] if argv is None else argv
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == "--version":
            skip = True
            continue
        out.append(a)
    return out
