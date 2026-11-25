"""
所有 ext/ 测试共用的小工具（边角料，不用改）：
  - GPU 峰值表：自动识别 3060 / L4 / 4090，算带宽利用率、算力利用率
  - benchmark：warmup + CUDA Event 计时
  - Checker：和 PyTorch 参考实现逐个对比，失败时打印第一个出错的位置，方便 debug

在测试文件里这样用：
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
    from bench_utils import Checker, benchmark, report, gpu_peaks
"""

import os
import re
import sys

import torch

# 官方规格（FP32 指 CUDA Core 标量算力，不含 Tensor Core）。
# 3060 Laptop 的算力随功耗墙 (TGP) 变化很大 —— P1 路线第 13 步要你自己核实。
# 也可以用环境变量覆盖：PEAK_BW_GBPS=300 PEAK_FP32_TFLOPS=30.3 python test_xxx.py
_PEAKS = [
    (r"3060", "RTX 3060 Laptop", 336.0, 12.7),
    (r"\bL4\b", "L4", 300.0, 30.3),
    (r"4090", "RTX 4090", 1008.0, 82.6),
]


def gpu_peaks():
    """返回 (gpu 名字, 峰值带宽 GB/s, 峰值 FP32 TFLOPS)。未知 GPU 时峰值为 None。"""
    name = torch.cuda.get_device_name()
    bw, tf = None, None
    for pattern, _, b, t in _PEAKS:
        if re.search(pattern, name):
            bw, tf = b, t
            break
    bw = float(os.environ.get("PEAK_BW_GBPS", bw or 0)) or None
    tf = float(os.environ.get("PEAK_FP32_TFLOPS", tf or 0)) or None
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


def print_gpu_header():
    name, bw, tf = gpu_peaks()
    bw_s = f"{bw:.0f} GB/s" if bw else "未知(设 PEAK_BW_GBPS)"
    tf_s = f"{tf:.1f} TFLOPS" if tf else "未知(设 PEAK_FP32_TFLOPS)"
    print(f"GPU: {name} | 峰值带宽 {bw_s} | FP32 峰值 {tf_s}")


def report(label, ms, bytes_moved=None, flops=None):
    """打印一行：耗时、有效带宽(及占峰值%)、算力(及占峰值%)。"""
    _, bw, tf = gpu_peaks()
    line = f"  {label:<28s} {ms * 1000:10.1f} us"
    if bytes_moved is not None:
        gbps = bytes_moved / (ms * 1e6)
        line += f" | {gbps:8.1f} GB/s"
        if bw:
            line += f" ({gbps / bw * 100:5.1f}% of BW)"
    if flops is not None:
        tflops = flops / (ms * 1e9)
        line += f" | {tflops:7.3f} TFLOPS"
        if tf:
            line += f" ({tflops / tf * 100:5.1f}% of FP32)"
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
    vs = implemented_versions(call, num_versions)
    if "--version" in argv:
        want = int(argv[argv.index("--version") + 1])
        vs = [v for v in vs if v == want]
    missing = [v for v in range(num_versions) if v not in implemented_versions(call, num_versions)]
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
