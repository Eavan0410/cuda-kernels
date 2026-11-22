import torch
import my_ops

def test_correctness():
    for n in [1, 255, 256, 257, 1000, 1 << 26]: 
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        c = my_ops.vec_add(a, b)
        torch.testing.assert_close(c, a+b) 
        print(f"n={n}: OK")

def test_invalid_input():
    a = torch.randn(1000)     
    b = torch.randn(1000)
    try:
        my_ops.vec_add(a, b)
        print("FAIL: 应该报错但没有")
    except RuntimeError as e:
        print("OK, 正确地报错了:", e)

def benchmark(fn, a, b, warmup=5, iters=100):
    for _ in range(warmup):
        fn(a, b)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(a, b)
    end.record()
    end.synchronize()                                   
    return start.elapsed_time(end) / iters      

def test_performance():
    n = 1 << 26
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    bytes_moved = 3 * n * a.element_size()
    l4_peak_gbps = 300.0

    for name, fn in [("my_ops", my_ops.vec_add), ("torch", lambda x, y: x + y)]:
        ms = benchmark(fn, a, b)
        gbps = bytes_moved/(ms*1e6)
        print(f"{name:8s}: {ms*1000:8.1f} us, {gbps:6.1f} GB/s, {gbps / l4_peak_gbps * 100:5.1f}% of L4 peak")

if __name__ == "__main__":
    test_correctness()
    test_invalid_input()
    test_performance()
