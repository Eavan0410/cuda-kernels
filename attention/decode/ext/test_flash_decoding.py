import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from bench_utils import Checker, benchmark, run  # noqa: E402

import flash_decoding_ext  # noqa: E402


HEAD_CONFIGS = [("Llama 3 8B", 32, 8), ("GQA group 6", 12, 2), ("Qwen2.5-7B", 28, 4)]


def make(batch, hq, hkv, tokens):
    options = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(batch, hq, 128, **options)
    k = torch.randn(batch, hkv, tokens, 128, **options)
    return q, k, torch.randn_like(k)


def reference(q, k, v):
    batch, hq, d = q.shape
    hkv = k.shape[1]
    query = q.reshape(batch, hkv, hq // hkv, d).double()
    prob = (query @ k.double().transpose(-2, -1) / math.sqrt(d)).softmax(dim=-1)
    return (prob @ v.double()).reshape_as(q).to(torch.bfloat16)


def test_decode(ck):
    for batch, hq, hkv, tokens, splits in [
        (1, 6, 1, 1, 1),
        (2, 12, 2, 131, 3),
        (1, 9, 3, 17, 17),
        (1, 12, 2, 8193, 29),
        (1, 32, 8, 513, 4),
        (1, 28, 4, 513, 4),
        (0, 6, 1, 17, 3),
    ]:
        q, k, v = make(batch, hq, hkv, tokens)
        if tokens == 131:
            k = k * 8  # Exercise rescaling across distant split maxima.
        expected = reference(q, k, v)
        for count in sorted({1, splits}):
            actual = flash_decoding_ext.decode(q, k, v, count)
            ck.close(f"B={batch}, Hq={hq}, Hkv={hkv}, T={tokens}, splits={count}",
                     actual, expected, 4e-3, 8e-3)
    q, k, v = make(1, 6, 1, 3)
    ck.expect_error("more splits than keys", lambda: flash_decoding_ext.decode(q, k, v, 4))


def perf():
    flashinfer_decode = None
    if "--flashinfer" in sys.argv:
        from flashinfer.decode import single_decode_with_kv_cache
        flashinfer_decode = single_decode_with_kv_cache

    for label, hq, hkv in HEAD_CONFIGS:
        for tokens in (512, 8192, 65536):
            q, k, v = make(1, hq, hkv, tokens)
            logical_bytes = (2 * q.numel() + k.numel() + v.numel()) * q.element_size()
            print(f"{label}, B=1, Hq={hq}, Hkv={hkv}, T={tokens}, BF16, warm cache")
            for splits in (1, 4, 8, 16, 32):
                if splits > (tokens + 63) // 64:
                    continue
                ms = benchmark(flash_decoding_ext.decode, q, k, v, splits)
                version = 0 if splits == 1 else 1
                effective_gbps = logical_bytes / (ms * 1e6)
                print(f"  v{version} splits={splits:2d}: {1000 * ms:.2f} us, "
                      f"{effective_gbps:.2f} effective GB/s")
            sdpa = benchmark(lambda: F.scaled_dot_product_attention(
                q.unsqueeze(2), k, v, enable_gqa=True))
            print(f"  PyTorch SDPA GQA: {1000 * sdpa:.2f} us")
            if flashinfer_decode is not None:
                fi_q, fi_k, fi_v = q[0], k[0], v[0]
                ms = benchmark(lambda: flashinfer_decode(fi_q, fi_k, fi_v, kv_layout="HND",
                                                         use_tensor_cores=True))
                print(f"  FlashInfer GQA (Tensor Cores): {1000 * ms:.2f} us")


if __name__ == "__main__":
    sys.exit(run([("GQA decode accuracy", test_decode)], Checker(), perf))
