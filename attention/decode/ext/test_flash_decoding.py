import argparse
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


def test_decode(ck, versions):
    for batch, hq, hkv, tokens, splits in [
        (1, 6, 1, 1, 1),
        (2, 12, 2, 131, 3),
        (1, 9, 3, 17, 17),
        (1, 12, 2, 8193, 29),
        (1, 32, 8, 513, 4),
        (1, 28, 4, 513, 4),
        (2, 18, 2, 137, 3),
        (0, 6, 1, 17, 3),
    ]:
        q, k, v = make(batch, hq, hkv, tokens)
        if tokens == 131:
            k = k * 8  # Exercise rescaling across distant split maxima.
        expected = reference(q, k, v)
        for version in versions:
            if version == 1 and splits == 1:
                continue
            counts = (
                (1,)
                if version == 0
                else (splits,) if version == 1 else sorted({1, splits})
            )
            for count in counts:
                actual = flash_decoding_ext.decode(
                    q, k, v, splits=count, version=version
                )
                ck.close(
                    f"v{version}, B={batch}, Hq={hq}, Hkv={hkv}, T={tokens}, splits={count}",
                    actual,
                    expected,
                    4e-3,
                    8e-3,
                )
    q, k, v = make(1, 7, 1, 131)

    def offset_copy(tensor):
        view = tensor.new_empty(tensor.numel() + 1)[1:].view_as(tensor)
        return view.copy_(tensor)

    for version in versions:
        if version in (2, 3):
            expected = reference(q, k, v)
            actual = flash_decoding_ext.decode(
                offset_copy(q),
                offset_copy(k),
                offset_copy(v),
                splits=3,
                version=version,
            )
            ck.close(
                f"v{version} unaligned contiguous inputs", actual, expected, 4e-3, 8e-3
            )
    q, k, v = make(1, 6, 1, 3)
    ck.expect_error(
        "more splits than keys", lambda: flash_decoding_ext.decode(q, k, v, 4)
    )
    ck.expect_error(
        "v0 with multiple splits", lambda: flash_decoding_ext.decode(q, k, v, 2, 0)
    )
    ck.expect_error(
        "v1 with one split", lambda: flash_decoding_ext.decode(q, k, v, 1, 1)
    )
    ck.expect_error(
        "unsupported version",
        lambda: flash_decoding_ext.decode(
            q, k, v, version=flash_decoding_ext.NUM_VERSIONS
        ),
    )
    q, k, v = make(1, 6, 1, 0)
    ck.expect_error("empty KV sequence", lambda: flash_decoding_ext.decode(q, k, v))


def perf(versions, use_flashinfer):
    flashinfer_decode = None
    if use_flashinfer:
        from flashinfer.decode import single_decode_with_kv_cache

        flashinfer_decode = single_decode_with_kv_cache

    for label, hq, hkv in HEAD_CONFIGS:
        for tokens in (512, 8192, 65536):
            q, k, v = make(1, hq, hkv, tokens)
            logical_bytes = (2 * q.numel() + k.numel() + v.numel()) * q.element_size()
            print(f"{label}, B=1, Hq={hq}, Hkv={hkv}, T={tokens}, BF16, warm cache")
            for version in versions:
                split_counts = (
                    (1,)
                    if version == 0
                    else (4, 8, 16, 32) if version == 1 else (1, 4, 8, 16, 32)
                )
                for splits in split_counts:
                    if splits > (tokens + 63) // 64:
                        continue
                    ms = benchmark(flash_decoding_ext.decode, q, k, v, splits, version)
                    effective_gbps = logical_bytes / (ms * 1e6)
                    print(
                        f"  v{version} splits={splits:2d}: {1000 * ms:.2f} us, "
                        f"{effective_gbps:.2f} effective GB/s"
                    )
            sdpa = benchmark(
                lambda: F.scaled_dot_product_attention(
                    q.unsqueeze(2), k, v, enable_gqa=True
                )
            )
            print(f"  PyTorch SDPA GQA: {1000 * sdpa:.2f} us")
            if flashinfer_decode is not None:
                fi_q, fi_k, fi_v = q[0], k[0], v[0]
                ms = benchmark(
                    lambda: flashinfer_decode(
                        fi_q, fi_k, fi_v, kv_layout="HND", use_tensor_cores=True
                    )
                )
                print(f"  FlashInfer GQA (Tensor Cores): {1000 * ms:.2f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--version", type=int, choices=range(flash_decoding_ext.NUM_VERSIONS)
    )
    parser.add_argument("--flashinfer", action="store_true")
    args = parser.parse_args()
    versions = (
        range(flash_decoding_ext.NUM_VERSIONS)
        if args.version is None
        else (args.version,)
    )
    sections = [("GQA decode accuracy", lambda ck: test_decode(ck, versions))]
    sys.exit(
        run(
            sections,
            Checker(),
            lambda: perf(versions, args.flashinfer),
            ["--quick"] if args.quick else [],
        )
    )
