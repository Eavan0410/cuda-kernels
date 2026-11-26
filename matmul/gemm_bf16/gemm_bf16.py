"""
BF16 GEMM（Triton）：C[M, N] = A[M, K] @ B[K, N]，输入 BF16，FP32 累加，输出 BF16。

kernel 由你自己写；wrapper（参数检查、grid、调用）和 autotune 配置已备好。
支持任意 stride（B 可以是转置后的非连续张量），M、N、K 不要求是 block 的整数倍。

grid 是一维的：一共 cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N) 个 program，每个 program 算 C 的一个
BLOCK_M × BLOCK_N 块。program 编号 → (块行, 块列) 的映射由你在 kernel 里决定（GROUP_SIZE_M 就用在这里）。

对照笔记：
  06 CUDA编程基础 §C.4「Tiling GEMM 骨架」         —— 同一套分块思路的 CUDA 写法（row/col 的算法 ↔ offs_m/offs_n）
  09 Chapter6-编译器 §6.4.2「Block Tiling」          —— BM×BN 分块、沿 K 以 BK 滑动、算术强度怎么算
  09 Chapter6-编译器 §6.4.7「不同 Shape 的切分策略」 —— 窄 M / 浅 K 时 block 大小怎么选（对应 autotune 的候选配置）
  03 前置基础-GPU硬件 §2「L2 Cache 全卡共享」        —— 下一轮 GROUP_SIZE_M 提高 L2 命中率的原理
  09 Chapter6-编译器 §1.1 / §2.2                     —— Triton 在 torch.compile / Inductor 里的位置
Triton 语法本身笔记里没有，对照 Triton 官方教程 03「Matrix Multiplication」。
"""
import torch
import triton
import triton.language as tl

# autotune 候选配置：第一次遇到某个 (M, N, K) 会逐个试跑，之后直接用最快的那个
CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=5, num_warps=2),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=5, num_warps=2),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
]


@triton.autotune(configs=CONFIGS, key=["M", "N", "K"])
@triton.jit
def gemm_bf16_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # ---- 1. 我是第几号 program → 负责 C 的第几块行、第几块列（先按行优先排，GROUP_SIZE_M 下一轮再用）----
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_N)          # C 每一「块行」有几块
    pid_m = ___1___
    pid_n = ___2___

    # ---- 2. 这一块涉及的行号、列号，以及第一块 A、B 的地址 ----
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)    # [BLOCK_M]：这一块覆盖 C 的哪几行
    offs_n = ___3___                                      # [BLOCK_N]：这一块覆盖 C 的哪几列
    offs_k = tl.arange(0, BLOCK_K)                        # [BLOCK_K]：K 方向第一段

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak   # [BLOCK_M, BLOCK_K]
    b_ptrs = ___4___                                                              # [BLOCK_K, BLOCK_N]

    # ---- 3. 沿 K 循环 + tl.dot（下一轮）----
    # ---- 4. 写回 C（下一轮）----


def gemm_bf16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not (a.is_cuda and b.is_cuda):
        raise RuntimeError("inputs must be CUDA tensors")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise RuntimeError("inputs must be bfloat16")
    if a.dim() != 2 or b.dim() != 2:
        raise RuntimeError("inputs must be 2-D")
    if a.shape[1] != b.shape[0]:
        raise RuntimeError("inner dims must match: A[M,K] @ B[K,N]")
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    if M == 0 or N == 0:
        return c
    if K == 0:
        return c.zero_()

    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)

    gemm_bf16_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
    )
    return c
