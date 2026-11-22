# 归约计算-矩阵Softmax
内容：对MxN的**矩阵的每一行**求softmax

参考[sgemv](../../matmul/gemv/sgemv_k32.cu)，用一个warp负责一行(列)的计算。

注意，如果使用 `__shfl_down_sync`，warp归约计算最后的结果将汇总到第一个线程中，第一个线程要把这个数据搬运到s_mem，以供同一个warp中的其他线程使用。

可以使用 `__shfl_xor_sync`，这样每个线程的寄存器的 max_val 和 sum 都是最终的结果，就不用写到共享内存再读取了。

## L4 性能测试

在仓库根目录按说明用 `nvcc` 编译后，运行 `./build-l4/softmax_matrix` 查看行和列 Softmax 的耗时。
