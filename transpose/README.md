# 矩阵转置

## 如何优化**全局内存**的访问？
1. **尽量合并访问**，即连续的线程读取连续的内存，且尽量让访问的全局内存的首地址是32字节（一次数据传输处理的数据量）的倍数；
2. 如果不能同时合并读取和写入，则应该**尽量做到合并写入**，因为编译器如果能判断一个全局内存变量在核函数内是只可读的，会自动调用 `__ldg()` 读取全局内存，从而对数据进行缓存，缓解非合并访问带来的影响，但这只对读取有效，写入则没有类似的函数。另外，对于开普勒架构和麦克斯韦架构，需要**显式**的使用 `__ldg()` 函数，例如 `B[ny * N + nx] = __ldg(&A[nx * N + ny])`。

针对全局内存进行优化，差异如下：
1. device_transpose_v0：读操作是合并的，写操作是不合并的
2. device_transpose_v1：读操作是不合并的，写操作是合并的，速度提升
3. device_transpose_v2：读操作是不合并的，写操作是合并的，并显式地使用 `__ldg`，速度提升了（不清楚原因，按理说2、3性能应该保持一致）

## 如何利用**共享内存**优化矩阵转置？

<div align=center>
<img src="./assets/sharedMem.png" width = "800"/>
</div>

利用 shared_memory 优化 transpose：
1. device_transpose_v3：利用共享内存中转，读操作和写操作都是合并的，但是**存在 bank conflict**
2. device_transpose_v4：对**共享内存做padding**，解决 bank conflict
3. device_transpose_v5：使用 **swizzling** 解决 bank conflict，不需要对共享内存做 padding

## L4 性能测试

这是 wip 上的独立 CUDA 练习。从仓库根目录编译并运行，程序会校验转置结果并打印各版本耗时。

```bash
mkdir -p build-l4
nvcc -O3 -arch=sm_89 transpose/transpose.cu -o build-l4/transpose
./build-l4/transpose
```

## 参考 
1. [CUDA笔记-内存合并访问](https://zhuanlan.zhihu.com/p/641639133)
2. [CUDA内存访问](https://zhuanlan.zhihu.com/p/632244210)
3. [CUDA:矩阵转置的GPU实现(Share Memory)](https://blog.csdn.net/m0_46197553/article/details/125646380)
4. [[CUDA 学习笔记] 矩阵转置算子优化](https://blog.csdn.net/LostUnravel/article/details/137613493)
5. [GPU的矩阵转置优化(transpose)](https://blog.csdn.net/feng__shuai/article/details/114630831)
6. [CUDA-Shared-Memory-Swizzling](https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/#CUDA-Shared-Memory-Swizzling)
7. [关于 Bank Conflict 与 Swizzle](https://zhuanlan.zhihu.com/p/11132414477)
