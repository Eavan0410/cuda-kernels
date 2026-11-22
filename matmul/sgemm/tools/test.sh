#!/bin/bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mkdir -p build-l4/benchmarks
nvcc -arch=sm_89 -O3 sgemm.cu -lcublas -o build-l4/sgemm

for ((i = 0; i <= 7; i++)); do
    if ((i == 0)); then
        echo "Testing cuBLAS..."
    else
        echo "Testing kernel ${i}..."
    fi
    ./build-l4/sgemm "$i" > "build-l4/benchmarks/test_kernel_${i}.log"
done
