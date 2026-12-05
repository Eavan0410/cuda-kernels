#!/usr/bin/env bash
# 在 L4 上：编译所有 CUDA ext → 运行各算子的测试→ 用 Nsight Compute 分析三个代表性 kernel。
# 用法（仓库根目录，conda env hw 已激活）：
#   bash tools/run_all_l4.sh            # 全部
#   bash tools/run_all_l4.sh --no-ncu   # 跳过 ncu
# 结果写到 results/L4/*.txt
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/results/L4"
mkdir -p "$OUT"
cd "$ROOT"

# 名字|目录|测试脚本|是否需要 setup.py 编译（yes / no）
EXTS=(
  "vec_add|elementwise/vec_add/ext|test_vec_add.py|yes"
  "sum|reduction/sum/ext|test_sum.py|yes"
  "max|reduction/max/ext|test_max.py|yes"
  "sgemm|matmul/sgemm/ext|test_sgemm.py|yes"
  "flash_attn|fused_kernel/flashattention/ext|test_flashattention.py|yes"
  "softmax|reduction/softmax/ext|test_softmax.py|yes"
  "rmsnorm|fused_kernel/RMSNorm/ext|test_rmsnorm.py|yes"
  "layernorm|fused_kernel/LayerNorm/ext|test_layernorm.py|yes"
  "topk_softmax|moe/topk_softmax/ext|test_topk_softmax.py|yes"
  "topk_select|reduction/topk/ext|test_topk_select.py|yes"
  "flash_decoding|attention/decode/ext|test_flash_decoding.py|yes"
)

nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv | tee "$OUT/gpu_info.txt"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" | tee -a "$OUT/gpu_info.txt"

for entry in "${EXTS[@]}"; do
  IFS='|' read -r name dir test build <<< "$entry"
  echo
  echo "================ $name ================"
  if [ "$build" = "yes" ]; then
    ( cd "$dir" && python setup.py build_ext --inplace > "$OUT/${name}_build.log" 2>&1 )
    if [ $? -ne 0 ]; then
      echo "[BUILD FAIL] $name，看 results/L4/${name}_build.log 最后几十行"
      tail -30 "$OUT/${name}_build.log"
      continue
    fi
  fi
  ( cd "$dir" && python "$test" ) 2>&1 | tee "$OUT/${name}.txt"
done

if [ "${1:-}" = "--no-ncu" ]; then
  echo "跳过 ncu"
  exit 0
fi

NCU="$(command -v ncu)"
PY="$(command -v python)"
# --clock-control none：不锁频，ncu 的耗时 / 带宽才能和 benchmark 对得上（默认会锁在 ~800 MHz 基础频率）
SECTIONS="--section SpeedOfLight --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --section Occupancy --section LaunchStats"
run_ncu () {   # $1 = op  $2 = version  $3 = kernel 名（regex）  [$4 $5 = M N，可选]
  local op=$1 ver=$2 kern=$3 suffix=""
  shift 3
  [ $# -ge 2 ] && suffix="_${1}x${2}"
  echo
  echo "================ ncu: $op v$ver $* ================"
  sudo -E env "PATH=$PATH" "$NCU" --clock-control none -k "regex:$kern" --launch-skip 1 --launch-count 1 $SECTIONS \
    "$PY" tools/ncu_one.py "$op" "$ver" "$@" 2>&1 | tee "$OUT/ncu_${op}_v${ver}${suffix}.txt"
}
run_ncu sum 1 "reduce_sum_v1"     # 带宽 bound 的代表
run_ncu sgemm 2 "sgemm_v2"               # 算力 bound 的代表
run_ncu flash_attn 0 "flash_attn_v0"
# 行归一化类：长行用一个 block 一行的版本，短行用一个 warp 一行的版本
run_ncu rmsnorm 1 "rmsnorm_v1_kernel" 4096 8192
run_ncu rmsnorm 3 "rmsnorm_v3_kernel" 262144 128
run_ncu layernorm 1 "layernorm_kernel_v1" 4096 8192
run_ncu layernorm 3 "layernorm_kernel_v3" 262144 128
run_ncu softmax 0 "softmax_v0" 4096 4096
run_ncu softmax 2 "softmax_v2" 262144 128

echo
echo "全部完成，结果在 results/L4/"
