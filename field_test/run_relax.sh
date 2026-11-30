#!/bin/bash
# 在 cu07 上跑 EqV2 弛豫。GPU 显存不够时自动退 CPU。
#
# 用法: bash run_relax.sh TISHEI.xyz BARQIV.xyz XUYCAV.xyz
set -eo pipefail

ENVPY=/localdata/mqh/eqv3-omat24-direct/conda-env/bin/python
export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

cd /localdata/mqh/desc-bench || exit 1
mkdir -p geom_eqv2

# 挑显存最宽裕的那块卡；全部紧张就交给脚本自己报错，再手动改 cpu
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  gpu="$(nvidia-smi --query-gpu=index,memory.total,memory.used \
         --format=csv,noheader,nounits \
         | awk -F, '{free=$2-$3; if (free>max) {max=free; best=$1}} END {if (best!="") print best}')"
  if [ -n "$gpu" ]; then
    export CUDA_VISIBLE_DEVICES="$gpu"
    echo "使用 GPU $gpu"
  fi
fi

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/  GPU /'

"$ENVPY" scripts/eqv2_relax.py "$@" --outdir geom_eqv2 --fmax 0.05
