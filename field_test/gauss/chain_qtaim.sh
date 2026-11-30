#!/bin/bash
# 等在跑的两个单点结束后，自动接 QTAIM。
# 用法: nohup bash chain_qtaim.sh > chain_qtaim.log 2>&1 &
cd /tmp/qce/gjf || exit 1

wait_done() {
  local name="$1" limit="$2" n=0
  while [ "$n" -lt "$limit" ]; do
    if grep -q "Normal termination" "${name}.log" 2>/dev/null; then
      echo "[$(date '+%T')] ${name}.log 已正常结束"
      return 0
    fi
    if grep -q "Error termination" "${name}.log" 2>/dev/null; then
      echo "[$(date '+%T')] ${name}.log 错误终止，跳过"
      return 1
    fi
    sleep 30
    n=$((n + 1))
  done
  echo "[$(date '+%T')] ${name} 等待超时（$((limit * 30))s）"
  return 1
}

for job in tishei_mlip_mn100:30 xuycav_mlip:120; do
  name="${job%%:*}"
  lim="${job##*:}"
  if wait_done "$name" "$lim"; then
    echo "[$(date '+%T')] 开始 QTAIM: $name"
    OMP_NUM_THREADS=8 bash run_qtaim.sh "$name"
  fi
done
echo "[$(date '+%T')] 全部完成"
