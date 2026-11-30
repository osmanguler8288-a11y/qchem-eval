#!/bin/bash
# 批量「PBE0 单点 -> fchk -> Multiwfn 拓扑分析」，在 cu04 上跑。
#
# 用法: bash qtaim_batch.sh list.txt [jobs] [workdir]
#   list.txt 每行一个 basename（对应 workdir 下的 <name>.gjf）
#
# 为什么自己写调度而不是直接循环：
#   cu04 有 48 核、376 GB 内存，每个 Gaussian 作业 %nprocshared=16、
#   %mem=30GB，所以恰好能并行 3 个。没有排队系统，靠 split 把名单
#   切成 N 份、N 个后台 worker 各跑一份，最省事且不会抢核。
#
# 坑位备忘（沿用 run_sp.sh / run_qtaim.sh 的结论）：
#   1) 不能开 `set -u`：g16.profile 里有 `if [ "$PERLLIB" ]` 这类写法。
#   2) 不能开 `set -e`：profile 会调 gau-machine，这台机器上没有，返回 127。
#   3) 上一次失败的半成品 chk 会让 Gaussian 拒绝复用，必须先删。
#   4) 作业成功立刻删 chk/fchk。45 原子的 chk 37 MB + fchk 25 MB，
#      50 个作业就是 3 GB；/tmp 只有 16 GB 余量，不清早晚会满。

list="$1"
jobs="${2:-3}"
work="${3:-/tmp/qce/gjf}"

[ -s "$list" ] || { echo "usage: qtaim_batch.sh list.txt [jobs] [workdir]" >&2; exit 1; }
cd "$work" || exit 1

export g16root=/opt/soft
. /opt/soft/g16/bsd/g16.profile
# scratch 默认放 /tmp，但 /tmp 在 / 上只有 14 GB 余量，一个 45 原子
# def2-TZVP 作业的 .rwf 就能涨到 1.5 GB，9 个并发会把它塞满（/ 满了
# Gaussian 是直接 Error termination，且会连带写坏的 log 进 CPprop 流程）。
# 所以允许用 QCE_SCRDIR 指到大盘，未设置时退回原来的 /tmp 路径。
export GAUSS_SCRDIR="${QCE_SCRDIR:-/tmp/gscr_mayj}"
mkdir -p "$GAUSS_SCRDIR"
export Multiwfnpath=/tmp/qce/soft/multiwfn
export OMP_STACKSIZE=200M
export OMP_NUM_THREADS=8
ulimit -s unlimited 2>/dev/null

run_one() {
  local name="$1"
  if [ -s "${name}.CPprop.txt" ]; then
    echo "[$(date '+%T')] SKIP ${name}（已有 CPprop）"
    return 0
  fi
  if [ ! -s "${name}.gjf" ]; then
    echo "[$(date '+%T')] MISSING ${name}.gjf"
    return 1
  fi

  # 半成品会让 Gaussian 拒绝复用 chk；但**已经正常结束**的 log + chk 是可以
  # 直接复用的——重跑单点要 20 分钟，只是 QTAIM 那一步失败时没必要付这个钱。
  if grep -q "Normal termination" "${name}.log" 2>/dev/null && [ -s "${name}.chk" ]; then
    echo "[$(date '+%T')] SP REUSE ${name}（log 正常结束，跳过单点）"
  else
    rm -f "${name}.chk" "${name}.fchk" "${name}.log" "g16_${name}.stdout"

    echo "[$(date '+%T')] SP START ${name}"
    g16 "${name}.gjf" "${name}.log" < /dev/null > "g16_${name}.stdout" 2>&1

    if ! grep -q "Normal termination" "${name}.log" 2>/dev/null; then
      echo "[$(date '+%T')] SP FAILED ${name}（见 ${name}.log 末尾）"
      tail -6 "${name}.log" 2>/dev/null | sed 's/^/    /'
      return 1
    fi
    local t
    t=$(grep -E "Elapsed time" "${name}.log" | tail -1)
    echo "[$(date '+%T')] SP DONE  ${name}  ${t}"
  fi

  formchk "${name}.chk" "${name}.fchk" > /dev/null 2>&1 \
    || { echo "[$(date '+%T')] FORMCHK FAILED ${name}"; return 1; }

  rm -f CPprop.txt
  # Multiwfn 永远把结果写到**当前目录**的 CPprop.txt，而这里并行跑多个作业，
  # 共用一个目录必然互相覆盖：实测两个作业同时进入这一步时，先拿到文件的那个
  # 成功，另一个什么都没找到（日志里 12 秒就 "QTAIM FAILED"）。
  # 所以每个作业在自己的临时子目录里跑，结束后再把 CPprop.txt 搬出来。
  local wd="$work/.mwf_${name}"
  rm -rf "$wd"; mkdir -p "$wd"
  ln -sf "$work/${name}.fchk" "$wd/${name}.fchk"

  # 输入序列含义见 run_qtaim.sh 的注释：
  #   2 拓扑分析 / 2 核位置搜 (3,-3) / 3 原子对中点搜键临界点
  #   8 生成键路径 / 0 路径摘要（得到 CP 与核的连通）/ 7 输出临界点属性
  #   0 全部写入 CPprop.txt / -10 回主菜单 / q 退出
  ( cd "$wd" && printf '2\n2\n3\n8\n0\n7\n0\n-10\nq\n' | \
      timeout 7200 /tmp/qce/soft/multiwfn/Multiwfn_noGUI "${name}.fchk" \
        > "$work/${name}.mwf.log" 2>&1 )

  sed 's/Progress:[^|]*|//g' "$work/${name}.mwf.log" > "$work/${name}.mwf.clean.txt"

  if [ -s "$wd/CPprop.txt" ]; then
    mv "$wd/CPprop.txt" "$work/${name}.CPprop.txt"
    rm -rf "$wd"
    local n
    n=$(grep -c '^ ----------------' "$work/${name}.CPprop.txt" 2>/dev/null)
    echo "[$(date '+%T')] QTAIM OK ${name}: ${n} CPs"
    rm -f "${name}.chk" "${name}.fchk"      # 空间换不了，及时清
    return 0
  else
    echo "[$(date '+%T')] QTAIM FAILED ${name}"
    tail -12 "$work/${name}.mwf.clean.txt" | sed 's/^/    /'
    rm -rf "$wd"
    return 1
  fi
}

export -f run_one
export g16root GAUSS_SCRDIR Multiwfnpath OMP_STACKSIZE OMP_NUM_THREADS

tmpd=$(mktemp -d /tmp/qce/queue.XXXXXX)
split -n l/"$jobs" -d "$list" "$tmpd/chunk_"

pids=()
for f in "$tmpd"/chunk_*; do
  (
    while read -r nm; do
      [ -n "$nm" ] && run_one "$nm"
    done < "$f"
  ) &
  pids+=($!)
  sleep 2
done
for p in "${pids[@]}"; do wait "$p"; done
rm -rf "$tmpd"

echo "[$(date '+%T')] 全部 worker 结束"
