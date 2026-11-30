#!/bin/bash
# =============================================================================
# qtaim_deep_batch.sh —— 批量加强搜索 + 汇总
# =============================================================================
#
# 用法
# ----
#   bash qtaim_deep_batch.sh deep_targets.txt            # 3 并行，默认档
#   bash qtaim_deep_batch.sh deep_targets.txt 2          # 2 并行
#   bash qtaim_deep_batch.sh deep_targets.txt 3 --hessian   # 加跑第 5 档
#
# 建议先小样本试水（别一上来就 56 个）：
#   head -2 deep_targets.txt > t2.txt && bash qtaim_deep_batch.sh t2.txt 1
#   -> 确认菜单核对通过、PH 各档正常、耗时符合预期，再放开跑全量。
#
# 并行数怎么定（实测修正）
# ----------------------
# gjf 里写的是 %nprocshared=8 + %mem=16GB，不是 16 核 —— 早先按 16 核算过并行度，
# 是错的。cu04 有 48 核 / 376 GB，所以瓶颈是核：48/8 = 6 车道。
#
# 真正的成本在 Gaussian 单点，不在 QTAIM：实测 COKGIS（45 原子、853 基函数、
# 18 个 SCF 圈）单点 1 小时 18 分；而加强 Multiwfn 只要 150 s（26 原子 60 s）。
# 所以 47 个体系 × 1.2 h ÷ 6 = 约 9.5 小时，这是墙钟下限，不是估算。
#
# 另一个约束是盘：rwf 峰值约 2 GB/作业。cu04 的 /tmp 只剩 15 GB，
# 6 车道一起写会把 / 写满，而盘满时 Gaussian 是直接 Error termination
# （不是排队等）。所以 GAUSS_SCRDIR 默认落到 /media/sdd/mayj_scr（1.4 TB 本地盘），
# 只有那块盘不可写时才退回 /tmp。
#
# 断点续跑
# --------
# 已有 <name>.deep.CPprop.txt 的体系直接跳过。所以中途断了重跑同一条命令
# 即可，不会重算已完成的。
#
# 产物
# ----
#   每个体系：<name>.deep.CPprop.txt / .deep.mwf.clean.txt / .deep.ph.tsv
#   汇总：deep_ph_summary.tsv —— 所有体系的 PH 各档并排，回传这一个就够
# =============================================================================

list="$1"
shift || true
jobs=3
if [ $# -gt 0 ] && printf '%s' "$1" | grep -Eq '^[0-9]+$'; then
  jobs="$1"; shift
fi
extra=("$@")

[ -s "$list" ] || { echo "usage: qtaim_deep_batch.sh <list> [jobs] [--hessian]" >&2; exit 1; }

work="${QCE_WORK:-/tmp/qce/gjf}"
cd "$work" || { echo "无法进入 $work" >&2; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)"

export g16root=/opt/soft
. /opt/soft/g16/bsd/g16.profile 2>/dev/null
# scratch 与 qtaim_batch.sh 保持一致：/tmp 在 / 上余量小，一个 45 原子
# def2-TZVP 的 .rwf 能涨到 1.5 GB，并发几个就满了，而满了 Gaussian 是
# 直接 Error termination。
if [ -n "$QCE_SCRDIR" ]; then
  scr="$QCE_SCRDIR"
elif [ -d /media/sdd ] && [ -w /media/sdd ]; then
  scr=/media/sdd/mayj_scr
else
  scr=/tmp/gscr_mayj
fi
export GAUSS_SCRDIR="$scr"
mkdir -p "$GAUSS_SCRDIR"
export Multiwfnpath=/tmp/qce/soft/multiwfn
export OMP_STACKSIZE=200M
export OMP_NUM_THREADS=8
ulimit -s unlimited 2>/dev/null

run_one() {
  local name="$1"
  if [ -s "${name}.deep.CPprop.txt" ]; then
    echo "[$(date '+%T')] SKIP ${name}（已有 deep CPprop）"
    return 0
  fi
  echo "[$(date '+%T')] ==== ${name} ===="
  bash "$here/run_qtaim_deep.sh" "$name" "${extra[@]}"
  local rc=$?
  if [ "$rc" != "0" ]; then
    echo "[$(date '+%T')] FAIL ${name} rc=${rc}" | tee -a "$work/deep_failed.txt"
  fi
  return $rc
}

# 串行时不需要 split，直接循环（调试时更好看输出）
if [ "$jobs" -le 1 ]; then
  while read -r nm; do
    case "$nm" in ''|\#*) continue ;; esac
    run_one "$nm"
  done < "$list"
else
  tmpd=$(mktemp -d /tmp/qce/deepq.XXXXXX)
  if [ -n "$QCE_CHUNKS" ] && [ -d "$QCE_CHUNKS" ]; then
    # 用外部切好的 chunk。为什么不在这里 split：split -n l/N 是**按行数连续切**，
    # 于是每条车道拿到的是一段连续区间，各组的完成时间就由「排在前面还是后面」
    # 决定。而这几组回答的是不同问题，优先级差得远（对照组决定全部标签是否作废）。
    # 外部切好就能把高优先级的 run 轮流摊到每条车道的开头。
    cp "$QCE_CHUNKS"/chunk_* "$tmpd"/ 2>/dev/null
    echo "[$(date '+%T')] 使用预切 chunk：$(ls -1 "$tmpd"/chunk_* | wc -l) 条车道"
  else
    # 先剔掉注释和空行，再切分；否则 chunk 里全是注释行，几个 worker 会严重不均衡
    grep -vE '^\s*(#|$)' "$list" > "$tmpd/clean.txt"
    split -n l/"$jobs" -d "$tmpd/clean.txt" "$tmpd/chunk_"
  fi

  pids=()
  for f in "$tmpd"/chunk_*; do
    (
      while read -r nm; do
        [ -n "$nm" ] && run_one "$nm"
      done < "$f"
    ) &
    pids+=($!)
    # 错开启动：第一跳的 SSH 和 Gaussian 的 scratch 初始化会同时抢 IO，
    # qtaim_batch.sh 里同样加了这 2 秒。
    sleep 2
  done
  for p in "${pids[@]}"; do wait "$p"; done
  rm -rf "$tmpd"
fi

# ---------------------------------------------------------------------------
# 汇总：把所有 .deep.ph.tsv 拼成一张表
# ---------------------------------------------------------------------------
# 表头：run  档位  NCP  BCP  RCP  CCP  残差
# 一个体系 4~5 行。看的时候按 run 分组看残差列的走势：
#   最后一行 == 1  -> 搜干净了
#   最后一行 != 1  -> 搜不干净，这个体系的清单不能当基准
sum="$work/deep_ph_summary.tsv"
{
  printf 'run\ttier\tnNCP\tnBCP\tnRCP\tnCCP\tresidual\n'
  for f in *.deep.ph.tsv; do
    [ -s "$f" ] || continue
    run="${f%.deep.ph.tsv}"
    # 用 awk 而不是 sed 拼：GNU sed 的替换串里 \t 不展开成制表符，
    # 会写出字面的反斜杠 t，后面按 tab 切列就全错。
    awk -v r="$run" 'NR>1 { print r "\t" $0 }' "$f"
  done
} > "$sum"

n_ok=$(ls -1 *.deep.CPprop.txt 2>/dev/null | wc -l)
echo "[$(date '+%T')] 全部结束：${n_ok} 个体系有 deep CPprop，汇总在 ${sum}"
if [ -s "$work/deep_failed.txt" ]; then
  echo "有失败的体系，见 ${work}/deep_failed.txt：" >&2
  cat "$work/deep_failed.txt" >&2
fi
