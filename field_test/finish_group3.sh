#!/usr/bin/env bash
# 第 1 步收尾 + 第 3 步重算，一条命令跑完。
#
# 为什么要串成一个脚本：这四步之间有隐性依赖，手动敲容易漏。
#   deep_fetch  拉产物        -> qtaim_deep/*.deep.*
#   deep_relabel 三类分级     -> label_relabel_deep.csv（读上一步的产物）
#   label_verdict 并入标签    -> label_verdict_deep.csv（读上一步的 relabel）
#   budget_tracks 重算预算    -> 读 label_verdict_deep.csv，**不读旧 verdict**
# 最容易漏的是最后一步加 --verdict：default 指向旧文件 label_verdict.csv，
# 忘了加就会拿旧标签算出「新数字」，看起来跑了其实没换。
#
# 用法（必须带密码；deep_fetch 要 ssh）：
#   QCE_SSH_PASSWORD='...' bash finish_group3.sh
# 只想重算不重拉（产物已在本地）：
#   SKIP_FETCH=1 bash finish_group3.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

if [ "${SKIP_FETCH:-0}" != "1" ]; then
  step "1/4 拉取深搜产物（约 9 分钟，44 run × 3 文件走两跳 cat）"
  t0=$(date +%s)
  python deep_fetch.py || { echo "deep_fetch 失败，停。"; exit 1; }
  printf '  用时 %d 秒\n' $(( $(date +%s) - t0 ))
else
  step "1/4 跳过拉取（SKIP_FETCH=1）"
fi

step "2/4 三类分级（确认变化 / 搜索漏点 / 仍不可判定）"
python deep_relabel.py || { echo "deep_relabel 失败，停。"; exit 1; }

step "3/4 并入标签文件（不动数值轨）"
python label_verdict_deep.py || { echo "label_verdict_deep 失败，停。"; exit 1; }

step "4/4 重算分轨预算表（两种口径并列）"
# --verdict 必须显式给：default 是旧文件，忘了就等于没换标签。
python budget_tracks.py --verdict eval_out_v2/label_verdict_deep.csv \
  --out eval_out_v2/budget_tracks_v13.csv \
  || { echo "budget_tracks（并列口径）失败，停。"; exit 1; }

# 严格口径：待定标签不计入正例。这是「不把存疑记录当正常」那一条要求的落地形式。
# 两种口径**并列**输出，不替换 —— 一旦替换，v0.9~v0.12 的数字就不可复现了。
python budget_tracks.py --verdict eval_out_v2/label_verdict_deep.csv \
  --relabel eval_out_v2/label_relabel_deep.csv --drop-undetermined \
  --out eval_out_v2/budget_tracks_v13_strict.csv \
  || { echo "budget_tracks（严格口径）失败，停。"; exit 1; }

step "完成"
cat <<'EOF'
  三类计数   eval_out_v2/label_relabel_deep.csv
  标签并轨   eval_out_v2/label_verdict_deep.csv
  并列口径   eval_out_v2/budget_tracks_v13.csv
  严格口径   eval_out_v2/budget_tracks_v13_strict.csv

  读数提醒：
    · retracted 是「原标签不成立」，不是「这根键没变化」
    · 并列口径里 undetermined 仍算正例，召回率分母偏大；
      严格口径把它们剔出正例，两个数字的差就是「存疑标签撑起了多少」
    · 两个数字**都不该单独引用**。差距小 → 结论不靠存疑标签；差距大 → 现有
      提升是标签带起来的，必须等补跑把 undetermined 清空再谈模型
EOF
