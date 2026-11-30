#!/bin/bash
# =============================================================================
# run_qtaim_deep.sh —— 加强版 QTAIM 拓扑搜索（用于核实拓扑标签）
# =============================================================================
#
# 要解决的问题
# ------------
# 现有 run_qtaim.sh 只用两种起点：2 = 核位置、3 = 原子对中点。搜完之后
# Multiwfn 会打一条 Poincare-Hopf 校验：
#
#     n(3,-3) - n(3,-1) + n(3,+1) - n(3,+3) = 1      （孤立有限分子）
#
# 24 个体系里只有 8 个两侧都等于 1，其余 16 个残差是 2、3、4 甚至 -1。
# 残差不为 1 就意味着**清单本身不可信**，而我们的标签定义完全建立在
# 「有没有」之上（lost = 参照侧有、MLIP 侧没有）。所以必须先把搜索做扎实，
# 否则「键断了」和「临界点没搜到」是同一件事的两种说法。
#
# 为什么不是简单加几个菜单项
# --------------------------
# Multiwfn 手册 4.2.6 节把「CP 搜不到」的成因分两类、给了四条对策：
#
#   (1) 初猜位置离 CP 不够近
#   (2) 默认搜索参数不适合当前体系
#
#   对策 a) 选项 6 的 -1：每个原子球内撒 1000 个随机起点，逐核搜一遍。
#            手册原话 "This searching mode is powerful but expensive"。
#   对策 b) -1 -> 2：把步长缩放因子设成 0.5，再搜一遍。针对**键临界点
#            (3,-1) 搜不到**这一种情况（手册原话就是 "If some BCPs are
#            unable to be located"）。
#   对策 c) 放宽收敛判据 —— 只为重原子核 CP 服务，我们用不上。
#   对策 d) -1 -> 8：把 Hessian 奇异判据收紧几个量级，用来**去掉远端假 CP**
#            （数值噪声造出来的），顺手也能救大笼/管状体系中心的 CCP。
#
# 也就是说 a) 和 b) 治「漏」，d) 治「多」。而我们的残差有正有负：
#   · 残差 +2、+3、+4  → 缺 (3,-1)（因为残差 = nNCP - nBCP + nRCP - nCCP，
#                        缺 BCP 会让它变大）→ 用 a) b)
#   · 残差 -1          → 要么缺 RCP/多 BCP，要么 nNCP 本身就少 → 用 a) d)
# 所以四档都要跑，而且要**分档留痕**，否则不知道是哪一档起的作用。
#
# 菜单编号是查出来的，不是猜的
# ----------------------------
# 手册 4.2.6 有两个完整实例，编号可交叉验证：
#
#   -1 / 10 / 1 / 1-29 / 2 / 0.5 / 0 / 2 / 3 / 8     （限定片段做 AIM）
#   -1 / 10 / 2 / 1-13 / 30-45 / 0 / 3 / 4           （只搜两片段之间）
#   6 / 11 / 100 / -1                                 （ESP 撒点）
#   6 / 11 / 10 / -1                                  （ESP 撒点，点数少）
#
# 即：-1 的子项里 2 = 步长缩放、8 = Hessian 判据、10 = 原子范围、0 = 返回；
#     6 的子项里 11 = 每球起点数、-1 = 逐核撒点、-9 = 返回。
#
# 【坑】手册把这两段并排写，很容易误以为 11 是 -1 的子项。实测
# Multiwfn 2026.11.26 上 `-1` 子菜单里的 11 是 "Set trust radius of
# searching"，跟撒点数毫无关系 —— 照着抄会静默地把 trust radius 设成
# 1000，搜索行为完全变了却不报任何错。下面是 probe 抓到的菜单原文：
#
#   ------------ Set CP searching parameters ------------
#   -1 Restore to default settings          0 Return
#    1 Set maximal iterations:  120
#    2 Set scale factor of stepsize:    1.000000
#    3 Criteria for gradient norm convergence: 1.00000E-06
#    4 Criteria for displacement convergence: 1.00000E-07
#    5 Minimal distance between CPs:    0.030000
#    6 Skip search if distance between atoms is longer than ... 1.50
#    7 Set printing level of details of CP searching
#    8 Set criterion for determining if Hessian matrix is singular: 5E-22
#    9 Set value range for reserving CPs
#   10 Set the atoms to be considered in searching modes 2, 3, 4, 5
#   11 Set trust radius of searching
#   12 Choose searching algorithm, current: Newton
#
#   --------------- Distribute starting points in sphere(s) ---------------
#   Sphere center:  0.00000  0.00000  0.00000  Radius: 3.00  Points: 1000
#   -9 Return
#   -2 Start the search using some nuclei as sphere center in turn
#   -1 Start the search using each nucleus as sphere center in turn
#    0 Start the search using the defined sphere center
#    1 Input coordinate of the sphere center
#    2 Set the sphere center at a nuclear position
#    3 Set the sphere center at midpoint between two atoms
#    4 Set the sphere center at triangle center of three atoms
#    5 Set the sphere center at a CP
#    6 Set the sphere center at midpoint between two CPs
#   10 Set the sphere radius
#   11 Set the number of points in the sphere
#
# 注意第二个子菜单 Radius 默认 3.00 Bohr、Points 默认就是 1000，所以
# `6 / 11 / 1000` 实质是幂等的显式确认 —— 写出来是为了不被将来版本改默认
# 值坑到。真正干活的是 `6 / -1`：逐个核撒 1000 点，26 原子 = 26000 次
# 梯度下降。这就是手册说的 "powerful but expensive"。
# 本脚本开跑前会先跑一次 probe，把这两个子菜单**实际打印出来核对**，
# 对不上就退出，不带病往下跑。
#
# 为什么不用 4（三角中心）和 5（锥中心）
# --------------------------------------
# 它们是零参数自动枚举，但组合数是 C(N,3) 和 C(N,4)，N=45 时分别是 14190
# 和 148995 次搜索。手册给的降本手段是 -1 -> 10 限定原子范围，可一旦限定
# 范围，搜出来的 CP 清单就只覆盖那个局部区域，**全分子 Poincare-Hopf
# 残差立刻失去意义** —— 而残差正是本脚本要判的东西。所以这两项对当前的
# 判据没有用武之地，不用。
#
# 用法
# ----
#   bash run_qtaim_deep.sh FEVWEL_orig
#   bash run_qtaim_deep.sh FEVWEL_orig --hessian      # 加跑第 5 档
#   bash run_qtaim_deep.sh FEVWEL_orig --probe-only   # 只核对菜单就退出
#   OMP_NUM_THREADS=4 bash run_qtaim_deep.sh ...      # 降线程
#
# 产物（全部落在 $work 目录）
#   <name>.deep.mwf.log        原始日志（进度条已清）
#   <name>.deep.CPprop.txt     最终临界点属性（格式与旧 CPprop 完全一致，
#                              所以 qtaim_diff.py / chk_cpsearch.py 能直接读）
#   <name>.deep.ph.txt         每一档之后的 PH 计数与残差，一行一档
#   <name>.deep.probe.log      菜单核对日志（仅首次）
#
# 退出码：0 成功；1 缺输入/环境错误；2 菜单核对不通过；3 Multiwfn 没出 CPprop
# =============================================================================

name="$1"
shift 2>/dev/null

if [ -z "$name" ]; then
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi

USE_HESSIAN=0
PROBE_ONLY=0
for a in "$@"; do
  case "$a" in
    --hessian)    USE_HESSIAN=1 ;;
    --probe-only) PROBE_ONLY=1 ;;
    *) echo "未知参数: $a" >&2; exit 1 ;;
  esac
done

work="${QCE_WORK:-/tmp/qce/gjf}"
cd "$work" || { echo "无法进入工作目录 $work" >&2; exit 1; }

MWF="${QCE_MWFN:-/tmp/qce/soft/multiwfn/Multiwfn_noGUI}"

# ---------------------------------------------------------------------------
# 0. 环境
# ---------------------------------------------------------------------------
# 不开 set -u / set -e：g16.profile 里有 `if [ "$PERLLIB" ]` 这类写法，
# 且它调的 gau-machine 在 cu04 上不存在（返回 127）。这条坑沿用
# qtaim_batch.sh 的结论。
export g16root=/opt/soft
. /opt/soft/g16/bsd/g16.profile 2>/dev/null
export Multiwfnpath=/tmp/qce/soft/multiwfn
export OMP_STACKSIZE=200M
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
ulimit -s unlimited 2>/dev/null

[ -x "$MWF" ] || { echo "MISSING Multiwfn: $MWF" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 1. 波函数：优先复用，缺了就重跑单点
# ---------------------------------------------------------------------------
# qtaim_batch.sh 跑完会 rm 掉 chk/fchk（一个 45 原子体系的 chk 37 MB、
# fchk 25 MB，50 个作业就是 3 GB，/tmp 撑不住）。所以这几个体系的 fchk
# 大概率已经没了，重跑 PBE0/def2-TZVP 单点是避不开的成本：约 20 分钟/个。
#
# 复用顺序：fchk 在 -> 直接用；chk 在且 log 正常结束 -> formchk；
# 否则必须 g16 重跑。
if [ ! -s "${name}.fchk" ]; then
  if [ -s "${name}.chk" ] && grep -q "Normal termination" "${name}.log" 2>/dev/null; then
    echo "[$(date '+%T')] formchk ${name}"
    formchk "${name}.chk" "${name}.fchk" > /dev/null 2>&1 \
      || { echo "formchk FAILED ${name}" >&2; exit 1; }
  else
    [ -s "${name}.gjf" ] || {
      echo "MISSING ${name}.gjf（fchk/chk 都没了，重跑单点需要 gjf）" >&2
      exit 1
    }
    echo "[$(date '+%T')] SP START ${name}（fchk 缺失，约 20 分钟）"
    rm -f "${name}.chk" "${name}.log"
    g16 "${name}.gjf" "${name}.log" < /dev/null > "g16_${name}.stdout" 2>&1
    grep -q "Normal termination" "${name}.log" 2>/dev/null || {
      echo "SP FAILED ${name}" >&2; tail -8 "${name}.log" 2>/dev/null | sed 's/^/  /' >&2
      exit 1
    }
    echo "[$(date '+%T')] SP DONE  ${name}  $(grep -E 'Elapsed time' "${name}.log" | tail -1)"
    formchk "${name}.chk" "${name}.fchk" > /dev/null 2>&1 \
      || { echo "formchk FAILED ${name}" >&2; exit 1; }
  fi
fi
[ -s "${name}.fchk" ] || { echo "fchk 仍缺失 ${name}" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 2. 菜单核对（跑一次，结果留着，不重复跑）
# ---------------------------------------------------------------------------
# 输入序列 2 / -1 / 0 / 6 / -9 / -10 / q：
#   2   进拓扑模块（会打印 -1 和 6 这两行，但子菜单要点进去才有）
#   -1  进「Set CP searching parameters」子菜单
#   0   立刻返回（不设任何参数，纯看菜单）
#   6   进「batch of points within sphere(s)」子菜单
#   -9  返回拓扑模块
#   -10 回主菜单
#   q   退出
probe="${name}.deep.probe.log"
probe_ok="${name}.deep.probe.ok"
# 复用条件用 .ok 标记而不是「文件非空」：probe 中途被 timeout 杀掉时日志
# 也是非空的，但内容是半截菜单 —— 拿它去核对会得出「编号不存在」的假警报，
# 然后整个批量任务在这个体系上反复失败。标记文件避免这一整类问题。
if [ ! -s "$probe_ok" ]; then
  printf '%s\n' 2 -1 0 6 -9 -10 q | \
    timeout 300 "$MWF" "${name}.fchk" > "$probe" 2>&1
  sed -i 's/Progress:[^|]*|//g' "$probe" 2>/dev/null
fi

# 判据：菜单里必须同时出现「编号」和「说明」。分开写成变量，改版本时好调。
check_menu() {
  local label="$1" re="$2" hint="$3"
  if grep -Eq "$re" "$probe"; then
    echo "  OK   ${label}"
  else
    echo "  FAIL ${label}  —— 期望看到: ${hint}" >&2
    return 1
  fi
}

echo "[$(date '+%T')] 菜单核对 ${name}"
bad=0
# -1 子菜单
check_menu "-1 -> 2  步长缩放因子"   '^ *2 +Set scale factor of stepsize'        "2 Set scale factor of stepsize" || bad=1
check_menu "-1 -> 0  返回"           '^ *0 +Return'                               "0 Return" || bad=1
# 6 子菜单
# 注意：这一行文字是 "Set the number of points in the sphere"，
# 不是手册 ESP 例子里那种 "starting points"。改成实测原文。
check_menu "6  -> 11 每球起点数"     '^ *11 +Set the number of points in the sphere' "11 Set the number of points in the sphere" || bad=1
check_menu "6  -> -1 逐核撒点"       '^ *-1 +Start the search using each nucleus' "-1 Start the search using each nucleus as sphere center in turn" || bad=1
check_menu "6  -> -9 返回"           '^ *-9 +Return'                              "-9 Return" || bad=1
if [ "$USE_HESSIAN" = "1" ]; then
  check_menu "-1 -> 8  Hessian 判据" '^ *8 .*[Hh]essian'                         "8 ... Hessian ... criterion" || bad=1
fi

if [ "$bad" != "0" ]; then
  echo "" >&2
  echo "菜单核对不通过 —— 不猜编号，直接停。实际菜单如下：" >&2
  echo "---- Set CP searching parameters ----" >&2
  grep -A 14 '^ *-1 Restore to default settings' "$probe" | head -16 >&2
  echo "---- Distribute starting points ----" >&2
  grep -A 14 'Distribute starting points in sphere' "$probe" | head -16 >&2
  rm -f "$probe_ok"
  exit 2
fi

# 核对通过才落标记，之后同一体系不再重跑 probe
: > "$probe_ok"

if [ "$PROBE_ONLY" = "1" ]; then
  echo "probe-only：菜单核对通过，退出。日志 $probe"
  exit 0
fi

# ---------------------------------------------------------------------------
# 3. 输入序列：五档，每档之后打一次 PH
# ---------------------------------------------------------------------------
# 关键：Multiwfn 的 CP 搜索是**累加**的 —— 同一个 session 里继续搜，找到的
# 新 CP 追加编号，已有的去重。所以一档一档往下走，每档跑完输入 0 打一次
# 「The number of critical points of each type」+「Poincare-Hopf verification」。
# 这两行就是分流依据：
#
#   PH-1 ≠ 1, PH-2 = 1   -> 漏搜，起点不够（对策 a 生效）
#   PH-2 ≠ 1, PH-3 = 1   -> 仍漏搜，撒点随机性（多来几轮就好了）
#   PH-3 ≠ 1, PH-4 = 1   -> 漏搜，步长太大/鞍点太平（对策 b 生效）
#   PH-4 ≠ 1, PH-5 = 1   -> 假 CP，数值噪声（对策 d 生效）
#   PH-5 ≠ 1             -> 搜不出来，归「仍不可判定」，不当正常也不用
#
# 注意 0 选的是「Print and visualize all generated CPs」。noGUI 版只打印，
# 但每次都会把几十上百个 CP 全列一遍 —— 日志会长，认了，这是唯一的
# 中途能拿到 PH 的口子。
args=(
  2                     # 进拓扑分析模块
  # ---- 档 1：基线，与 run_qtaim.sh 完全一致 ----
  2                     # 核位置
  3                     # 原子对中点
  0                     # [PH-1]
  # ---- 档 2：官方对策 a，撒点第 1 轮 ----
  6
  11
  1000                  # 每球 1000 个随机起点（手册默认值）
  -1                    # 以每个核为球心依次搜
  -9
  0                     # [PH-2]
  # ---- 档 3：撒点第 2、3 轮 ----
  # 手册原话 "I suggest choosing this option several times until no new CPs
  # can be further found"。起点是随机的，每轮分布不同，重复才有意义。
  6
  -1
  -9
  6
  -1
  -9
  0                     # [PH-3]
  # ---- 档 4：官方对策 b，步长减半 ----
  # 顺序必须是 -1 -> 2 -> 0.5 -> 0（进参数菜单、选步长项、给值、返回），
  # 然后重搜 2 和 3。手册实例逐字如此。
  -1
  2
  0.5
  0
  2
  3
  0                     # [PH-4]
)

if [ "$USE_HESSIAN" = "1" ]; then
  # ---- 档 5：官方对策 d，收紧 Hessian 奇异判据 ----
  # 手册建议 "increasing it to 1E-15"。这一档是专门用来区分
  # 「残差不为 1 是因为多了假 CP」还是「真的缺」。
  args+=( -1 8 1e-15 0 2 3 0 )   # 末尾的 0 = [PH-5]
fi

# ---- 收尾：路径 -> 属性 -> 落盘 ----
# 8    生成 (3,-3)-(3,-1) 键路径
# 0    打印路径摘要（「CP x (3,-1) --> CP i (3,-3)」的连通列表）
#      这是键临界点归属的唯一可靠依据：最近两核 / 夹角最接近 180° /
#      到线段垂距最小这三种几何启发式在拥挤的金属有机体系里都会错判。
# 7    输出临界点属性
# 0    全部写入当前目录 CPprop.txt
# -10  回主菜单
# q    退出
args+=( 8 0 7 0 -10 q )

# ---------------------------------------------------------------------------
# 4. 跑（独立子目录，防并行互相覆盖）
# ---------------------------------------------------------------------------
# Multiwfn 永远把结果写到**当前目录**的 CPprop.txt。批量跑时共用一个目录
# 必然互相覆盖，实测两个作业同时进这一步时先到的成功、另一个什么都不剩。
wd="$work/.deep_${name}"
rm -rf "$wd"; mkdir -p "$wd"
ln -sf "$work/${name}.fchk" "$wd/${name}.fchk"

rm -f "$work/${name}.deep.CPprop.txt"

echo "[$(date '+%T')] Multiwfn 开始 ${name}（${#args[@]} 行输入，撒点算在内）"
t0=$(date +%s)
( cd "$wd" && printf '%s\n' "${args[@]}" | \
    timeout 21600 "$MWF" "${name}.fchk" > "$work/${name}.deep.mwf.log" 2>&1 )
rc=$?
wall=$(( $(date +%s) - t0 ))

sed 's/Progress:[^|]*|//g' "$work/${name}.deep.mwf.log" > "$work/${name}.deep.mwf.clean.txt"

# ---------------------------------------------------------------------------
# 5. 抽每一档的 PH
# ---------------------------------------------------------------------------
# 日志里这两行格式是固定的（中间是空格，不是 tab）：
#    (3,-3):    50,   (3,-1):    61,   (3,+1):    14,   (3,+3):     1
#    Poincare-Hopf verification:    50  -    61  +    14  -     1  =     2
# 一次运行里会出现 4~5 组，按出现顺序编号就是第 1..5 档。
# 输出四列计数 + 残差，方便事后判断是哪一类不对（缺 BCP 还是多 RCP）。
phout="$work/${name}.deep.ph.tsv"
{
  printf 'tier\tnNCP\tnBCP\tnRCP\tnCCP\tresidual\n'
  awk '
    /^ *\(3,-3\):/ {
      n1=$2; n2=$4; n3=$6; n4=$8
      gsub(/,/, "", n1); gsub(/,/, "", n2); gsub(/,/, "", n3); gsub(/,/, "", n4)
      have=1
    }
    /Poincare-Hopf verification:/ {
      if (!have) next
      n = split($0, a, "=")
      res = a[n] + 0
      k++
      printf "%d\t%s\t%s\t%s\t%s\t%d\n", k, n1, n2, n3, n4, res
      have=0
    }
  ' "$work/${name}.deep.mwf.clean.txt"
} > "$phout"

if [ "$(wc -l < "$phout")" -le 1 ]; then
  echo "WARN ${name}: 日志里没抓到 Poincare-Hopf 行（rc=$rc）" >&2
fi

# ---------------------------------------------------------------------------
# 6. 落盘
# ---------------------------------------------------------------------------
if [ -s "$wd/CPprop.txt" ]; then
  mv "$wd/CPprop.txt" "$work/${name}.deep.CPprop.txt"
  rm -rf "$wd"
  # chk 体积大（45 原子约 37 MB），跑完就清。
  # **fchk 保留**：一次 45 原子的 PBE0/def2-TZVP 单点在 cu04 上要 1 小时 18 分
  # （实测 COKGIS，18 个 SCF 圈），而 fchk 只有 25 MB。上一轮 qtaim_batch.sh
  # 把 chk/fchk 一起删掉，直接导致这一轮 47 个体系必须全部重算单点 ——
  # 约 56 核时 × 8 线程的纯浪费。搜参随时可能要再搜一遍，留着。
  rm -f "${name}.chk"
  ncp=$(grep -c '^ ----------------' "$work/${name}.deep.CPprop.txt" 2>/dev/null)
  echo "[$(date '+%T')] OK ${name}: ${ncp} CPs, rc=$rc, 墙钟 ${wall}s"
  echo "  PH 各档（tier/NCP/BCP/RCP/CCP/残差）："
  tail -n +2 "$phout" | sed 's/^/    /'
  exit 0
else
  echo "FAILED ${name}: rc=$rc，CPprop.txt 未生成" >&2
  tail -25 "$work/${name}.deep.mwf.clean.txt" 2>/dev/null | sed 's/^/  /' >&2
  rm -rf "$wd"
  exit 3
fi
