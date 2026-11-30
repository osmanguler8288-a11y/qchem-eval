#!/bin/bash
# 在 cu04 上跑一整套 QTAIM 提取：Gaussian chk -> fchk -> Multiwfn 拓扑分析 -> CPprop.txt
#
# 用法: bash run_qtaim.sh tishei_orig
#
# 关于 Multiwfn 的输入序列（都是试出来的，写清楚免得下次重新摸）：
#   2    -> 进拓扑分析模块
#   2    -> 从核位置搜临界点（得到 26 个 (3,-3)）
#   3    -> 从原子对中点搜临界点（得到全部 (3,-1) 键临界点 + (3,+1) 环临界点）
#   8    -> 生成连接 (3,-3) 和 (3,-1) 的键路径
#   0    -> 打印路径摘要，给出「CP x (3,-1) --> CP i (3,-3)」的连通列表
#   7    -> 输出临界点属性
#   0    -> 全部临界点属性写入当前目录的 CPprop.txt
#   -10  -> 回主菜单
#   q    -> 退出
#
# 为什么要第 0 步：键临界点要跟参照值配对，就必须知道它连的是哪两个核。
# 「最近的两个核」「夹角最接近 180°」「到线段垂距最小」这三种几何启发式
# 在这类拥挤的金属有机体系里都会错判（实测 Cl3-H22 的临界点周围 1.7~1.9 Å
# 内有三个原子），而路径摘要给的是 Multiwfn 自己算出来的拓扑连通性。
name="$1"
if [ -z "$name" ]; then
  echo "usage: run_qtaim.sh <basename>" >&2
  exit 1
fi

cd /tmp/qce/gjf || exit 1

[ -s "${name}.chk" ] || { echo "MISSING ${name}.chk" >&2; exit 1; }

export g16root=/opt/soft
. /opt/soft/g16/bsd/g16.profile
if [ ! -s "${name}.fchk" ] || [ "${name}.chk" -nt "${name}.fchk" ]; then
  formchk "${name}.chk" "${name}.fchk" > /dev/null 2>&1 || { echo "formchk FAILED" >&2; exit 1; }
fi

export Multiwfnpath=/tmp/qce/soft/multiwfn
export OMP_STACKSIZE=200M
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
ulimit -s unlimited 2>/dev/null

rm -f CPprop.txt

printf '2\n2\n3\n8\n0\n7\n0\n-10\nq\n' | \
  timeout 7200 /tmp/qce/soft/multiwfn/Multiwfn_noGUI "${name}.fchk" > "${name}.mwf.log" 2>&1
rc=$?

# 进度条会把整行搞乱，但只影响阅读不影响解析；留一份干净的
sed 's/Progress:[^|]*|//g' "${name}.mwf.log" > "${name}.mwf.clean.txt"

if [ -s CPprop.txt ]; then
  mv CPprop.txt "${name}.CPprop.txt"
  echo "OK ${name}: $(grep -c '^ ----------------' "${name}.CPprop.txt" 2>/dev/null) CPs, rc=$rc"
else
  echo "FAILED ${name}: rc=$rc, CPprop.txt 未生成" >&2
  tail -20 "${name}.mwf.clean.txt" >&2
  exit 1
fi
