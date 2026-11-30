#!/bin/bash
# 在 cu04 上提交一个 Gaussian 单点作业。
# 用法: bash run_sp.sh tishei_orig
#
# 坑位备忘：
#  1) 不能开 `set -u`：g16.profile 里 `if [ "$PERLLIB" ]` 之类的写法在 nounset 下会中断。
#  2) 不能开 `set -e`：profile 第 55 行会调 gau-machine，这台机器上没这个命令，返回 127。
#  所以这里只做手动检查，全程不用严格模式。
name="$1"
if [ -z "$name" ]; then
  echo "usage: run_sp.sh <basename>" >&2
  exit 1
fi

cd /tmp/qce/gjf || exit 1

if [ ! -s "${name}.gjf" ]; then
  echo "MISSING ${name}.gjf" >&2
  exit 1
fi

# 上一次失败会留下半成品 chk，Gaussian 会拒绝复用
rm -f "${name}.chk" "${name}.log" g16.stdout

export g16root=/opt/soft
. /opt/soft/g16/bsd/g16.profile
export GAUSS_SCRDIR=/tmp/gscr_mayj
mkdir -p "$GAUSS_SCRDIR"

# 记录坐标段末尾是否有空行（历史 bug：缺空行 -> End of file in ZSymb）
echo "tail-bytes-check:" && tail -c 20 "${name}.gjf" | od -c | tail -2

nohup g16 "${name}.gjf" "${name}.log" < /dev/null > g16.stdout 2>&1 &
echo "SUBMITTED ${name} pid=$! at $(date '+%F %T')"
