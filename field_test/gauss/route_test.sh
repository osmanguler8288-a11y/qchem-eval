#!/bin/bash
# 用法诊断：哪些 route 写法能让 PBE0-D3BJ 真正通过 l301。
# 用小分子（水）跑，只关心 l301 是否报 R6DS8 以及 SCF 是否开始。
cd /tmp/qce/gjf || exit 1
mkdir -p route_test && cd route_test || exit 1

export g16root=/opt/soft
. /opt/soft/g16/bsd/g16.profile
export GAUSS_SCRDIR=/tmp/gscr_mayj
mkdir -p "$GAUSS_SCRDIR"

# 名称|route
variants=(
"A_pbe0|#p PBE0/def2TZVP EmpiricalDispersion=GD3BJ"
"B_pbe1pbe|#p PBE1PBE/def2TZVP EmpiricalDispersion=GD3BJ"
"C_pbe1pbe_nodisp|#p PBE1PBE/def2TZVP"
"D_pbe0_gd3|#p PBE0/def2TZVP EmpiricalDispersion=GD3"
"E_pbe1pbe_full|#p PBE1PBE/def2TZVP EmpiricalDispersion=GD3BJ 5D 7F int(ultrafine) scf=(tight,xqc) nosymm"
)

for item in "${variants[@]}"; do
  tag="${item%%|*}"
  route="${item#*|}"
  f="${tag}.gjf"
  {
    echo "%mem=2GB"
    echo "%nprocshared=4"
    echo "%chk=${tag}.chk"
    echo "$route"
    echo ""
    echo "route test ${tag}"
    echo ""
    echo "0 1"
    echo "O   0.000000   0.000000   0.117300"
    echo "H   0.000000   0.757200  -0.469200"
    echo "H   0.000000  -0.757200  -0.469200"
    echo ""
  } > "$f"

  rm -f "${tag}.log" "${tag}.chk"
  timeout 180 g16 "$f" "${tag}.log" < /dev/null > /dev/null 2>&1
  rc=$?

  fx=$(grep -o 'Ex+Corr=[A-Za-z0-9()+-]*' "${tag}.log" 2>/dev/null | head -1)
  scf=$(grep -c 'SCF Done' "${tag}.log" 2>/dev/null)
  err=$(grep -m1 'Error termination\|R6DS8' "${tag}.log" 2>/dev/null | sed 's/^ *//')
  echo "[$tag] rc=$rc  ${fx:-no-functional-echo}  scf_done=$scf  ${err:-OK}"
done
