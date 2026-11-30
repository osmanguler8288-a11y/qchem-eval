#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""一次性补丁：把 run_qtaim_deep.sh 的菜单说明与核对项改成实测值。

保留这个脚本不是为了反复跑，是因为「菜单编号从哪来」这件事必须可追溯 ——
三个月后有人问「为什么 6 后面跟 11」，答案在这份 diff 和 probe 日志里。
"""
import io
import sys

P = "run_qtaim_deep.sh"
s = io.open(P, encoding="utf-8").read()
orig = s

# --------------------------------------------------------------------------
# 1. 菜单说明段：补上实测原文，并点明「两个 11 含义不同」这个坑
# --------------------------------------------------------------------------
old_note = (
    "# 即：-1 的子项里 2 = 步长缩放、8 = Hessian 判据、10 = 原子范围、0 = 返回；\n"
    "#     6 的子项里 11 = 每球起点数、-1 = 逐核撒点、-9 = 返回。\n"
)
new_note = """# 即：-1 的子项里 2 = 步长缩放、8 = Hessian 判据、10 = 原子范围、0 = 返回；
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
"""
assert old_note in s, "note anchor miss"
s = s.replace(old_note, new_note, 1)

# --------------------------------------------------------------------------
# 2. 核对项：正则按实测文字写
# --------------------------------------------------------------------------
old_chk = '''check_menu "6  -> 11 每球起点数"     '^ *11 +Set number of starting points'      "11 Set number of starting points in each sphere" || bad=1'''
new_chk = '''# 注意：这一行文字是 "Set the number of points in the sphere"，
# 不是手册 ESP 例子里那种 "starting points"。改成实测原文。
check_menu "6  -> 11 每球起点数"     '^ *11 +Set the number of points in the sphere' "11 Set the number of points in the sphere" || bad=1'''
assert old_chk in s, "check 11 anchor miss"
s = s.replace(old_chk, new_chk, 1)

old_chk2 = '''check_menu "6  -> -1 逐核撒点"       '^ *-1 .*nucleus as sphere center'          "-1 ... each nucleus as sphere center" || bad=1'''
new_chk2 = '''check_menu "6  -> -1 逐核撒点"       '^ *-1 +Start the search using each nucleus' "-1 Start the search using each nucleus as sphere center in turn" || bad=1'''
assert old_chk2 in s, "check -1 anchor miss"
s = s.replace(old_chk2, new_chk2, 1)

# --------------------------------------------------------------------------
# 3. 失败分支打印的上下文：原来 sed 截到第一个空行就停，实际子菜单前面
#    有 "Sphere center: ..." 这种行，截不准。改成按标题行往后固定行数。
# --------------------------------------------------------------------------
old_fail = '''  echo "菜单核对不通过 —— 不猜编号，直接停。实际菜单如下：" >&2
  sed -n '/Set CP searching parameters/,/^$/p' "$probe" | head -40 >&2
  echo "----" >&2
  sed -n '/batch of points within sphere/,/^$/p' "$probe" | head -40 >&2'''
new_fail = '''  echo "菜单核对不通过 —— 不猜编号，直接停。实际菜单如下：" >&2
  echo "---- Set CP searching parameters ----" >&2
  grep -A 14 '^ *-1 Restore to default settings' "$probe" | head -16 >&2
  echo "---- Distribute starting points ----" >&2
  grep -A 14 'Distribute starting points in sphere' "$probe" | head -16 >&2'''
assert old_fail in s, "fail anchor miss"
s = s.replace(old_fail, new_fail, 1)

# --------------------------------------------------------------------------
# 4. 记录墙钟耗时 —— 用来回答「全量 53 个要多久」这个绕不开的问题
# --------------------------------------------------------------------------
old_run = '''echo "[$(date '+%T')] Multiwfn 开始 ${name}（${#args[@]} 行输入，撒点 3 轮）"
( cd "$wd" && printf '%s\\n' "${args[@]}" | \\
    timeout 21600 "$MWF" "${name}.fchk" > "$work/${name}.deep.mwf.log" 2>&1 )
rc=$?'''
new_run = '''echo "[$(date '+%T')] Multiwfn 开始 ${name}（${#args[@]} 行输入，撒点算在内）"
t0=$(date +%s)
( cd "$wd" && printf '%s\\n' "${args[@]}" | \\
    timeout 21600 "$MWF" "${name}.fchk" > "$work/${name}.deep.mwf.log" 2>&1 )
rc=$?
wall=$(( $(date +%s) - t0 ))'''
assert old_run in s, "run anchor miss"
s = s.replace(old_run, new_run, 1)

old_ok = '''  echo "[$(date '+%T')] OK ${name}: ${ncp} CPs, rc=$rc"'''
new_ok = '''  echo "[$(date '+%T')] OK ${name}: ${ncp} CPs, rc=$rc, 墙钟 ${wall}s"'''
assert old_ok in s, "ok anchor miss"
s = s.replace(old_ok, new_ok, 1)

if s == orig:
    print("no change", file=sys.stderr)
    sys.exit(1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("patched, %d -> %d chars" % (len(orig), len(s)))
