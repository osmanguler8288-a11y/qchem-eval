#!/usr/bin/env python3
"""冻结评测单元的范围 —— R3：Ti 第一配位壳层。

## 为什么要有这个文件

不做范围限定的话，评测单元是「分子的全部键临界点」。实测下来 4 个 run 里
3 个至少含一个 bad 键，也就是说 75% 的分子「有不可信的键」。若决策判据是
「这个分子要不要复核」，那全复核就是最优策略，决策框架没有存在空间。

真实使用场景不会用全部临界点，只用其中几根。所以范围必须收窄，而且
**必须在这里写死、在看到结果之前定下**，否则同一批数据可以抽出任何想要的结论。

## R3 的定义（三条，不可协商）

  1. 单元是一个原子对，其中一方必须是 Ti
  2. 距离判据在 **MLIP 几何**上算：Ti–X ≤ 3.00 Å
  3. X 限定在 {C, N, O, S, P, Cl, Br, I}；H 不进 R3a（agostic 另算）

  另有子组 R3b：两端 C 都在 Ti 的 3.00 Å 内、且 C–C 自身 ≤ 1.70 Å 的碳碳键 ——
  η 配位 π 体系的骨架键。C–C 自身长度这个条件是必须的：只加「两端都在配位球内」
  会把 Cp 环上的 C1–C3 这种 1,3 对角对（约 2.4 Å）也捞进来，那是几何近邻不是化学键。
  η 配位的碳链内部键会显著影响活性中心电子结构，但它不是 Ti–X，单列出来才好
  分开报。

## 为什么用距离定单元、不用「有没有临界点」

如果按「参照几何下存在 BCP」来定单元，那「临界点消失」这种失效模式就自动落选，
而这恰恰是要测的两类失效之一（lost）。按距离定，单元集合就不依赖任何一方的
QTAIM 结果，能平静地同时覆盖 paired 和 lost 两种情况。

用法：
    python scope.py                     # 生成 eval_out/scope_r3.csv
    python scope.py --ti-cut 3.2
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TI_CUT = 3.00          # Ti–X 距离上限（Å），R3a 与 R3b 共用
CC_BOND_CUT = 1.70     # R3b：C–C 本身必须落在成键距离内
R3A_ELEMS = {"C", "N", "O", "S", "P", "Cl", "Br", "I"}


def read_xyz(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    n = int(lines[0].split()[0])
    syms, coords = [], []
    for ln in lines[2:2 + n]:
        p = ln.split()
        syms.append(p[0])
        coords.append([float(p[1]), float(p[2]), float(p[3])])
    return syms, coords


def labels_of(syms):
    """原子标签 = 元素符号 + **原始 1-based 原子序号**（Ti1、Cl4、C9…）。

    必须和 `qtaim_diff.label()` 完全一致，否则 scope_r3.csv 和
    labels_bonds.csv 的 bond 列对不上 —— 一开始写成「元素内计数」，
    结果 52 个单元只匹配上 7 个，因为那套命名里 Cl4 是第三个 Cl。
    序号命名虽然不好看（会看到 C9 却没有 C8），但它不会歧义。
    """
    return [f"{s}{i + 1}" for i, s in enumerate(syms)]


def select_units(xyz_path, ti_cut=TI_CUT, cc_bond_cut=CC_BOND_CUT):
    """返回 [(frozenset(标签对), group, d_A, 说明)]。"""
    syms, co = read_xyz(xyz_path)
    lab = labels_of(syms)
    n = len(syms)
    ti_idx = [i for i, s in enumerate(syms) if s == "Ti"]
    if not ti_idx:
        return []

    def dist(i, j):
        return math.dist(co[i], co[j])

    units = []
    seen = set()
    for t in ti_idx:
        near = {}
        for j in range(n):
            if j == t:
                continue
            d = dist(t, j)
            if d <= ti_cut:
                near[j] = d
                if syms[j] in R3A_ELEMS:
                    key = frozenset((lab[t], lab[j]))
                    if key not in seen:
                        seen.add(key)
                        units.append((key, "R3a", d, f"{lab[t]}-{lab[j]}"))
        # R3b：两端都在 Ti 配位球内的 C–C，且自身落在成键距离内。
        cs = [j for j in near if syms[j] == "C"]
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                i, j = cs[a], cs[b]
                if dist(i, j) <= cc_bond_cut:
                    key = frozenset((lab[i], lab[j]))
                    if key not in seen:
                        seen.add(key)
                        units.append((key, "R3b", dist(i, j), f"{lab[i]}-{lab[j]}"))
    return units


def runs_from_config(config_path):
    """从 eval_config.json 取 run 清单，避免在这里再手写一遍分子表。

    初版把 4 个 run 写死在本文件里，扩到 25 个分子后必然漏改。
    几何路径相对 config 所在目录解析。
    """
    import json
    base = os.path.dirname(os.path.abspath(config_path))
    cfg = json.load(open(config_path, encoding="utf-8"))
    out = []
    for r in cfg["runs"]:
        xyz = r["mlip"]["xyz"]
        p = xyz if os.path.isabs(xyz) else os.path.join(base, xyz)
        out.append((r["run_id"], r["mol_id"], p))
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="",
                    help="从 eval_config.json 取 run 清单；不给则用内置的 4 个")
    ap.add_argument("--geom-dir", default=os.path.join(HERE, "geom_eqv2"))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out", "scope_r3.csv"))
    ap.add_argument("--ti-cut", type=float, default=TI_CUT)
    ap.add_argument("--cc-bond-cut", type=float, default=CC_BOND_CUT)
    args = ap.parse_args(argv[1:])

    if args.config:
        runs = runs_from_config(args.config)
    else:
        runs = [("TISHEI/mn20", "TISHEI", "TISHEI.eqv2.xyz"),
                ("TISHEI/mn100", "TISHEI", "TISHEI.mn100.eqv2.xyz"),
                ("BARQIV/mn20", "BARQIV", "BARQIV.eqv2.xyz"),
                ("XUYCAV/mn20", "XUYCAV", "XUYCAV.eqv2.xyz")]

    rows, miss = [], 0
    print(f"R3 范围：R3a Ti–X ≤ {args.ti_cut} Å；"
          f"R3b 两端 C ≤ {args.ti_cut} Å 且 C–C ≤ {args.cc_bond_cut} Å")
    print(f"{'run':<15}{'R3a':>5}{'R3b':>5}{'合计':>6}   选中的键")
    for run_id, mol, fn in runs:
        # 内置清单给的是文件名（相对 geom-dir），config 给的是已解析的绝对路径
        path = fn if os.path.isabs(fn) else os.path.join(args.geom_dir, fn)
        if not os.path.exists(path):
            print(f"{run_id:<15}  （缺 {os.path.basename(path)}）")
            miss += 1
            continue
        us = select_units(path, args.ti_cut, args.cc_bond_cut)
        cnt = Counter(g for _, g, _, _ in us)
        print(f"{run_id:<15}{cnt['R3a']:>5}{cnt['R3b']:>5}{len(us):>6}   "
              + " ".join(n for _, _, _, n in us))
        for key, group, d, name in us:
            rows.append({"run_id": run_id, "mol_id": mol, "group": group,
                         "bond_a": sorted(key)[0], "bond_b": sorted(key)[1],
                         "bond": name, "d_mlip_A": f"{d:.3f}"})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "mol_id", "group",
                                          "bond_a", "bond_b", "bond", "d_mlip_A"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n合计 {len(rows)} 个单元 → {args.out}")
    if miss:
        print(f"警告：{miss} 个 run 缺几何文件")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
