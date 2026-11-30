#!/usr/bin/env python3
"""把「相对变化」除以「键长变化」，看能否得到一个统一的敏感度系数。

动机：TISHEI 的 Cl-H 位移 0.158 Å 对应 ∇²ρ 变 -26.9%，BARQIV 的 Cl-H 位移
0.323 Å 对应 -46.2%。若两者共享同一个指数衰减常数 k（即 ∇²ρ ∝ exp(-k·r)），
那么 k = -Δln(∇²ρ)/Δr 在同一元素对内应当基本相等，跨分子也应当相等。
有了 k，就能给下游一个简单的误差外推：几何偏差 δ Å → 描述符相对误差 k·δ。

用法：
    python sens.py TISHEI gauss/TISHEI.xyz geom_eqv2/TISHEI.eqv2.xyz \
        qtaim/tishei_orig.CPprop.txt qtaim/tishei_mlip.CPprop.txt
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

import qtaim_diff as qd


def elem_pair(syms, pair):
    a, b = syms[pair[0] - 1], syms[pair[1] - 1]
    return "-".join(sorted([a, b]))


def analyse(syms_r, xyz_r, syms_m, xyz_m, cpr, cpm):
    br, _ = qd.bond_table(cpr, qd.log_path(cpr))
    bm, _ = qd.bond_table(cpm, qd.log_path(cpm))
    common = sorted(set(br) & set(bm))
    rows = []
    for p in common:
        r0 = qd.bond_len(xyz_r[p[0] - 1], xyz_r[p[1] - 1])
        r1 = qd.bond_len(xyz_m[p[0] - 1], xyz_m[p[1] - 1])
        v0 = br[p]["props"].get("lap_e_density")
        v1 = bm[p]["props"].get("lap_e_density")
        if v0 is None or v1 is None or min(abs(v0), abs(v1)) < 1e-9:
            continue
        dr = r1 - r0
        if dr <= 1e-4:          # 键长没变就没有可估的斜率
            continue
        dln = np.log(abs(v1) / abs(v0))
        rows.append((elem_pair(syms_r, p), dr, dln, -dln / dr))
    return rows


def main(argv):
    code = argv[1]
    syms_r, xyz_r = qd.read_xyz(argv[2])
    syms_m, xyz_m = qd.read_xyz(argv[3])
    xyz_m = qd.kabsch_align(xyz_r, xyz_m)
    rows = analyse(syms_r, xyz_r, syms_m, xyz_m, argv[4], argv[5])

    # 两条口径：全量，以及只保留 |Δr| > 0.01 Å 的键。
    # 后者才可靠 —— Δr ~ 0.002 Å 时 -Δln/Δr 是 0/0，噪声能把 k 拉到 0.3。
    MIN_DR = 0.01
    print(f"=== {code}：∇²ρ ∝ exp(-k·r) 的局部斜率 ===")
    print(f"  {'元素对':<8}{'n':>3}{'|Δr| 中位':>11}{'|Δln∇²ρ| 中位':>15}"
          f"{'k 全量':>9}{'k(>0.01Å)':>11}{'n':>4}")
    by = defaultdict(list)
    for ep, dr, dln, k in rows:
        by[ep].append((dr, dln, k))
    for ep in sorted(by, key=lambda e: -np.median([abs(x[2]) for x in by[e]])):
        v = by[ep]
        drs = np.array([abs(x[0]) for x in v])
        dls = np.array([abs(x[1]) for x in v])
        ks = np.array([abs(x[2]) for x in v])
        keep = drs > MIN_DR
        k_str = f"{np.median(ks[keep]):>10.2f}" if keep.any() else f"{'-':>10}"
        print(f"  {ep:<8}{len(v):>3}{np.median(drs):>10.3f}Å{np.median(dls):>14.3f}"
              f"{np.median(ks):>8.2f}{k_str}{int(keep.sum()):>4}")
    ks = np.array([abs(r[3]) for r in rows if abs(r[1]) > 1e-4])
    print(f"  全体 {len(ks)} 条键（|Δr|>1e-4）：k 中位 {np.median(ks):.2f}，"
          f"四分位 {np.percentile(ks,25):.2f}–{np.percentile(ks,75):.2f}")
    print(f"  提示：|Δr| ≤ {MIN_DR} Å 的键不要用来拟合 k，分母太小吃噪声。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
