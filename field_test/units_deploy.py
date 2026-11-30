#!/usr/bin/env python3
"""把 `units.csv` 换成**可部署口径**：`r_mlip` 改为自建起点弛豫后的键长。

## 为什么要换

v0.14 的结论：`r_mlip` 是「从 **DFT 几何**出发弛豫」的末态键长，部署时拿不到那个起点。
真拿得到的是 `r_pert_end`（从自己起点弛豫的末态）。两者差多少实测过：

    AP(r_mlip)     0.437
    AP(r_pert_end) 0.391   （σ=0.02，最接近理想起点的一档）

差 0.046。所以 budget_tracks 里 A1/A2 报的数字都略微偏高 —— 它们用的 `r` 列是 r_mlip。

## 换哪一档 σ

这不是随便挑的。`--sigma` 决定「自建起点有多差」：

    p020  理想起点（几乎就是 DFT 几何）    → 数字的上界
    p100  中等偏差                          → 接近「手搭但认真」的模板
    p300  远离                               → 接近「粗搭」的模板

**对外报数应该用 p300 或者给一个区间**，用 p020 等于把起点当成 DFT 几何，
又退回有条件口径了。默认给 p300。

## 用法

    python units_deploy.py --sigma 0.30
    python budget_tracks.py --units eval_out_v2/units_deploy_p300.csv

输出列与 units.csv 一致，只有 `r_mlip_A` 换掉了，另加 `r_src` 说明来源。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

OUT = os.path.join(HERE, "eval_out_v2")
PERT = os.path.join(HERE, "geom_pert")


def read_xyz(path):
    with open(path, encoding="utf-8") as f:
        n = int(f.readline())
        f.readline()
        sym, pos = [], []
        for _ in range(n):
            p = f.readline().split()
            sym.append(p[0])
            pos.append([float(p[1]), float(p[2]), float(p[3])])
    return sym, np.asarray(pos, float)


def bond_index(bond):
    """`Ti1-Cl2` -> (0, 1)。1-based 转 0-based，口径同 ml_baseline._bond_index。"""
    a, b = bond.split("-")
    ia = int("".join(c for c in a if c.isdigit())) - 1
    ib = int("".join(c for c in b if c.isdigit())) - 1
    return ia, ib


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(OUT, "units.csv"))
    ap.add_argument("--sigma", type=float, default=0.30,
                    help="用哪一档自建起点。默认 0.30（模板级偏差）。"
                         "用 0.02 等于把起点当成 DFT 几何，退回有条件口径")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv[1:])

    tag = f"p{int(round(args.sigma * 1000)):03d}"
    if args.out is None:
        args.out = os.path.join(OUT, f"units_deploy_{tag}.csv")

    geo = {}          # mol -> (sym, pos) 缓存，别每个单元都重读
    rows_out, miss, bad = [], 0, 0
    with open(args.units, encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        cols = rdr.fieldnames
        for r in rdr:
            mol = r["mol_id"]
            if mol not in geo:
                p = os.path.join(PERT, f"{mol}.{tag}.eqv2.xyz")
                geo[mol] = read_xyz(p) if os.path.exists(p) else None
            g = geo[mol]
            if g is None:
                miss += 1
                r2 = dict(r)
                r2["r_src"] = "MISSING"
                rows_out.append(r2)
                continue
            sym, pos = g
            ia, ib = bond_index(r["bond"])
            if max(ia, ib) >= len(pos):
                raise SystemExit(f"{mol} {r['bond']}: 原子序号越界，口径不对")
            # 元素要对得上，否则序号口径错了不会报错，只会算成别的键
            ea, eb = r["bond"].split("-")
            ea = "".join(c for c in ea if c.isalpha())
            eb = "".join(c for c in eb if c.isalpha())
            if sym[ia] != ea or sym[ib] != eb:
                bad += 1
                continue
            r2 = dict(r)
            r2["r_mlip_A"] = f"{float(np.linalg.norm(pos[ia] - pos[ib])):.4f}"
            r2["r_src"] = tag
            rows_out.append(r2)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cols) + ["r_src"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_out)

    print(f"σ={args.sigma}（{tag}）")
    print(f"  写出 {len(rows_out)} 行 -> {os.path.relpath(args.out, HERE)}")
    if miss:
        print(f"  ⚠ {miss} 行缺该分子的弛豫几何（r_mlip 保持原值，r_src=MISSING）")
    if bad:
        print(f"  ⚠ {bad} 行元素与键名对不上，已跳过（序号口径问题，要查）")
    print("\n下一步：python budget_tracks.py --units " + os.path.relpath(args.out, HERE))
    print("注意：budget_tracks 的 --audit 仍指向老的单位表，两者行数必须一致；")
    print("      若行数不同，说明有行被上面的 bad 分支丢掉了 —— 先查清再跑。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
