#!/usr/bin/env python3
"""阈值灵敏度扫描 —— 5%/20% 只是实验阈值，结论必须对它有鲁棒性。

## 为什么要做这一步

ok/border/bad 的边界（现在 5% / 20%）是拍的。阈值一动，所有召回率、漏放数、
预算曲线全跟着动。所以真正该问的不是「20% 合不合理」，而是：

    **换个阈值，方法之间的排名会不会翻？**

如果排名稳定，那么阈值没标定这件事只影响数值大小、不影响选型结论，
可以先往前推；如果排名随阈值翻，那阈值标定就是前置条件，不能跳。

## 为什么同时扫三个描述符

R3 要保护的不是单一个数，而是配位键的三个方面：

    lap_e_density   ∇²ρ，判断共享壳层 / 闭壳层的核心量，Ti–C 用它看共价性
    density_alpha   ρ(BCP)，键的强度与电荷转移
    e_loc_func      ELF，金属–配体成键的定域化程度

三个的量级、敏感度、可校准性都不同（前一轮已发现 ∇²ρ 在弱接触上是主导误差项，
而 ρ 对几何的敏感度低一个量级）。若某一档策略只在一个描述符上赢，不能算赢。

用法：
    python thr_sweep.py                    # 默认扫 3 描述符 × 4 阈值
    python thr_sweep.py --thresholds 0.1,0.2,0.3
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget_eval as be
import units as un

HERE = os.path.dirname(os.path.abspath(__file__))
DESCS = ("lap_e_density", "density_alpha", "e_loc_func")
THRESHOLDS = (0.10, 0.15, 0.20, 0.30)


def units_for(scope, bonds_path, desc, bad_from, min_abs):
    """换描述符 + 换阈值重建单元行，不走落盘。"""
    bonds = un.load_bonds(bonds_path, desc)
    return un.build_units(scope, bonds, bad_from, min_abs)[0]


def as_eval_units(rows):
    """把 units 行转成 budget_eval 要的结构，复用它已有的打分器。"""
    out = []
    for r in rows:
        if r["label"] == "undefined":
            continue
        out.append({
            "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
            "group": r["group"], "elem_pair": r["elem_pair"], "status": r["status"],
            "r_mlip": float(r["r_mlip_A"]) if r["r_mlip_A"] else float("nan"),
            "rho_mlip": float(r["value_mlip"]) if r["value_mlip"] else float("nan"),
            "rel_dev": float(r["rel_dev"]) if r["rel_dev"] else None,
            "bad": r["label"] == "bad",
        })
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default=os.path.join(HERE, "eval_out", "scope_r3.csv"))
    ap.add_argument("--bonds", default=os.path.join(HERE, "eval_out", "bonds_long.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out", "thr_sweep.csv"))
    ap.add_argument("--descs", default=",".join(DESCS))
    ap.add_argument("--thresholds", default=",".join(str(t) for t in THRESHOLDS))
    ap.add_argument("--level", choices=("bond", "mol2bond"), default="bond")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--min-abs", type=float, default=un.MIN_ABS)
    args = ap.parse_args(argv[1:])

    descs = [d.strip() for d in args.descs.split(",")]
    thrs = [float(t) for t in args.thresholds.split(",")]
    scope = un.load_scope(args.scope)
    scorers = dict(be.scorers_bond())
    scorers["oracle"] = lambda u: np.inf if u["bad"] else 0.0

    rows = []
    print(f"粒度 {args.level}｜预算 {args.budget:.0%}｜"
          f"{len(descs)} 个描述符 × {len(thrs)} 个阈值\n")
    header = f"{'描述符':<16}{'阈值':>6}{'bad':>5}{'占比':>7}"
    for name in scorers:
        header += f"{name[:14]:>15}"
    print(header)

    for desc in descs:
        for thr in thrs:
            urows = units_for(scope, args.bonds, desc, thr, args.min_abs)
            eu = as_eval_units(urows)
            if not eu or sum(1 for u in eu if u["bad"]) == 0:
                print(f"{desc:<16}{thr:>6.0%}   样本不足（无 bad），跳过")
                continue
            n_bad = sum(1 for u in eu if u["bad"])
            line = f"{desc:<16}{thr:>6.0%}{n_bad:>5}{n_bad / len(eu):>7.1%}"
            for name, fn in scorers.items():
                rng = np.random.default_rng(be.SEED)
                r = be.sweep(eu, fn, args.level, name, rng, budgets=(args.budget,))[0]
                line += f"{r['recall']:>14.0%}" + " "
                rows.append({
                    "descriptor": desc, "bad_from": thr, "level": args.level,
                    "budget": args.budget, "method": name,
                    "n_units": len(eu), "n_bad": r["n_bad"],
                    "cost": r["cost"], "n_caught": r["n_caught"],
                    "recall": round(r["recall"], 4), "n_miss": r["n_miss"],
                    "efficiency": round(r["efficiency"], 4),
                    "ap": round(r["ap"], 4) if r["ap"] == r["ap"] else "",
                })
            print(line)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 排名稳定性：每个 (描述符, 阈值) 里，非 oracle 方法谁第一
    print(f"\n排名稳定性（非 oracle）：")
    by_case = {}
    for r in rows:
        if r["method"] == "oracle":
            continue
        by_case.setdefault((r["descriptor"], r["bad_from"]), []).append(r)
    tally = {}
    for (desc, thr), rs in sorted(by_case.items()):
        best = max(rs, key=lambda r: (r["recall"], r["efficiency"]))
        ties = [r["method"] for r in rs if r["recall"] == best["recall"]]
        tag = best["method"] if len(ties) == 1 else f"并列({len(ties)})"
        tally[(desc, tag)] = tally.get((desc, tag), 0) + 1
        print(f"  {desc:<16}{thr:>6.0%}  →  {tag:<22}"
              f"召回 {best['recall']:.0%}｜漏放 {best['n_miss']}")
    print("\n按描述符汇总第一名的出现次数：")
    for (desc, tag), n in sorted(tally.items()):
        print(f"  {desc:<16}{tag:<24}{n} 次")

    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
