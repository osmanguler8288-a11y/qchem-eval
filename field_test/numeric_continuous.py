#!/usr/bin/env python
"""数值轨：保留连续偏差，区分「明显偏差」与「阈值边缘」，不让结论吊在 20% 这根线上。

## 问题

现在数值轨的正例集合是「|rel_dev| ≥ 0.20」切出来的。这条线一动，正例集合就变
（v0.8 已量化：10%→30% 时 AP 从 0.640 掉到 0.030）。更麻烦的是 14 条里有 5 条
的 |rel_dev| 落在 0.20–0.22，**它们算不算异常，完全由 0.01 的差别决定**。

两种处理都不对：
  · 全按 0.20 切 → 结论依赖一条人为的线；
  · 干脆全算异常 → 把 40% 的偏差和 20.4% 的偏差当成同一件事。

## 做法：换成三个不依赖单一阈值的量

1. **连续相关**：模型分数与 |rel_dev| 的 Spearman ρ（全 329 个 paired）。
   这个量不需要任何阈值。ρ 显著为正 = 模型排序与偏差幅度同向。
2. **分档对照**：把 |rel_dev| 分成 明显（≥0.40）/ 中等（0.26–0.40）/
   边缘（0.20–0.26）/ 正常（<0.20）四档，各报条数、|abs_dev| 中位、模型分中位。
3. **档间可分性**：用模型分数区分「这一档 vs 正常档」的 AUC。如果模型对
   明显档的 AUC 高于边缘档，说明它抓的是偏差幅度本身，不是那条线 ——
   那么 20% 切在哪就不重要了。反之说明模型只是在拟合标签。

顺带把绝对偏差一起报（e/a0^5），因为「相对 20%」对 Ti–I 和 C–C 完全不是一回事。

    python numeric_continuous.py
    python numeric_continuous.py --strict
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_eval as be
import miss_audit as ma
import ml_baseline as mb
import two_track as tt


def auc(score, y):
    """AUC，Mann-Whitney 形式。不引 sklearn（版本差异会咬人）。"""
    pos = score[y == 1]
    neg = score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # 处理并列：取平均秩
    vals, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(vals))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(a, b):
    """Spearman ρ：秩相关。用 scipy 的秩函数，避免自己写错并列处理。"""
    from scipy.stats import spearmanr
    r = spearmanr(a, b)
    return float(r.correlation), float(r.pvalue)


STRATA = [
    ("明显  ≥0.40", 0.40, 9.9),
    ("中等 0.26–0.40", 0.26, 0.40),
    ("边缘 0.20–0.26", 0.20, 0.26),
    ("正常  <0.20", 0.0, 0.20),
]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--forces", default=os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out_v2", "numeric_continuous.csv"))
    ap.add_argument("--ablate", action="store_true",
                    help="加做特征消融（测模型是不是只在利用「分母小」）")
    args = ap.parse_args(argv[1:])

    # 只取 paired 且有 rel_dev 的单元，剔掉两个数据 bug 分子
    units = []
    with open(args.units, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] != "paired" or not r["rel_dev"] or not r["dr_A"]:
                continue
            if r["mol_id"].upper() in tt.EXCLUDE_MOL:
                continue
            units.append({
                "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
                "group": r["group"], "elem_pair": r["elem_pair"],
                "status": r["status"],
                "r_mlip": float(r["r_mlip_A"]), "rel_dev": float(r["rel_dev"]),
                "abs_dev": float(r["abs_dev"]), "value_ref": float(r["value_ref"]),
                "rho_mlip": float(r["value_mlip"]) if r["value_mlip"] else float("nan"),
            })

    af = mb.load_atomforce(args.forces)
    X = tt.design(units, af, ma.MODEL_COLS)
    groups = np.array([u["mol_id"] for u in units])
    # 连续偏差当目标：用 |rel_dev| 中位以上为正例训练一次「严重度」排序器，
    # 与 20% 阈值完全无关
    abs_rel = np.array([abs(u["rel_dev"]) for u in units])
    y_med = (abs_rel >= np.median(abs_rel)).astype(int)
    s = tt.logo_scores(X, y_med, groups, seeds=ma.SEEDS)

    print(f"单元 {len(units)}（paired，已剔 {sorted(tt.EXCLUDE_MOL)}）")
    print(f"模型 LR({'+'.join(ma.MODEL_COLS)})｜训练目标：|rel_dev| ≥ 全集中位 "
          f"{np.median(abs_rel):.3f}（与 20% 阈值无关）\n")

    rho, p = spearman(s, abs_rel)
    print("① 连续相关（不需要任何阈值）")
    print(f"   模型分数 vs |rel_dev| 的 Spearman ρ = {rho:+.3f}（p = {p:.2e}）")
    print(f"   模型分数 vs |abs_dev| 的 Spearman ρ = "
          f"{spearman(s, np.abs([u['abs_dev'] for u in units]))[0]:+.3f}")
    print()

    print("② 分档对照")
    hdr = (f"{'档':<16}{'条数':>6}{'|rel|中位':>11}{'|abs|中位':>11}"
           f"{'模型分中位':>11}{'AUC vs 正常档':>14}")
    print(hdr)
    print("-" * (len(hdr) + 6))
    rows = []
    normal = np.array([i for i, u in enumerate(units) if abs(u["rel_dev"]) < 0.20])
    for name, lo, hi in STRATA:
        ii = np.array([i for i, u in enumerate(units) if lo <= abs(u["rel_dev"]) < hi])
        if not len(ii):
            continue
        sub = [units[i] for i in ii]
        a = float("nan")
        if name.startswith("正常"):
            a = 0.5
        elif len(normal):
            mask = np.zeros(len(units), bool)
            mask[ii] = True
            mask[normal] = True
            yy = mask[ii].astype(int)
            # 本档 vs 正常档
            idx = np.concatenate([ii, normal])
            yy = np.concatenate([np.ones(len(ii)), np.zeros(len(normal))])
            a = auc(s[idx], yy)
        print(f"{name:<16}{len(ii):>6}{np.median([abs(u['rel_dev']) for u in sub]):>11.3f}"
              f"{np.median([abs(u['abs_dev']) for u in sub]):>11.4f}"
              f"{np.median(s[ii]):>11.3f}"
              f"{(f'{a:.3f}' if a == a else '—'):>14}")
        rows.append({
            "stratum": name, "n": len(ii),
            "median_abs_rel": f"{np.median([abs(u['rel_dev']) for u in sub]):.4f}",
            "median_abs_dev": f"{np.median([abs(u['abs_dev']) for u in sub]):.5f}",
            "median_score": f"{np.median(s[ii]):.4f}",
            "auc_vs_normal": "" if a != a else f"{a:.4f}",
        })

    # ④ 14 条异常按模型分数排名：明显的排得比边缘高吗
    print()
    print("③ 14 条数值异常按模型分数排名（看模型是否把「明显」排在「边缘」前面）")
    bad = [i for i, u in enumerate(units) if abs(u["rel_dev"]) >= 0.20]
    bad.sort(key=lambda i: -s[i])
    print(f"   {'名次':>4}{'run':<16}{'bond':<10}{'|rel|':>8}{'|abs|':>9}"
          f"{'模型分':>8}  档")
    grp = {"明显": [], "中等": [], "边缘": []}
    for k, i in enumerate(bad, 1):
        u = units[i]
        ar = abs(u["rel_dev"])
        tier = "明显" if ar >= 0.40 else ("中等" if ar >= 0.26 else "边缘")
        grp[tier].append(k)
        print(f"   {k:>4}{u['run_id']:<16}{u['bond']:<10}{ar:>8.3f}"
              f"{abs(u['abs_dev']):>9.4f}{s[i]:>8.3f}  {tier}")
        rows.append({
            "stratum": "逐条", "n": k,
            "median_abs_rel": f"{ar:.4f}",
            "median_abs_dev": f"{abs(u['abs_dev']):.5f}",
            "median_score": f"{s[i]:.4f}",
            "auc_vs_normal": tier,
            "run_id": u["run_id"], "bond": u["bond"],
        })
    print()
    for t in ("明显", "中等", "边缘"):
        if grp[t]:
            print(f"   {t}：{len(grp[t])} 条，模型名次 {sorted(grp[t])}"
                  f"（中位 {np.median(grp[t]):.0f}）")

    # ④ 这个模型到底在学什么
    #
    # 上面 ρ(|rel|)=+0.67 很漂亮，但 ρ(|abs|) 只有 +0.32，而绝对偏差最大的那条
    # （TISHEI C5–C6，abs=0.160）排最后一名。这暗示模型抓的不是「偏差多大」，而是
    # 「分母多小」——因为 rel_dev = abs_dev / |v_ref|，分母小的键天然排前面。
    #
    # 直接测：把 1/|ρ_mlip| 单独当一个特征。如果它的 ρ 和完整模型差不多，那模型
    # 的排序能力就基本是 rel_dev 定义的自然后果，不是预报能力。
    if args.ablate:
        print()
        print("④ 特征消融：这个模型是在预报偏差，还是在利用「分母小」")
        rel_len = mb._rel_len(units)
        frows, _ = mb._bond_forces(units, af)
        fmap = {"f0max": 0, "f0mean": 1, "f0stretch": 2, "f0shear": 3, "f1max": 4}

        def build(cols):
            M = []
            for j, u in enumerate(units):
                row = []
                for c in cols:
                    if c == "r":
                        row.append(u["r_mlip"])
                    elif c == "len":
                        row.append(rel_len[j])
                    elif c == "rho":
                        row.append(u["rho_mlip"])
                    elif c == "rhoinv":
                        row.append(1.0 / max(abs(u["rho_mlip"]), 1e-3))
                    else:
                        row.append(frows[j][fmap[c]])
                M.append(row)
            return np.array(M, float)

        abs_dev = np.array([abs(u["abs_dev"]) for u in units])
        idx_cc = [i for i, u in enumerate(units)
                  if u["run_id"] == "TISHEI/mn100" and u["bond"] == "C5-C6"]
        print(f"   {'特征':<22}{'ρ(|rel|)':>10}{'ρ(|abs|)':>10}"
              f"{'C5-C6 名次':>12}")
        for name, cols in [("r+f0shear（现用）", ["r", "f0shear"]),
                           ("r+f0shear+ρ_mlip", ["r", "f0shear", "rho"]),
                           ("r+ρ_mlip", ["r", "rho"]),
                           ("1/|ρ_mlip| 单独", ["rhoinv"]),
                           ("r+f0shear+1/|ρ|", ["r", "f0shear", "rhoinv"])]:
            Xa = build(cols)
            sa = tt.logo_scores(Xa, y_med, groups, seeds=ma.SEEDS)
            r1 = spearman(sa, abs_rel)[0]
            r2 = spearman(sa, abs_dev)[0]
            rk = (f"{int((sa > sa[idx_cc[0]]).sum()) + 1}/329"
                  if idx_cc else "—")
            print(f"   {name:<22}{r1:>+10.3f}{r2:>+10.3f}{rk:>12}")
            rows.append({
                "stratum": "消融", "n": len(cols),
                "median_abs_rel": f"{r1:.4f}",
                "median_abs_dev": f"{r2:.4f}",
                "median_score": "+".join(cols),
                "auc_vs_normal": rk,
            })
        print("\n   解读：若「1/|ρ| 单独」的 ρ(|rel|) 与完整模型相当，说明数值轨的排序")
        print("   能力主要来自「分母小的键排前面」，而不是预报偏差幅度。ρ(|abs|) 在各")
        print("   种特征组合下都停在 0.32–0.34，绝对偏差基本学不到。")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        keys = ["stratum", "n", "median_abs_rel", "median_abs_dev", "median_score",
                "auc_vs_normal", "run_id", "bond"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n→ {os.path.relpath(args.out, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
