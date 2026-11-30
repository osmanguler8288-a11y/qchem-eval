#!/usr/bin/env python3
"""阈值敏感性测试 —— 只扫「数值偏差」这一类，拓扑变化不参与。

## 为什么必须把两类分开扫

`bad` 是由两件事拼出来的，它们的阈值性质完全不同：

  · **拓扑变化**（lost 18 + new 13 = 31）：临界点有没有，是**离散事件**。
    阈值怎么调它都不动 —— 复核已确认这 31 条与 0.20 无关。
  · **数值偏差**（paired 但 |rel_dev| ≥ 阈值）：**连续量截断**。
    阈值一动，正例集合就变，AP 也跟着变。

上一版把它们塞进一个总分里扫，得到「换个阈值排名会翻」的结论，但那个翻动
有相当部分来自 31 个恒定的正例在分母里被稀释/放大 —— 不是真正的阈值敏感性。
所以这一版只拿 346 个 paired 单元做分母，31 条拓扑样本全部排除。

## 另两处已经定下的规矩

1. **方法优劣以 AP 为准**（上一轮已确认核时预算表能自由翻转结论，见 v0.7 §5）。
2. **HIXYES 与 XUYCAV 整分子剔除**（`chk_cpfile.py` 确认的两个数据 bug）：
   HIXYES 两份 CPprop 的临界点坐标只差 1e-10 Å —— 同一份波函数跑了两遍，
   于是出现 |rel_dev| 高达 6.9 的假大偏差；XUYCAV 的 MLIP 侧 QTAIM 算在了
   起始几何上（几何裕度 0.158 Å），整分子最大偏差只有 0.055，是「假干净」。
   一个往分子端塞假信号，一个往分母里塞假好样本，都会直接搬动 AP。

用法：
    python thr_sweep2.py
    python thr_sweep2.py --thresholds 0.10,0.15,0.20,0.25,0.30
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget_eval as be
import ml_baseline as mb

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30)
DROP_MOL = {"HIXYES", "XUYCAV"}   # 见文件头第 2 条（chk_cpfile.py 里两个已确认的 bug）

SUBSETS = [
    ("r", ["r"]),
    ("r+len", ["r", "len"]),
    ("r+f0max", ["r", "f0max"]),
    ("r+f0shear", ["r", "f0shear"]),
    ("r+len+f0max", ["r", "len", "f0max"]),
    ("r+len+f0shear", ["r", "len", "f0shear"]),
    ("r+len+f0max+f0shear", ["r", "len", "f0max", "f0shear"]),
]
SINGLE = [("r_mlip", "r"), ("rel_len", "len"), ("f0_max", "f0max"),
          ("f0_stretch", "f0stretch"), ("f0_shear", "f0shear"), ("f1_max", "f1max")]


def load_units(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] != "paired":
                continue
            if not r["rel_dev"]:
                continue
            out.append({
                "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
                "group": r["group"], "elem_pair": r["elem_pair"],
                "status": r["status"],
                "r_mlip": float(r["r_mlip_A"]) if r["r_mlip_A"] else float("nan"),
                "rho_mlip": float(r["value_mlip"]) if r["value_mlip"] else float("nan"),
                "rel_dev": float(r["rel_dev"]),
                "bad": False,
            })
    return out


def design(units, af, cols):
    """按列名拼设计矩阵。列名与 _bond_forces 的五个量一一对应。"""
    rel = mb._rel_len(units)
    frows, _ = mb._bond_forces(units, af)
    fmap = {"f0max": 0, "f0mean": 1, "f0stretch": 2, "f0shear": 3, "f1max": 4}
    X = []
    for j, u in enumerate(units):
        row = []
        for c in cols:
            if c == "r":
                row.append(u["r_mlip"] if u["r_mlip"] == u["r_mlip"] else 3.0)
            elif c == "len":
                row.append(rel[j])
            elif c in fmap:
                row.append(frows[j][fmap[c]])
            else:
                raise SystemExit(f"未知列 {c}")
        X.append(row)
    return np.array(X, float)


def logo_scores(X, y, groups, seeds=(20261127, 7, 13)):
    """LeaveOneGroupOut 折外分数，多种子平均。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    logo = LeaveOneGroupOut()
    oof = np.zeros((len(seeds), len(y)))
    for si, seed in enumerate(seeds):
        for tr, te in logo.split(X, y, groups):
            if y[tr].sum() == 0 or y[tr].sum() == len(tr):
                oof[si, te] = 0.5
                continue
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(class_weight="balanced",
                                                 max_iter=2000, C=0.5))
            m.fit(X[tr], y[tr])
            oof[si, te] = m.predict_proba(X[te])[:, 1]
    return oof.mean(axis=0)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--forces", default=os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    ap.add_argument("--thresholds", default=",".join(str(t) for t in THRESHOLDS))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out_v2",
                                                 "thr_sweep_numeric.csv"))
    args = ap.parse_args(argv[1:])

    thrs = [float(t) for t in args.thresholds.split(",")]
    units = load_units(args.units)
    n_all = len(units)
    units = [u for u in units if u["mol_id"] not in DROP_MOL]
    af = mb.load_atomforce(args.forces)
    miss = sorted({u["run_id"] for u in units} - set(af))
    print(f"数值子集：paired {n_all} 个，剔除 {sorted(DROP_MOL)} 后 {len(units)} 个"
          f"（分子 {len(set(u['mol_id'] for u in units))} 个）")
    if miss:
        print(f"!! 缺力的 run：{', '.join(miss)}")

    groups = np.array([u["mol_id"] for u in units])
    rel = np.array([u["rel_dev"] for u in units])
    Xr = design(units, af, ["r"])

    print(f"\n{'阈值':>6}{'数值bad':>8}{'占比':>7}"
          + "".join(f"{n:>11}" for n, _ in SINGLE))
    print("-" * (21 + 11 * len(SINGLE)))
    rows = []
    for t in thrs:
        y = (np.abs(rel) >= t).astype(int)
        line = f"{t:>6.0%}{y.sum():>8}{y.mean():>7.1%}"
        for label, col in SINGLE:
            x = design(units, af, [col])[:, 0]
            ap = be.ap_score(x, y)
            line += f"{ap:>11.3f}"
            rows.append({"threshold": t, "n_bad": int(y.sum()),
                         "n_units": len(y), "kind": "single", "model": label,
                         "n_features": 1, "ap": round(float(ap), 4)})
        print(line)

    print(f"\nLOGO + 逻辑回归（多因素），同一批阈值：")
    print(f"{'阈值':>6}{'bad':>5}" + "".join(f"{n:>22}" for n, _ in SUBSETS))
    print("-" * (11 + 22 * len(SUBSETS)))
    best_at = {}
    for t in thrs:
        y = (np.abs(rel) >= t).astype(int)
        line = f"{t:>6.0%}{y.sum():>5}"
        for name, cols in SUBSETS:
            X = design(units, af, cols)
            s = logo_scores(X, y, groups)
            ap = be.ap_score(s, y)
            line += f"{ap:>22.3f}"
            rows.append({"threshold": t, "n_bad": int(y.sum()),
                         "n_units": len(y), "kind": "logo_lr", "model": name,
                         "n_features": len(cols), "ap": round(float(ap), 4)})
            best_at.setdefault(t, []).append((ap, name))
        print(line)

    # 排名是否翻转
    print("\n每个阈值下最好的那个组合，以及它与「只用键长」的差：")
    base = {t: dict((n, a) for a, n in v)["r"] for t, v in best_at.items()}
    head = "  " + f"{'阈值':>6}{'最好组合':>24}{'AP':>8}{'r 单独':>9}{'增量':>9}"
    print(head)
    for t in thrs:
        v = sorted(best_at[t], reverse=True)
        ap, name = v[0]
        print(f"  {t:>6.0%}{name:>24}{ap:>8.3f}{base[t]:>9.3f}{ap - base[t]:>+9.3f}")

    # 一致性判定：r 与最优组合在各阈值下的配对比较
    print("\n阈值敏感性判定：")
    for name, cols in SUBSETS:
        aps = [dict(((r["model"], r["threshold"]), r["ap"]) for r in rows
                    if r["kind"] == "logo_lr")[(name, t)] for t in thrs]
        d = np.diff(aps)
        tag = "单调" if (d >= -1e-9).all() or (d <= 1e-9).all() else "非单调"
        print(f"  {name:<24}" + " ".join(f"{a:.3f}" for a in aps)
              + f"   跨度 {max(aps) - min(aps):.3f} {tag}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
