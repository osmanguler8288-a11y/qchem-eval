#!/usr/bin/env python3
"""双轨分析：临界点变化（拓扑）与数值偏差分开建基线，不再合成一个总分。

## 为什么必须分开

上一轮把它们混在一起，得到一个「力特征只有 +0.074、一加就被冲掉」的糊结论。
分层之后才看清两件事：

  · **数值偏差**：力特征全部低于 `r_mlip` 单变量（0.163 vs 0.32/0.33），
    加进去反而让 LOGO+LR 从 0.136 掉到 0.108。
  · **临界点变化**：力特征首次超过 `r_mlip`（0.322 vs 0.290）。

也就是说，力这个信号**只对拓扑变化有用，对数值偏移有害**。混在一起看，
35% 的正例不在力的射程内，两边的效应互相抵消 —— 正好互相掩盖。

所以这一版分两轨，每轨各给一个基线，各报一个 AP，**不做任何加权求和**。

## 这一版相对上一版的三处收紧

1. **剔除两个确认的数据 bug**（见 `chk_cpfile.py`）：
   HIXYES 两侧 CPprop 临界点坐标只差 1e-10 Å（同一份波函数跑了两遍）；
   XUYCAV 的 MLIP 侧 QTAIM 算在了起始几何上（几何裕度 0.158 Å，远超噪声）。
   这两个分子一个给出 6.9 的假大偏差、一个给出 0.055 的假干净，都会直接搬动 AP。
2. **剔除 6 条复核不通过的拓扑标签**（见 `audit_topo.csv` 的 class=suspect）。
3. **AP 给折刀区间**：每次剔掉一个分子重算，看单个分子能把 AP 搬多少。
   14 个正例上，点估计没有区间就没法解读。

用法：
    python two_track.py
    python two_track.py --task topo
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget_eval as be
import ml_baseline as mb

HERE = os.path.dirname(os.path.abspath(__file__))
EXCLUDE_MOL = {"HIXYES", "XUYCAV"}
THR = 0.20

SUB_TOPO = [
    ("r", ["r"]),
    ("r+len", ["r", "len"]),
    ("r+f0max", ["r", "f0max"]),
    ("r+f0shear", ["r", "f0shear"]),
    ("r+f0stretch", ["r", "f0stretch"]),
    ("r+f0max+f0shear", ["r", "f0max", "f0shear"]),
    ("r+len+f0max+f0shear", ["r", "len", "f0max", "f0shear"]),
]
SUB_NUM = SUB_TOPO + [
    ("r+len+all5", ["r", "len", "f0max", "f0mean", "f0stretch", "f0shear"]),
]
SINGLE = [("r_mlip", "r"), ("rel_len", "len"), ("f0_max", "f0max"),
          ("f0_mean", "f0mean"), ("f0_stretch", "f0stretch"), ("f0_shear", "f0shear")]


def load_units(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "absent":
                continue
            out.append({
                "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
                "group": r["group"], "elem_pair": r["elem_pair"],
                "status": r["status"],
                "r_mlip": float(r["r_mlip_A"]) if r["r_mlip_A"] else float("nan"),
                "rho_mlip": float(r["value_mlip"]) if r["value_mlip"] else float("nan"),
                "rel_dev": float(r["rel_dev"]) if r["rel_dev"] else None,
            })
    return out


def audited_drop(path):
    """复核判为可疑的 (run_id, bond)。"""
    drop = set()
    if not os.path.exists(path):
        return drop
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["class"] == "suspect":
                drop.add((r["run_id"], r["bond"]))
    return drop


def verdict_drop(path, also_marginal=False, uncertain=None):
    """固定标签集：剔掉 data_bug 与 label_error，其余全留。

    为什么这个规则是固定的、不再随结果调：
      · data_bug   —— 已复核为数据错误（HIXYES 两侧同一份波函数、XUYCAV 算在
                      起始几何），不是标签问题，任何口径下都该剔；
      · label_error —— 与 Multiwfn 自己的键路径图矛盾（实测只有 HIXYES 那几条）；
      · candidate  —— 拓扑轨 27 条。它们**忠实反映 Multiwfn 输出**（28/31 与图
                      一致，3 条矛盾全在数据 bug 分子上），但搜索完整性未证，
                      所以"是否真的发生拓扑变化"仍待定向重搜。不剔，是因为目前
                      没有任何证据说它们是错的；标注为待确认即可。
      · definite / marginal —— 数值轨 14 条全为真。5 条 marginal 只是离阈值近，
                      按红线 1 不能因为"接近 20%"就叫噪声，所以默认保留。

    also_marginal=True 是敏感性变体：把 5 条边缘样本也剔掉，看结论会不会靠它们。

    uncertain 是 v0.13 加的严格口径（用户要求「不把存疑记录当正常」）：
    传一个 {(run_id, bond)} 集合，其中的标签从正例里剔掉。**默认 None 不改任何
    历史数字** —— 严格口径是并列的第二列，不是替换。理由：一旦把默认口径改掉，
    v0.9~v0.12 的召回率就全部不可复现了，而「严格口径更好」这件事本身还没被数据证明。
    """
    drop = set()
    if not os.path.exists(path):
        return drop
    # retracted 是 v0.13 引入的：加强搜索在缺失侧补出了这条边，说明原标签
    # 是搜索漏点而不是真实变化。它只出现在 label_verdict_deep.csv 里，
    # 旧文件不含该取值，所以这一行不改变任何历史数字。
    bad = {"data_bug", "label_error", "retracted"}
    if also_marginal:
        bad.add("marginal")
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["verdict"] in bad:
                drop.add((r["run_id"], r["bond"]))
    if uncertain:
        # 调用方负责只传本次标签表里存在的键；这里不做存在性检查，
        # 因为多出来的键不会命中任何 unit，等于无害。
        drop |= set(uncertain)
    return drop


def design(units, af, cols):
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
            else:
                row.append(frows[j][fmap[c]])
        X.append(row)
    return np.array(X, float)


def logo_scores(X, y, groups, seeds=(20261127, 7, 13)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    oof = np.zeros((len(seeds), len(y)))
    for si, seed in enumerate(seeds):
        for tr, te in LeaveOneGroupOut().split(X, y, groups):
            if y[tr].sum() == 0 or y[tr].sum() == len(tr):
                oof[si, te] = 0.5
                continue
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(class_weight="balanced",
                                                 max_iter=2000, C=0.5))
            m.fit(X[tr], y[tr])
            oof[si, te] = m.predict_proba(X[te])[:, 1]
    return oof.mean(axis=0)


def jackknife(X, y, groups, seeds=(20261127,)):
    """每次剔一个分子重算 AP，返回 (lo, hi)。用来量化单分子影响力。"""
    aps = []
    for g in sorted(set(groups.tolist())):
        keep = groups != g
        if y[keep].sum() < 3:
            continue
        s = logo_scores(X[keep], y[keep], groups[keep], seeds=seeds)
        aps.append(be.ap_score(s, y[keep]))
    aps = [a for a in aps if a == a]
    return (float(np.min(aps)), float(np.max(aps))) if aps else (float("nan"), float("nan"))


def report(task, units, af, subsets, out_csv):
    groups = np.array([u["mol_id"] for u in units])
    y = np.array([1 if u["_pos"] else 0 for u in units])
    print(f"\n{'=' * 78}")
    print(f"轨道 {task}：单元 {len(units)}｜正例 {y.sum()}｜分子 {len(set(groups.tolist()))}"
          f"｜正例率 {y.mean():.1%}")
    print(f"{'=' * 78}")

    rows = []
    print(f"\n单变量 AP（不训练，直接看排序）：")
    print(f"  {'特征':<14}{'AP':>8}{'随机基线':>10}")
    base = y.mean()
    for label, col in SINGLE:
        x = design(units, af, [col])[:, 0]
        ap = be.ap_score(x, y)
        print(f"  {label:<14}{ap:>8.3f}{base:>10.3f}")
        rows.append({"task": task, "kind": "single", "model": label,
                     "n_features": 1, "ap": round(float(ap), 4),
                     "ap_jk_lo": "", "ap_jk_hi": ""})

    print(f"\nLOGO + 逻辑回归（按分子留一，多种子平均）：")
    print(f"  {'组合':<24}{'k':>3}{'AP':>8}{'折刀区间':>18}")
    for name, cols in subsets:
        X = design(units, af, cols)
        s = logo_scores(X, y, groups)
        ap = be.ap_score(s, y)
        lo, hi = jackknife(X, y, groups)
        print(f"  {name:<24}{len(cols):>3}{ap:>8.3f}   [{lo:.3f}, {hi:.3f}]")
        rows.append({"task": task, "kind": "logo_lr", "model": name,
                     "n_features": len(cols), "ap": round(float(ap), 4),
                     "ap_jk_lo": round(lo, 4), "ap_jk_hi": round(hi, 4)})

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {os.path.relpath(out_csv, HERE)}")
    return rows


def main(argv):
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap_.add_argument("--audit", default=os.path.join(HERE, "eval_out_v2", "audit_topo.csv"))
    ap_.add_argument("--forces", default=os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    ap_.add_argument("--task", choices=("topo", "numeric", "both"), default="both")
    ap_.add_argument("--strict", action="store_true",
                     help="额外剔除阈值边缘的数值样本（敏感性变体）")
    ap_.add_argument("--verdict", default=os.path.join(HERE, "eval_out_v2", "label_verdict.csv"))
    args = ap_.parse_args(argv[1:])

    units = load_units(args.units)
    n0 = len(units)
    units = [u for u in units if u["mol_id"] not in EXCLUDE_MOL]
    drop = verdict_drop(args.verdict, also_marginal=args.strict)
    if args.strict:
        print("[strict] 额外剔除 5 条阈值边缘的数值样本")
    n_drop_audit = sum(1 for u in units if (u["run_id"], u["bond"]) in drop)
    units = [u for u in units if (u["run_id"], u["bond"]) not in drop]
    print(f"单元：{n0}（去掉 absent）→ 剔除 {sorted(EXCLUDE_MOL)} 与复核可疑标签后 {len(units)}")
    print(f"  其中因复核可疑被剔 {n_drop_audit} 条")
    af = mb.load_atomforce(args.forces)

    if args.task in ("topo", "both"):
        tu = []
        for u in units:
            if u["status"] == "paired":
                tu.append({**u, "_pos": False})
            elif u["status"] in ("lost", "new"):
                tu.append({**u, "_pos": True})
        report("topo 临界点变化", tu, af, SUB_TOPO,
               os.path.join(HERE, "eval_out_v2", "topo_baseline.csv"))

    if args.task in ("numeric", "both"):
        nu = []
        for u in units:
            if u["status"] == "paired" and u["rel_dev"] is not None:
                nu.append({**u, "_pos": abs(u["rel_dev"]) >= THR})
        report("numeric 数值偏差", nu, af, SUB_NUM,
               os.path.join(HERE, "eval_out_v2", "numeric_baseline.csv"))

        pos = sorted([u for u in nu if u["_pos"]], key=lambda u: -abs(u["rel_dev"]))
        print(f"\n{len(pos)} 个数值偏差样本（|rel_dev| ≥ {THR:.0%}）逐条：")
        print(f"  {'run':14s}{'bond':11s}{'rel_dev':>9}{'r_ref':>7}{'r_mlip':>8}"
              f"{'dr':>7}{'值_ref':>10}{'值_mlip':>10}")
        for u in pos:
            print(f"  {u['run_id']:14s}{u['bond']:11s}{u['rel_dev']:>+9.3f}"
                  f"{'':>7}{u['r_mlip']:>8.3f}{'':>7}{u['rho_mlip']:>10.4f}")
        dev = np.array([abs(u["rel_dev"]) for u in pos])
        print(f"\n  偏差分布：最小 {dev.min():.3f}｜中位 {np.median(dev):.3f}"
              f"｜最大 {dev.max():.3f}")
        band = ((dev >= 0.20) & (dev < 0.26)).sum()
        print(f"  落在 0.20–0.26 这一档的：{band}/{len(dev)}"
              f" —— 只是刚过线，阈值挪到 0.26 就全部消失")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
