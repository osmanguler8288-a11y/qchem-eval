#!/usr/bin/env python3
"""逐原子力的消融：把「力到底有没有独立信息」从「特征太多稀释了」里拆出来。

## 为什么要单独做这一步

`ml_baseline.py --forces` 一次性把 4 个力特征全塞进模型，结果是 GBDT 40 核时
从 29% 掉到 4%、XGBoost 从 25% 掉到 4%，而 200 核时又都升到 79%。这个模式是
**方差**的典型样子，不是「没有信号」也不是「有信号」——12 个特征、48 个正例，
树模型会在力这几列上挑一个恰好在这批分子上成立的阈值，换一组分子就崩。

所以这里只做一件事：**把特征数压到 1–3 个，用最不容易过拟合的模型（带 L2 的
逻辑回归）**，看力能不能在 `r_mlip` 之外再加一点。逻辑回归在 48 个正例上几乎
不会过拟合，它给出的分数就是「这批数据里有多少线性可用的信息」的下界。

## 判据不是 AP，是核时预算下的召回

AP 只是排序质量的摘要。真正要回答的问题是「给你 40 / 100 / 200 核时去复核，
能捞出多少个坏键」。所以每个子集都写一份 `scores_*.csv`，交给
`budget_eval.py --scores-dir` 用同一把尺子算 —— 和规则、随机基线同一张表。

用法：
    python force_ablation.py                      # 写 eval_out_v2/ml_ablate/
    python budget_eval.py --units eval_out_v2/units.csv --level coreh \
        --coreh eval_out_v2/core_h.json --legal \
        --scores-dir eval_out_v2/ml_ablate
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_eval as be      # noqa: E402
import ml_baseline as mb      # noqa: E402

PAIRS = ("C-Ti", "Cl-Ti", "N-Ti", "S-Ti", "C-C")

# (名字, 用哪些列)。名字会变成 scores_<名字>.csv，别带空格。
SUBSETS = [
    ("r_mlip", ["r"]),
    ("r+f0max", ["r", "f0max"]),
    ("r+f0mean", ["r", "f0mean"]),
    ("r+f0max+f0mean", ["r", "f0max", "f0mean"]),
    ("r-f0str", ["r", "nstr"]),
    ("r+f0shr", ["r", "shr"]),
    ("r+f0max-f0str", ["r", "f0max", "nstr"]),
    ("r+f0max-f0str+shr", ["r", "f0max", "nstr", "shr"]),
    ("r+all5", ["r", "f0max", "f0mean", "nstr", "shr", "f1max"]),
    ("r+rel+pair", ["r", "rel", "r3b", "pair"]),
    ("r+rel+pair+f0max", ["r", "rel", "r3b", "pair", "f0max"]),
    ("geo+force13", ["r", "rel", "r3b", "pair", "f0max", "f0mean", "nstr", "shr", "f1max"]),
]


def build():
    units = []
    with open(os.path.join(HERE, "eval_out_v2", "units.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] == "undefined":
                continue
            units.append({
                "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
                "group": r["group"], "elem_pair": r["elem_pair"],
                "status": r["status"],
                "r_mlip": float(r["r_mlip_A"]) if r["r_mlip_A"] else float("nan"),
                "bad": r["label"] == "bad",
            })
    af = mb.load_atomforce(os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    frows, fnames = mb._bond_forces(units, af)
    F = np.nan_to_num(np.asarray(frows, float))
    cols = {
        "r": np.array([u["r_mlip"] for u in units]),
        "rel": np.array(mb._rel_len(units)),
        "r3b": np.array([1.0 if u["group"] == "R3b" else 0.0 for u in units]),
        # 拉伸取负：单变量筛查里 f0_stretch 的**反向** AP 更高（0.326 vs 0.135），
        # 也就是「模型想把键压短的更可疑」。这个符号不能靠猜，得照数据来。
        "f0max": F[:, 0], "f0mean": F[:, 1], "nstr": -F[:, 2], "shr": F[:, 3],
        "f1max": F[:, 4],
    }
    y = np.array([1 if u["bad"] else 0 for u in units])
    groups = np.array([u["mol_id"] for u in units])
    keys = [(u["run_id"], u["bond"]) for u in units]
    return units, cols, y, groups, keys


def onehot(units, pairs=PAIRS):
    """元素对 one-hot。5 类是低基数，且「Ti-Cl 的键本来就容易被拉长」这类
    先验是真的，所以留一组 one-hot 作对照。"""
    return np.column_stack([
        np.array([1.0 if u["elem_pair"] == p else 0.0 for u in units]) for p in pairs])


def design(units, cols, want):
    parts = []
    for w in want:
        parts.append(onehot(units) if w == "pair" else cols[w].reshape(-1, 1))
    return np.hstack(parts)


def main() -> int:
    units, cols, y, groups, keys = build()
    n = len(y)
    outdir = os.path.join(HERE, "eval_out_v2", "ml_ablate")
    os.makedirs(outdir, exist_ok=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    logo = LeaveOneGroupOut()
    print(f"样本 {n}｜bad {int(y.sum())}｜组 {len(set(groups))}"
          f"｜随机 AP 基准 {y.mean():.3f}\n")
    print(f"{'子集':24s}{'特征数':>6}{'AP':>8}   说明")
    rows = []
    for name, want in SUBSETS:
        X = design(units, cols, want)
        oof = np.full(n, 0.5)
        for tr, te in logo.split(X, y, groups):
            if y[tr].sum() == 0:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(
                class_weight="balanced", max_iter=2000, C=0.5))
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        ap = be.ap_score(oof, y)
        rows.append((name, X.shape[1], ap))
        with open(os.path.join(outdir, f"scores_{name}.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["run_id", "bond", "score"])
            w.writeheader()
            w.writerows([{"run_id": k[0], "bond": k[1], "score": round(float(s), 6)}
                         for k, s in zip(keys, oof)])
        print(f"{name:24s}{X.shape[1]:>6}{ap:8.3f}   {', '.join(want)}")

    base = dict((r[0], r[2]) for r in rows)["r_mlip"]
    print(f"\n相对只用 r_mlip（AP {base:.3f}）的增量：")
    for name, k, ap in sorted(rows, key=lambda x: -x[2]):
        if name == "r_mlip":
            continue
        print(f"  {name:24s}{ap - base:+7.3f}   ({k} 个特征)")
    print(f"\n-> {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
