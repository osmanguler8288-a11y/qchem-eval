#!/usr/bin/env python3
"""数值轨特征的「漏了一个变量」检验：`dr` 与 `|dr|`。

## 为什么要单独做这一步

查 §4.5（模型把绝对偏差第二大的一根排到 328/329）时发现：模型的排名和偏差幅度对不上。
回头翻特征表才看清 —— **模型用的是「最终键长 r」，从来没看过「键长变化量 dr」**。

而 ∇²ρ 的变化是由变化量驱动的：v0.2 就推过 `|Δ∇²ρ/∇²ρ| ≈ k·δ`，δ 就是 dr。
`r` 只知道键现在多长，不知道它原来多长，所以它测到的是「这根键长不长」，不是「变了多少」。

## 三个要回答的问题

1. **单变量**：`dr` / `|dr|` / `k_pair·|dr|` / `r_mlip` / `f0shear` 各自 AP 多少？
2. **能不能训**：直接把 `dr` 喂给 LOGO+LR，为什么反而变差？
   因为 |rel_dev| 与 dr 的关系是 **V 形**（变长变短都算异常），线性模型表达不了。
   显式加 `|dr|` 就应该能救 —— 验证。
3. **换算到预算**：在同一评估器、同一标签集上，零训练的 `|dr|` 和现用模型谁好？

## 一个必须注意的对比口径

`len`（= dr/r_ref，相对变化）与 `dr`（绝对变化）是两回事。
数值轨上 `len` 的 AP 只有 0.138，`dr` 是 0.766。
**这是「除以了不该除的分母」，和标签侧用 rel_dev 而不是 abs_dev 是同一个错。**

用法：
    python feature_dr.py
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_eval as be
import miss_audit as ma
import ml_baseline as mb
import two_track as tt

OUT = os.path.join(HERE, "eval_out_v2")
THR = 0.20


def load_dr(units_path):
    """(run_id, bond) -> dr_A。units.csv 里已有这一列，不必重算。"""
    d = {}
    with open(units_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dr_A"]:
                d[(r["run_id"], r["bond"])] = float(r["dr_A"])
    return d


def fit_k(units):
    """每个元素对拟 k：rel_dev ≈ −k·dr。只用 paired 单元，不碰标签阈值。"""
    by = defaultdict(list)
    for u in units:
        if u["status"] != "paired" or u["rel_dev"] is None:
            continue
        by[u["elem_pair"]].append((u["_dr"], u["rel_dev"]))
    k = {}
    for ep, v in by.items():
        a = np.array(v, float)
        if len(a) >= 3 and a[:, 0].std() > 1e-4:
            k[ep] = float(-np.sum(a[:, 0] * a[:, 1]) / np.sum(a[:, 0] ** 2))
    return k


def main(argv):
    up = os.path.join(OUT, "units.csv")
    units, rows, score_model, all_cost, cost_map, _med = ma.prepare(
        up, os.path.join(OUT, "audit_topo.csv"),
        os.path.join(HERE, "eqv2_stats", "atomforce.json"),
        os.path.join(OUT, "core_h.json"),
        verdict_path=os.path.join(OUT, "label_verdict.csv"), quiet=True)

    drmap = load_dr(up)
    for u in units:
        u["_dr"] = drmap.get((u["run_id"], u["bond"]), 0.0)
    k = fit_k(units)

    af = mb.load_atomforce(os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    frows, _ = mb._bond_forces(units, af)
    fsh = np.array([f[3] for f in frows], float)
    dr = np.array([u["_dr"] for u in units], float)
    rlen = np.array([u["r_mlip"] if u["r_mlip"] == u["r_mlip"] else 3.0 for u in units])
    groups = np.array([u["mol_id"] for u in units])
    y_all = np.array([1 if u["bad"] else 0 for u in units])

    # 数值轨子集（paired 且有 rel_dev）
    nu = [u for u in units if u["status"] == "paired" and u["rel_dev"] is not None]
    iy = np.array([1 if abs(u["rel_dev"]) >= THR else 0 for u in nu])
    ng = np.array([u["mol_id"] for u in nu])
    ndr = np.array([u["_dr"] for u in nu])
    kpair = np.array([abs(k.get(u["elem_pair"], 2.0) * u["_dr"]) for u in nu])
    nr = np.array([u["r_mlip"] if u["r_mlip"] == u["r_mlip"] else 3.0 for u in nu])
    af_idx = {id(u): i for i, u in enumerate(units)}
    nfsh = np.array([fsh[af_idx[id(u)]] for u in nu])

    print(f"单元 {len(units)}｜坏键 {y_all.sum()}｜集合成本 {all_cost:.1f} 核时")
    print(f"数值轨 {len(nu)}｜正例 {iy.sum()}｜正例率 {iy.mean():.2%}｜"
          f"现用模型 AP {be.ap_score(score_model, y_all):.3f}")

    def ap(name, sc, y):
        a = be.ap_score(np.asarray(sc, float), y)
        print(f"  {name:30s}{a:>7.3f}{a / y.mean():>8.1f}×")
        return a

    print("\n【数值轨单变量，不训练】")
    ap("dr（有符号）", ndr, iy)
    ap("|dr|", np.abs(ndr), iy)
    ap("k_pair × |dr|（v0.2 公式）", kpair, iy)
    ap("r_mlip（最终键长，现用）", nr, iy)
    ap("f0shear", nfsh, iy)

    print("\n【LOG O+LR：给线性模型能不能表达 V 形】")
    named = {}
    for name, cols in [("dr", [ndr]), ("dr + |dr|", [ndr, np.abs(ndr)]),
                       ("r + dr", [nr, ndr]), ("r + dr + f0shear", [nr, ndr, nfsh])]:
        X = np.column_stack(cols)
        s = tt.logo_scores(X, iy, ng)
        lo, hi = tt.jackknife(X, iy, ng)
        named[name] = s
        a = be.ap_score(s, iy)
        print(f"  {name:30s}{a:>7.3f}  [{lo:.3f}, {hi:.3f}]  {a / iy.mean():>5.1f}×")

    print("\n【换算到预算：同一评估器、同一标签集（41 根坏键）】")
    # 预算口径覆盖两轨全部 41 根坏键，所以这里要在**全单元**上重训一次，
    # 而不是拿数值轨子集（329）的分数去索引 356 个单元。
    X_all = np.column_stack([dr, np.abs(dr)])
    s_dr2_all = tt.logo_scores(X_all, y_all, groups)
    mol_idx = be.mol_index([u["run_id"] for u in units])
    keys = np.array([u["r_mlip"] if u["r_mlip"] == u["r_mlip"] else 3.0 for u in units])
    cand = [("现用模型 r+f0shear", score_model),
            ("|dr|（零训练）", np.abs(dr)),
            ("dr + |dr|（LOGO）", s_dr2_all)]
    print(f"  {'预算':>6}" + "".join(f"{n:>20s}" for n, _ in cand))
    for b in (40.0, 100.0, 200.0):
        line = f"  {b:>6.0f}"
        for _n, s in cand:
            _k, caught, tot, _p, _sp = be.evaluate_coreh(
                y_all, mol_idx, s, b, cost_map, keys)
            line += f"{caught / tot * 100:>19.1f}%"
        print(line)
    print("\n  AP（全 41 根坏键）：" + "  ".join(
        f"{n}={be.ap_score(s, y_all):.3f}" for n, s in cand))

    print("\n【收尾：同一个坑出现两次】")
    print("  标签侧：用 rel_dev（相对）而非 abs_dev → 碘的分母小排名虚高，C5-C6 排 328")
    print("  特征侧：用 len=dr/r_ref（相对）而非 dr → 数值轨 AP 0.138 vs 0.766")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
