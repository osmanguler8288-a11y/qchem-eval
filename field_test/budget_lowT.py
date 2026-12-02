#!/usr/bin/env python
"""低预算基线：10 / 20 / 30 / 40 核时下，各排序实际选中哪些分子、抓到几个严重问题。

对应 `docs/实验报告_R03_低预算基线与选中名单.md` 与执行计划 v0.3 的 §5 / §9。

## 与旧 `budget_tracks.py` 的区别

旧脚本的分母是「异常记录条数」（33 条），于是同一分子的 4–6 根坏键被数 4–6 次，
一个分子贵不贵、值不值得查，被记录条数稀释掉了。

本脚本按 R01 的结论改成**分子级主口径**：

    H(B)  S(B) 里确认含严重问题（grade 2）的分子数
    A(B)  S(B) 里确认含任意异常的分子数

同时保留记录条数作次口径，便于和旧表对上。

## 装篮规则（沿用旧实现，便于对照）

按分数从高到低遍历，**买不起就跳过、继续看下一个**（`continue`，不是 `break`）。
被跳过的记入 `skip_reason`，因为「因为太贵被跳过」和「因为分数低没进」是两件事。

## 两套成本口径（v0.3 §4.3）

    actual     账本里的实测核时（离线结果才有，新分子复核前拿不到）
    estimated  用原子数做的 log-log 回归，留一预测（新分子上线前唯一能拿到的）

主实验应当用 estimated 选、actual 结算。两者不一致时，`overspend` 会暴露出来。

用法：
    python budget_lowT.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_tracks as bt  # noqa: E402
import miss_audit as ma  # noqa: E402
import ml_baseline as mb  # noqa: E402
import two_track as tt  # noqa: E402

BUDGETS = (10, 20, 30, 40)
N_RAND = 2000


def load_labels():
    p = os.path.join(HERE, "eval_out_v2", "labels_mol.csv")
    return {r["mol_id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}


def load_cost(col):
    p = os.path.join(HERE, "eval_out_v2", "cost_estimate.csv")
    return {r["mol_id"]: float(r[col]) for r in csv.DictReader(open(p, encoding="utf-8"))}


def mol_scores(units, sc):
    """单元级分数 → 分子级取最大（沿用现有聚合方式，v0.3 §8 要求第一版不动它）。"""
    out = {}
    for i, u in enumerate(units):
        out[u["mol_id"]] = max(out.get(u["mol_id"], -1e9), float(sc[i]))
    return out


def pack(ms, cost, budget):
    """按分数从高到低装篮；买不起跳过并记原因。"""
    order = sorted(ms, key=lambda m: (-ms[m], m))
    picked, cum, log = [], 0.0, []
    for rank, m in enumerate(order, 1):
        c = cost.get(m)
        if c is None:
            log.append((rank, m, "", "no_cost", cum))
            continue
        if cum + c <= budget + 1e-9:
            cum += c
            picked.append(m)
            log.append((rank, m, c, "picked", cum))
        else:
            log.append((rank, m, c, "over_budget", cum))
    return picked, cum, log


def metrics(picked, labels, cost, budget):
    sev = [m for m in picked if labels[m]["label_severe"] == "1"]
    any_ = [m for m in picked if labels[m]["label_any"] == "1"]
    n_rec = sum(int(labels[m]["n_any"]) for m in picked)
    spent = sum(cost.get(m, 0.0) for m in picked)
    return {
        "n_reviewed": len(picked),
        "cost": spent,
        "overspend": round(spent - budget, 2),
        "H": len(sev), "A": len(any_),
        "H_rec": sum(int(labels[m]["n_severe"]) for m in picked),
        "A_rec": n_rec,
        "p_severe": len(sev) / len(picked) if picked else None,
        "p_any": len(any_) / len(picked) if picked else None,
        "r_severe": len(sev) / sum(1 for m in labels if labels[m]["label_severe"] == "1"),
        "r_any": len(any_) / sum(1 for m in labels if labels[m]["label_any"] == "1"),
        "sev": sev, "any": any_, "picked": picked,
    }


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--audit", default=os.path.join(HERE, "eval_out_v2", "audit_topo.csv"))
    ap.add_argument("--verdict", default=os.path.join(HERE, "eval_out_v2", "label_verdict.csv"))
    ap.add_argument("--relabel", default=os.path.join(HERE, "eval_out_v2", "label_relabel_deep.csv"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "eval_out_v2"))
    args = ap.parse_args(argv[1:])

    unc = ma.load_uncertain(args.relabel) if os.path.exists(args.relabel) else None
    units, dropped = ma.load_all(args.units, args.audit, args.verdict,
                                 strict=False, uncertain=unc)
    labels = load_labels()
    # 只保留有 confirmed 记录的分子（HIXYES/XUYCAV 全被判 bug，不进评测）
    mols = sorted(m for m in labels if int(labels[m]["n_confirmed"]) > 0)
    cost_a = load_cost("cost_actual_A")
    cost_e = load_cost("cost_est_A")

    af = mb.load_atomforce(os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    y = np.array([1 if u["bad"] else 0 for u in units])
    groups = np.array([u["mol_id"] for u in units])
    r = np.array([u["r_mlip"] if u["r_mlip"] == u["r_mlip"] else 3.0 for u in units], float)
    rel = np.array(mb._rel_len(units), float)
    absrel = np.abs(rel - 1.0)

    strategies = {
        "rule:len": r,
        "rule:len+relabs": (rankdata(r) + rankdata(absrel)) / 2.0,
    }
    for code in ("A1", "A2"):
        cols = bt.FEATURE_SETS[code][0]
        strategies[f"LR({code})"] = tt.logo_scores(
            tt.design(units, af, cols), y, groups, seeds=ma.SEEDS)

    ms = {k: mol_scores(units, v) for k, v in strategies.items()}
    # oracle：按真实严重等级排序，装篮规则与其它方法相同
    ms["oracle(按严重等级)"] = {m: (int(labels[m]["n_severe"]) * 100
                                    + int(labels[m]["n_any"])) for m in mols}

    print(f"分子 {len(mols)}｜严重分子 {sum(1 for m in mols if labels[m]['label_severe'] == '1')}"
          f"｜异常分子 {sum(1 for m in mols if labels[m]['label_any'] == '1')}")
    print(f"成本口径：actual 中位 {np.median([cost_a[m] for m in mols]):.1f}"
          f"｜estimated 中位 {np.median([cost_e[m] for m in mols]):.1f}")

    rows_sel, rows_met = [], []
    for cname, cost in (("actual", cost_a), ("estimated", cost_e)):
        for b in BUDGETS:
            print(f"\n{'=' * 96}\n成本口径 {cname}｜预算 {b} 核时\n{'=' * 96}")
            print("| 方法 | 选中 | 实花 | 严重H | 异常A | 严重率 | 异常率 | 严重召回 |")
            print("|---|---:|---:|---:|---:|---:|---:|---:|")
            for name in list(strategies) + ["oracle(按严重等级)"]:
                picked, spent, log = pack(ms[name], cost, b)
                m = metrics(picked, labels, cost_a, b)      # 花费用实际成本结算
                ps = "" if m["p_severe"] is None else f"{m['p_severe']:.0%}"
                pa = "" if m["p_any"] is None else f"{m['p_any']:.0%}"
                print(f"| {name} | {m['n_reviewed']} | {m['cost']:.1f} | {m['H']} | {m['A']} "
                      f"| {ps} | {pa} | {m['r_severe']:.0%} |")
                rows_met.append({"cost_basis": cname, "budget": b, "method": name,
                                 "n_reviewed": m["n_reviewed"], "cost_actual": round(m["cost"], 2),
                                 "overspend": m["overspend"], "H": m["H"], "A": m["A"],
                                 "H_records": m["H_rec"], "A_records": m["A_rec"],
                                 "p_severe": m["p_severe"], "p_any": m["p_any"],
                                 "r_severe": round(m["r_severe"], 3),
                                 "r_any": round(m["r_any"], 3),
                                 "selected": " ".join(m["picked"])})
                for rank, mol, c, reason, cum in log:
                    rows_sel.append({"cost_basis": cname, "budget": b, "method": name,
                                     "rank": rank, "mol_id": mol, "cost": c,
                                     "decision": reason, "cum_cost": round(cum, 2)})

            # 随机基线
            rng = np.random.default_rng(0)
            Hs, As, Ns, Cs = [], [], [], []
            for _ in range(N_RAND):
                perm = rng.permutation(mols)
                picked, cum = [], 0.0
                for m in perm:
                    if cum + cost[m] <= b + 1e-9:
                        picked.append(m)
                        cum += cost[m]
                mm = metrics(picked, labels, cost_a, b)
                Hs.append(mm["H"]); As.append(mm["A"])
                Ns.append(mm["n_reviewed"]); Cs.append(mm["cost"])
            print(f"| 随机（{N_RAND} 次） | {np.median(Ns):.0f} "
                  f"| {np.median(Cs):.1f} "
                  f"| {np.percentile(Hs,50):.0f} [{np.percentile(Hs,5):.0f}–{np.percentile(Hs,95):.0f}] "
                  f"| {np.percentile(As,50):.0f} [{np.percentile(As,5):.0f}–{np.percentile(As,95):.0f}] "
                  f"| — | — | — |")
            rows_met.append({"cost_basis": cname, "budget": b, "method": f"random({N_RAND})",
                             "n_reviewed": float(np.median(Ns)),
                             "cost_actual": float(np.median(Cs)), "overspend": "",
                             "H": float(np.percentile(Hs, 50)), "A": float(np.percentile(As, 50)),
                             "H_records": "", "A_records": "",
                             "p_severe": "", "p_any": "",
                             "r_severe": "", "r_any": "",
                             "selected": f"H p5-p95 {np.percentile(Hs,5):.0f}-{np.percentile(Hs,95):.0f}"})

    p1 = os.path.join(args.outdir, "selected_tasks.csv")
    with open(p1, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cost_basis", "budget", "method", "rank",
                                          "mol_id", "cost", "decision", "cum_cost"])
        w.writeheader()
        w.writerows(rows_sel)
    p2 = os.path.join(args.outdir, "metrics_lowT.csv")
    with open(p2, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cost_basis", "budget", "method", "n_reviewed",
                                          "cost_actual", "overspend", "H", "A",
                                          "H_records", "A_records", "p_severe", "p_any",
                                          "r_severe", "r_any", "selected"])
        w.writeheader()
        w.writerows(rows_met)
    print(f"\n写出 {p1}（{len(rows_sel)} 行）、{p2}（{len(rows_met)} 行）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
