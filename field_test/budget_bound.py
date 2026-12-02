#!/usr/bin/env python
"""20 核时的理想上界：精确背包，取代 `budget_lowT.py` 的贪心扫描。

对应 `docs/实验报告_R04_20核时理想上界与可达性.md` 与执行计划 v0.3 的 §5。

## 为什么必须精确算

`budget_lowT.py` 的「达到规则 40 效果所需 21 核时」是**扫描预算 + 贪心装篮**
得到的：它只沿某一条排序往下买，不会为了凑 H 而换组合。真正的上界要问：

    在 Σcost ≤ B 的所有分子子集里，H 最大能是多少？

这是 0/1 背包，26 个分子可以精确求解，不应该用启发式冒充上界。

## 算法

不让背包对 cost 做 DP（浮点、精度、还要扫 B），改对**目标**做 DP：

    dp[h][a] = 达到「h 个严重分子、a 个异常分子」所需的最小成本

h ≤ 10、a ≤ 12，状态只有 11×13，每个分子推一次，O(n·11·13)，精确且不涉及精度损失。
之后对 dp 做「至少」方向的二维前缀最小值，就能回答任意 (H,A) 目标的最低成本。

于是三个问题一次算完：

  max H @ B          在 dp 里找 cost ≤ B 的最大 h
  min cost for (H,A) 直接查表
  挑战目标是否可达    min_cost(H_rule40, A_rule40) ≤ 20 ?

## 两种成本口径

  actual     实测核时
  estimated  原子数 log-log 回归的留一预测

估计成本下同一套 DP 重算一次，看误差是否吞掉可行性。

用法：
    python budget_bound.py
    python budget_bound.py --boot 2000
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEV_MAX = 10
ANY_MAX = 12
INF = float("inf")


def load():
    labels = {r["mol_id"]: r for r in csv.DictReader(
        open(os.path.join(HERE, "eval_out_v2", "labels_mol.csv"), encoding="utf-8"))}
    cost = {r["mol_id"]: r for r in csv.DictReader(
        open(os.path.join(HERE, "eval_out_v2", "cost_estimate.csv"), encoding="utf-8"))}
    mols = sorted(m for m in labels if int(labels[m]["n_confirmed"]) > 0)
    return labels, cost, mols


def dp_min_cost(mols, H, A, cost, hs, as_):
    """dp[h][a] = 达到恰好 h 个严重、a 个异常的最小成本。"""
    hmax = min(SEV_MAX, sum(hs.values()))
    amax = min(ANY_MAX, sum(as_.values()))
    dp = [[INF] * (amax + 1) for _ in range(hmax + 1)]
    dp[0][0] = 0.0
    for m in mols:
        c, h, a = cost[m], hs[m], as_[m]
        for i in range(hmax, -1, -1):
            for j in range(amax, -1, -1):
                if dp[i][j] == INF:
                    continue
                ni, nj = min(hmax, i + h), min(amax, j + a)
                if dp[i][j] + c < dp[ni][nj]:
                    dp[ni][nj] = dp[i][j] + c
    # 转成「至少」语义：atleast[i][j] = min over i'>=i, j'>=j
    at = [[INF] * (amax + 1) for _ in range(hmax + 1)]
    for i in range(hmax, -1, -1):
        for j in range(amax, -1, -1):
            best = dp[i][j]
            if i + 1 <= hmax:
                best = min(best, at[i + 1][j])
            if j + 1 <= amax:
                best = min(best, at[i][j + 1])
            at[i][j] = best
    return at


def max_h_within(at, budget):
    """预算内能达到的最大严重分子数，以及同预算的最大异常分子数。"""
    hmax = 0
    for i in range(len(at)):
        if at[i][0] <= budget + 1e-9:
            hmax = i
    amax = 0
    for j in range(len(at[0])):
        if at[0][j] <= budget + 1e-9:
            amax = j
    # 双目标：先 H 后 A
    best = (0, 0)
    for i in range(len(at)):
        for j in range(len(at[0])):
            if at[i][j] <= budget + 1e-9 and (i, j) > best:
                best = (i, j)
    return hmax, amax, best


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=0, help="分子级重采样次数，0 关闭")
    args = ap.parse_args(argv[1:])

    labels, cost, mols = load()
    hs = {m: int(labels[m]["n_severe"]) > 0 for m in mols}
    as_ = {m: int(labels[m]["label_any"]) > 0 for m in mols}
    ca = {m: float(cost[m]["cost_actual_A"]) for m in mols}
    ce = {m: float(cost[m]["cost_est_A"]) for m in mols}
    nH, nA = sum(hs.values()), sum(as_.values())
    print(f"分子 {len(mols)}｜严重 {nH}｜异常 {nA}")
    print(f"注意：YUPCIV 单分子 46.1 核时，任何 ≤40 档都装不进，"
          f"因此 ≤40 档的严重召回上限是 {nH-1}/{nH} = {(nH-1)/nH:.0%}\n")

    out = {}
    for tag, c in (("actual", ca), ("estimated", ce)):
        at = dp_min_cost(mols, hs, as_, c, hs, as_)
        out[tag] = at
        print(f"{'=' * 80}\n成本口径 {tag}\n{'=' * 80}")
        print("| 预算 | max H | max A | 双目标最优 (H,A) |")
        print("|---:|---:|---:|---|")
        for b in (10, 20, 24, 30, 40):
            h, a, best = max_h_within(at, b)
            print(f"| {b} | {h} | {a} | {best} |")
        print("\n| 目标 (H,A) | 最低成本 | 是否 ≤20 |")
        print("|---|---:|---|")
        for h, a in ((4, 4), (3, 3), (4, 5), (5, 5), (6, 6), (nH, nA)):
            if h > len(at) - 1 or a > len(at[0]) - 1:
                continue
            v = at[h][a]
            print(f"| ({h},{a}) | {'不可达' if v == INF else f'{v:.1f}'} | "
                  f"{'—' if v == INF else ('是' if v <= 20 + 1e-9 else '否')} |")

    # ---- 挑战目标判定
    print(f"\n{'=' * 80}\n挑战目标判定\n{'=' * 80}")
    for tag in ("actual", "estimated"):
        at = out[tag]
        v = at[4][4]
        print(f"  {tag:10s} 达到 规则40(H=4,A=4) 的最低成本 = "
              f"{'不可达' if v == INF else f'{v:.1f} 核时'}"
              f"{'' if v == INF else (' → 20 核时可达' if v <= 20 else f' → 超 20 核时 {v-20:+.1f}')}")

    # ---- 分子级 bootstrap
    if args.boot:
        print(f"\n{'=' * 80}\n分子级 bootstrap（{args.boot} 次）\n{'=' * 80}")
        rng = np.random.default_rng(0)
        H20, need = [], []
        for _ in range(args.boot):
            idx = rng.integers(0, len(mols), len(mols))
            sub = [mols[i] for i in sorted(set(idx))]
            if len(sub) < 8:
                continue
            hs2 = {m: hs[m] for m in sub}
            as2 = {m: as_[m] for m in sub}
            ca2 = {m: ca[m] for m in sub}
            at2 = dp_min_cost(sub, hs2, as2, ca2, hs2, as2)
            H20.append(max_h_within(at2, 20)[0])
            need.append(at2[4][4] if len(at2) > 4 and len(at2[0]) > 4 else INF)
        H20 = np.array(H20)
        need = np.array([x for x in need if x < INF])
        print(f"  20 核时 max H：中位 {np.median(H20):.0f}"
              f"［{np.percentile(H20,5):.0f}–{np.percentile(H20,95):.0f}］")
        if len(need):
            print(f"  达到 (4,4) 的最低成本：中位 {np.median(need):.1f}"
                  f"［{np.percentile(need,5):.1f}–{np.percentile(need,95):.1f}］"
                  f"｜≤20 的比例 {np.mean(need <= 20):.2f}")

    # ---- 落盘
    p = os.path.join(HERE, "eval_out_v2", "bound_lowT.csv")
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cost_basis", "H_target", "A_target", "min_cost"])
        for tag, at in out.items():
            for i in range(len(at)):
                for j in range(len(at[0])):
                    w.writerow([tag, i, j, "" if at[i][j] == INF else round(at[i][j], 3)])
    print(f"\n写出 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
