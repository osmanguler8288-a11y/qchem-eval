#!/usr/bin/env python3
"""第三步的抽样设计：自然集 A（比例分层）+ 难例集 B（按弛豫位移取尾部）。

设计原则（**在看结果之前冻结**，写死在本文件里）：

1) A 集是「自然抽样」，所以按**比例分层**分配，不做均匀分配。
   理由是我们要估的是一个比例——「Ti–C 单元里有多大比例会不可信」。
   均匀分层会人为放大稀有层，算出来的比例不能代表总体；若要放大可疑层，
   必须事后按层权重加权回去。这里选择直接比例分配，最省解释成本。

2) 分层变量用**一级配位碳数** n_TiC（Ti–C ≤ 3.00 Å 的碳个数），
   它是 hapticity 的可算代理：1 = η¹ 烷基/羰基，2–4 = η²/η³，
   5–6 = 单个 Cp，7–10 = 双 Cp 或 Cp+多羰基，11+ = 高配位拥挤体系。
   注意 n_TiC 是我们自己数距离得到的，不依赖任何 QTAIM 结果。

3) B 集（难例）只按**输入侧的几何扰动**挑：EqV2 弛豫相对 tmQM+ 几何的
   Ti–C 键长最大变化量 δ 的前 5 名。绝不能用标签挑——那是循环论证。
   代价是 B 集回答不了「模型在多大比例上出错」，只能回答「在最不利情形下
   错到什么程度」。

4) 三个先导分子（TISHEI / BARQIV / XUYCAV）从 A 集剔除。
   它们已经被反复看过、也参与过规则调参，放进「自然抽样」里等于用训练数据
   冒充测试数据。

5) 原子数上限默认 50。原因不是科学而是算力：参照侧每个分子要一次
   PBE0-D3BJ/def2-TZVP 单点 + 一次 Multiwfn，55 原子的 XUYCAV 已经是
   可接受的边界。上限要在报告里写明，因为它把双 Cp 大体系截掉了一部分。

6) **只取中性分子**（charge = 0）。EqV2 这条链路没有任何电荷/自旋输入，
   它看到的就是一团中性原子；拿阴离子去比，测的是「模型不知道电荷」这个
   平凡结论，而不是「几何误差怎么污染 QTAIM」。tmQM+ 里 347 个 Ti 分子
   有 335 个中性，剔除代价可以忽略。

用法：
    python sample_design.py ti_pool.csv [--relax relax_pool.json] --out sample/
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

SEED = 20261127
PILOT = ("TISHEI", "BARQIV", "XUYCAV")
MAX_ATOMS = 50
N_A = 20
N_B = 5

# 层名 -> (左闭, 右开) 的 n_TiC 区间
STRATA = {
    "h1":    (1, 2),      # η¹：烷基 / 羰基 / 氰基
    "h2_4":  (2, 5),      # η²/η³：烯烃、烯丙基
    "h5_6":  (5, 7),      # 单 Cp 为主
    "h7_10": (7, 11),     # 双 Cp / Cp + 多羰基
    "h11p":  (11, 99),    # 高配位
}



def assert_eligible(df, pool, max_atoms, charges, tag):
    """落地前再查一遍：抽出来的每个分子都必须满足**同一套**过滤条件。

    背景：δ（弛豫前后 Ti–C 最大键长变化）最初是在 130 个 ≤55 原子里算的，
    而可用池是 93 个 ≤50 原子，于是 B 集按 δ 取头部时选进了 3 个 ≤55 原子、
    含阴离子的分子（TIBXAD / DIJBIJ / DUMNAA，n_atoms 与 charge 都是 NaN）。
    现在的修法是先与可用池取交集再排序——**子集保持原序，所以交集的 top-5
    就是可用池里的 top-5，没有残余偏差**。这个断言把这条固定下来。
    """
    bad = []
    for _, r in df.iterrows():
        if r["mol_id"] not in set(pool["mol_id"]):
            bad.append((r["mol_id"], "不在可用池"))
        elif int(r["n_atoms"]) > max_atoms:
            bad.append((r["mol_id"], f"n_atoms={int(r['n_atoms'])}>{max_atoms}"))
        elif int(r["charge"]) not in charges:
            bad.append((r["mol_id"], f"charge={int(r['charge'])}"))
    if bad:
        raise SystemExit(f"{tag} 集违反过滤条件：" + "; ".join(f"{m}({w})" for m, w in bad))
    print(f"  ✓ {tag} 集 {len(df)} 个全部满足：n_atoms≤{max_atoms}、"
          f"电荷∈{sorted(charges)}、在可用池内")


def stratum_of(n_tic: int) -> str:
    for name, (lo, hi) in STRATA.items():
        if lo <= n_tic < hi:
            return name
    return "h11p"


def allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """按比例分配 total 个名额，最大余数法。

    某层不足 1 个名额但非空时，至少给 1 个——否则那一层完全不可见，
    而「某层一个都没抽到」在报告里是解释不清的。
    """
    pop = sum(counts.values())
    if pop == 0:
        return {k: 0 for k in counts}
    raw = {k: total * v / pop for k, v in counts.items()}
    base = {k: int(np.floor(v)) for k, v in raw.items()}
    # 非空层保底 1
    for k, v in counts.items():
        if v > 0 and base[k] == 0:
            base[k] = 1
    while sum(base.values()) > total:            # 保底导致超发时，从最大的层扣
        k = max(base, key=lambda x: base[x])
        if base[k] <= 1:
            break
        base[k] -= 1
    rest = total - sum(base.values())
    order = sorted(raw, key=lambda k: raw[k] - np.floor(raw[k]), reverse=True)
    for k in order[:max(0, rest)]:
        if counts[k] > base[k]:
            base[k] += 1
    # 层容量不够时把溢出名额转给还有余量的层
    for k in sorted(base, key=lambda x: -counts[x]):
        while base[k] > counts[k]:
            base[k] -= 1
            for k2 in sorted(base, key=lambda x: -counts[x]):
                if base[k2] < counts[k2]:
                    base[k2] += 1
                    break
    return base


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("--relax", default="")
    ap.add_argument("--out", default="sample")
    ap.add_argument("--max-atoms", type=int, default=MAX_ATOMS)
    ap.add_argument("--charges", default="0", help="允许的电荷，逗号分隔；默认只取中性")
    ap.add_argument("--na", type=int, default=N_A)
    ap.add_argument("--nb", type=int, default=N_B)
    a = ap.parse_args(argv[1:])

    df = pd.read_csv(a.pool)
    ok_chg = {int(s) for s in a.charges.split(",") if s.strip()}
    n0 = len(df)
    df = df[(df["n_atoms"] <= a.max_atoms) & (df["n_metal_types"] == 1)
            & (df["charge"].isin(ok_chg))]
    df = df[~df["mol_id"].isin(PILOT)].copy()
    df["stratum"] = [stratum_of(int(v)) for v in df["n_TiC"]]
    print(f"可用池：{len(df)} 个（原 {n0}；n_atoms ≤ {a.max_atoms}，"
          f"单金属，电荷∈{sorted(ok_chg)}，剔除先导分子）")

    counts = {k: int((df["stratum"] == k).sum()) for k in STRATA}
    print("  层容量：" + ", ".join(f"{k}={v}" for k, v in counts.items() if v))
    alloc = allocate(counts, min(a.na, len(df)))
    print("  分配：" + ", ".join(f"{k}={alloc[k]}" for k in STRATA if alloc.get(k)))

    rng = np.random.default_rng(SEED)
    pick = []
    for k, n in alloc.items():
        sub = df[df["stratum"] == k].sort_values("mol_id")
        if n <= 0 or not len(sub):
            continue
        idx = rng.choice(len(sub), size=min(n, len(sub)), replace=False)
        pick.append(sub.iloc[np.sort(idx)])
    A = pd.concat(pick).reset_index(drop=True)
    A["set"] = "A"
    print(f"\nA 集 {len(A)} 个：")
    print(A[["mol_id", "n_atoms", "charge", "n_TiC", "stratum", "min_TiC", "shell"]]
          .to_string(index=False))

    assert_eligible(A, df, a.max_atoms, ok_chg, "A")

    os.makedirs(a.out, exist_ok=True)
    A.to_csv(os.path.join(a.out, "sample_A.csv"), index=False)

    B = None
    if a.relax:
        rs = json.load(open(a.relax))
        by = {}
        for r in rs:
            if "error" in r or not r.get("converged"):
                continue
            by[r["name"]] = r
        # δ：Ti–C 键长的最大变化量，需要原始几何与弛豫后几何都读一遍
        delta = {}
        for name, r in by.items():
            d = ti_c_delta(r.get("source"), r.get("output"))
            if d is not None:
                delta[name] = d
        tab = pd.DataFrame([{"mol_id": k, "dTiC": v} for k, v in delta.items()])
        # 必须限定在**同一批可用分子**里选：δ 是对全部 130 个（≤55 原子）算的，
        # 里面既有阴离子也有 54 原子的大体系，直接取头部会把它们选进 B 集，
        # 违反「中性、≤50 原子」这两条与 A 集共享的约束。
        tab = tab[tab["mol_id"].isin(set(df["mol_id"]))]
        tab = tab[~tab["mol_id"].isin(A["mol_id"])]
        tab = tab.sort_values("dTiC", ascending=False)
        assert tab["mol_id"].nunique() == len(tab)
        B = tab.head(a.nb).merge(
            df[["mol_id", "n_atoms", "charge", "n_TiC", "stratum", "min_TiC", "shell"]],
            on="mol_id", how="left")
        B["set"] = "B"
        assert_eligible(B, df, a.max_atoms, ok_chg, "B")
        print(f"\nB 集（δ 最大的 {len(B)} 个）：")
        print(B.to_string(index=False))
        B.to_csv(os.path.join(a.out, "sample_B.csv"), index=False)
        print(f"\nδ 分布：中位 {tab['dTiC'].median():.3f} Å，"
              f"P90 {tab['dTiC'].quantile(0.9):.3f} Å，最大 {tab['dTiC'].max():.3f} Å")

    json.dump({"seed": SEED, "max_atoms": a.max_atoms, "strata": {
        k: {"range": list(v), "pop": counts[k], "alloc": alloc.get(k, 0)}
        for k, v in STRATA.items()},
        "n_A": int(len(A)), "n_B": int(len(B) if B is not None else 0)},
        open(os.path.join(a.out, "design.json"), "w"), indent=1)
    print(f"\n-> {a.out}/sample_A.csv"
          + (", sample_B.csv" if B is not None else "") + ", design.json")
    return 0


def ti_c_delta(src: str, out: str, cut: float = 3.00):
    """同一组 Ti–C 对在弛豫前后的键长最大变化（Å）。

    配对用**原子序号**，因为 eqv2 弛豫不重排原子；但必须在同一参考系下
    比较，所以这里只比键长（标量），不涉及旋转对齐。
    """
    if not (src and out and os.path.exists(src) and os.path.exists(out)):
        return None
    e0, c0 = read_xyz(src)
    e1, c1 = read_xyz(out)
    if len(e0) != len(e1) or e0 != e1:
        return None
    ti = [i for i, e in enumerate(e0) if e == "Ti"]
    best = 0.0
    n = 0
    for t in ti:
        for j, e in enumerate(e0):
            if e != "C":
                continue
            r0 = float(np.linalg.norm(c0[t] - c0[j]))
            if r0 > cut:
                continue
            r1 = float(np.linalg.norm(c1[t] - c1[j]))
            best = max(best, abs(r1 - r0))
            n += 1
    return best if n else None


def read_xyz(path: str):
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]
    n = int(lines[0].split()[0])
    els, co = [], []
    for ln in lines[2:2 + n]:
        p = ln.split()
        els.append(p[0])
        co.append([float(p[1]), float(p[2]), float(p[3])])
    return els, np.asarray(co, float)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
