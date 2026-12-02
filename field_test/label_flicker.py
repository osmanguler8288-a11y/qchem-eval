#!/usr/bin/env python
"""拓扑标签审计：区分「BCP 闪断」与「真实断裂/成键」，并重算分子级严重性。

对应 `docs/实验报告_R07_特征盘点与MAPHAN诊断.md`。

## 问题的由来

R01 的协议把「拓扑变更」（`status ∈ {new, lost}`）直接记为 `severity_grade=2`。
但 `new`/`lost` 只说明某根键**在两侧的 QTAIM BCP 列表里出现/消失了**，不说明这根键
真的断/成了。判据必须是"键长有没有实质变化"：

    若缺失侧的距离仍与该分子同元素对 paired 键长的中位相差 ≤ FLICKER_A，
    则这根键在物理上仍然存在，变动只是 BCP 判据在阈值附近翻面 —— 记为 flicker。

实测：31 条 new/lost 里 29 条是 flicker（全部 C–Ti / Cl–Ti，差值 ≤0.15 Å），
只有 TISHEI 的 Ti1-C9（2.406 → 2.618，+0.27）是真断。

## 输出

  1. 逐条判定表（flicker / genuine）；
  2. 分子级重算：严重分子从几个变几个；
  3. 用新标签重跑 20 核时背包（复用 budget_bound.dp_min_cost），看可行域怎么变。

用法：
    python label_flicker.py
    python label_flicker.py --th 0.15
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")
sys.path.insert(0, HERE)

import budget_bound as bb  # noqa: E402


def fv(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load():
    units = list(csv.DictReader(open(os.path.join(OUT, "units.csv"), encoding="utf-8")))
    labs = list(csv.DictReader(open(os.path.join(OUT, "labels.csv"), encoding="utf-8")))
    key = {(r["run_id"], r["mol_id"].upper(), r["bond"]): r for r in labs}
    return units, key


def paired_median(units):
    """每分子每元素对的 paired 键长中位（用参考侧坐标，稳定）。"""
    acc = collections.defaultdict(list)
    for r in units:
        if r["status"] == "paired":
            v = fv(r["r_ref_A"])
            if v is not None:
                acc[(r["mol_id"].upper(), r["elem_pair"])].append(v)
    out = {}
    for k, v in acc.items():
        v = sorted(v)
        out[k] = v[len(v) // 2]
    return out


def classify(units, th):
    """逐条 new/lost 判定：flicker 还是 genuine。"""
    pm = paired_median(units)
    rows = []
    for r in units:
        if r["status"] not in ("new", "lost"):
            continue
        mol, ep = r["mol_id"].upper(), r["elem_pair"]
        # 「存在侧」的距离：new 看参考侧，lost 看 MLIP 侧
        ex = fv(r["r_ref_A"]) if r["status"] == "new" else fv(r["r_mlip_A"])
        ref = pm.get((mol, ep))
        d = abs(ex - ref) if (ex is not None and ref is not None) else None
        rows.append({
            "run_id": r["run_id"], "mol": mol, "bond": r["bond"], "elem_pair": ep,
            "status": r["status"], "exist_side": ex, "paired_med": ref, "gap": d,
            "verdict": "no_pair_ctrl" if d is None else ("flicker" if d <= th else "genuine"),
        })
    return rows


def relabel(units, key, verdict, th):
    """分子级重算：严重 = 数值严重（grade2 非拓扑）或 genuine 拓扑；异常 = 任意 confirmed。"""
    vmap = {(r["run_id"], r["mol"], r["bond"]): r["verdict"] for r in verdict}
    prov = collections.defaultdict(lambda: {"severe": 0, "any": 0, "flicker": 0,
                                            "genuine": 0, "numeric": 0})
    for r in units:
        mol = r["mol_id"].upper()
        k = (r["run_id"], mol, r["bond"])
        t = key.get(k)
        if not t or t["label_status"] != "confirmed":
            continue
        g = int(t["severity_grade"] or 0)
        if g <= 0:
            continue
        p = prov[mol]
        p["any"] += 1                      # 任何 grade>=1 都算异常候选
        is_topo = r["status"] in ("new", "lost")
        if not is_topo:
            if g >= 2:                     # only grade2 才算严重
                p["severe"] += 1
                p["numeric"] += 1
            continue
        v = vmap.get(k, "no_pair_ctrl")
        if v == "flicker":
            p["flicker"] += 1      # 闪断：既不算严重，也不算异常
        else:                      # genuine 或 无对照（保守起见仍算严重）
            p["severe"] += 1
            p["genuine"] += 1
    return prov


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--th", type=float, default=0.15, help="flicker 阈值（Å）")
    args = ap.parse_args(argv[1:])

    units, key = load()
    verdict = classify(units, args.th)

    print(f"new/lost 记录 {len(verdict)} 条｜flicker 阈值 {args.th} Å\n")
    print(f"{'分子':9s}{'键':12s}{'状态':6s}{'存在侧':>7}{'paired中位':>10}{'差':>7}  判定")
    for r in sorted(verdict, key=lambda x: (x["mol"], -abs(x["gap"] or 0))):
        g = "" if r["gap"] is None else f"{r['gap']:+.3f}"
        ex = "" if r["exist_side"] is None else f"{r['exist_side']:.3f}"
        pmd = "" if r["paired_med"] is None else f"{r['paired_med']:.3f}"
        mark = {"genuine": "★ 真实断裂/成键", "flicker": "BCP 闪断",
                "no_pair_ctrl": "无同元素对对照"}[r["verdict"]]
        print(f"{r['mol']:9s}{r['bond']:12s}{r['status']:6s}{ex:>7}{pmd:>10}{g:>7}  {mark}")

    cnt = collections.Counter(r["verdict"] for r in verdict)
    print(f"\n判定汇总：{dict(cnt)}")

    # ---- 分子级重算
    prov = relabel(units, key, verdict, args.th)
    labels, cost, mols = bb.load()
    print(f"\n{'=' * 96}\n分子级：原标签 vs 剔除闪断后\n{'=' * 96}")
    print(f"{'分子':9s}{'原 severe':>10}{'原 any':>8}{'闪断':>6}{'真拓扑':>7}{'数值':>6}"
          f"{'新 severe':>10}{'新 any':>8}")
    old_sev, new_sev, old_any, new_any = [], [], [], []
    for m in sorted(prov):
        p = prov[m]
        o_sev = int(labels[m]["n_severe"]) if m in labels else 0
        o_any = int(labels[m]["n_any"]) if m in labels else 0
        n_sev = p["severe"]
        n_any = p["any"] - p["flicker"]      # 闪断不算异常
        if o_sev:
            old_sev.append(m)
        if n_sev:
            new_sev.append(m)
        if o_any:
            old_any.append(m)
        if n_any:
            new_any.append(m)
        flag = "  ← 全是闪断" if o_sev and n_sev == 0 else ""
        print(f"{m:9s}{o_sev:10d}{o_any:8d}{p['flicker']:6d}{p['genuine']:7d}"
              f"{p['numeric']:6d}{n_sev:10d}{n_any:8d}{flag}")
    print(f"\n严重分子：{len(old_sev)} → {len(new_sev)}")
    print(f"  原：{old_sev}")
    print(f"  新：{new_sev}")
    print(f"异常分子：{len(old_any)} → {len(new_any)}")

    # ---- 用新标签重跑 20 核时背包
    print(f"\n{'=' * 96}\n20 核时上界：旧标签 vs 新标签（actual 成本）\n{'=' * 96}")
    ca = {m: float(cost[m]["cost_actual_A"]) for m in mols}
    for tag, sevset, anyset in (("旧标签", set(old_sev), set(old_any)),
                                ("新标签", set(new_sev), set(new_any))):
        hs = {m: m in sevset for m in mols}
        as_ = {m: m in anyset for m in mols}
        at = bb.dp_min_cost(mols, hs, as_, ca, hs, as_)
        h20, a20, best = bb.max_h_within(at, 20)
        sev = [m for m in mols if hs[m]]
        fe4 = [x for x in itertools.combinations(sev, 4) if sum(ca[m] for m in x) <= 20]
        core = set.intersection(*[set(x) for x in fe4]) if fe4 else set()
        print(f"\n{tag}：严重分子 {len(sev)}｜20 档 max H = {h20}、max A = {a20}")
        if sev:
            print(f"  达 H={min(4, len(sev))} 的最低成本 = "
                  f"{at[min(4, len(sev))][min(4, len(sev))]:.2f}")
        if fe4:
            print(f"  可行 4-严重子集 {len(fe4)} 个，必选核心 = {sorted(core) or '空集'}")
        else:
            print("  20 档不存在 4-严重可行子集")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
