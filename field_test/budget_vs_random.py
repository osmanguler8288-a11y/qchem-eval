#!/usr/bin/env python
"""每个预算档都配随机对照 —— 不能只报模型那一档。

## 为什么必须逐档配对照

之前只报了单一预算的随机基线，于是出过一个很误导的结论：200 核时下模型召回
88%、随机 84.5%，看起来「多找了 4 个百分点」，但 200 核时能买下全套的 78%，
随机本来就能抓到 84.5% —— 这 4 个百分点里有多少是噪声，光看一个数说不出来。

预算越松，随机越接近 100%，模型的相对优势被结构性地压平。**只有在同一档
预算上同时给随机分布，才能说「这个预算是省了还是没省」。**

而且四项指标里有两项随机的期望值是「已知的」：
  · 精确率（分子级）随机期望 = 该数据集的正例分子率
  · 放行后异常比例 随机期望 ≈ 原始异常率（抽掉的是随机子集）
所以模型在这两项上必须明显偏离随机期望才算有东西，否则就是「抽签」。

## 输出

  · 每个预算档：模型值、随机均值与 p05/p95、相对收益、oracle 上界
  · 四项指标全给，不只给召回
  · `eval_out_v2/budget_vs_random.csv`

    python budget_vs_random.py
    python budget_vs_random.py --strict     # 只用核实通过的标签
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

N_RAND = 2000
BUDGETS = (40.0, 100.0, 200.0, 260.0)


def run_one(units, rows, budget, all_cost):
    """模型排序下的四项指标。"""
    picked, remain, spent = ma.select(rows, budget)
    m = ma.metrics(units, rows, picked, budget / all_cost)
    m["spent"] = spent
    return m


def run_random(units, rows, budget, all_cost, n=N_RAND, seed=be.SEED):
    """打乱分子顺序重装篮。返回每个指标的分布。"""
    rng = np.random.default_rng(seed)
    keys = ["recall", "prec_mol", "released_bad_rate", "mol_rev", "released_bad"]
    acc = {k: [] for k in keys}
    for _ in range(n):
        perm = rng.permutation(len(rows))
        sh = [rows[i] for i in perm]
        p, _, _ = ma.select(sh, budget)
        m = ma.metrics(units, sh, p, budget / all_cost)
        for k in keys:
            v = m[k]
            if v == v:            # 跳过 nan
                acc[k].append(v)
    return {k: np.array(v) for k, v in acc.items()}


def run_oracle(units, rows, budget, all_cost):
    """知道答案的排序：坏键多的分子排前面，同分按坏键数降序。"""
    orc = sorted(({**r, "score": (1e6 if r["n_bad"] else 0.0) + r["n_bad"]}
                  for r in rows), key=lambda r: (-r["score"], r["run_id"]))
    p, _, spent = ma.select(orc, budget)
    m = ma.metrics(units, orc, p, budget / all_cost)
    m["spent"] = spent
    return m


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--audit", default=os.path.join(HERE, "eval_out_v2", "audit_topo.csv"))
    ap.add_argument("--forces", default=os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    ap.add_argument("--coreh", default=os.path.join(HERE, "eval_out_v2", "core_h.json"))
    ap.add_argument("--verdict", default=os.path.join(HERE, "eval_out_v2", "label_verdict.csv"))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out_v2", "budget_vs_random.csv"))
    args = ap.parse_args(argv[1:])

    units, rows, score, all_cost, cost_map, med_cost = ma.prepare(
        args.units, args.audit, args.forces, args.coreh,
        args.verdict, args.strict, quiet=False)

    tag = "干净标签（只留 real/definite）" if args.strict else "全部标签（含存疑）"
    print(f"\n口径：{tag}")
    print(f"全套 {all_cost:.1f} 核时｜分子 {len(rows)}｜坏键分子 "
          f"{sum(1 for r in rows if r['n_bad'])}｜坏键 {sum(1 for u in units if u['bad'])}"
          f"｜正例率 {sum(1 for u in units if u['bad']) / len(units):.1%}")
    base_prec = sum(1 for r in rows if r["n_bad"]) / len(rows)
    base_rate = sum(1 for u in units if u["bad"]) / len(units)
    print(f"两个「随机期望已知」的指标：分子级精确率随机期望 {base_prec:.1%}，"
          f"放行后异常比例随机期望 ≈ 原始异常率 {base_rate:.1%}")

    out = []
    for b in BUDGETS:
        m = run_one(units, rows, b, all_cost)
        r = run_random(units, rows, b, all_cost)
        o = run_oracle(units, rows, b, all_cost)

        print()
        print("=" * 92)
        print(f"预算 {b:g} 核时（= 全套的 {b / all_cost:.0%}）")
        print("=" * 92)
        print(f"{'指标':<22}{'模型':>10}{'随机均值':>10}{'随机 p05':>10}"
              f"{'随机 p95':>10}{'相对收益':>10}{'oracle':>10}")

        def line(name, key, fmt=".1%", ratio=True):
            mv = m[key]
            rv = r[key]
            if not len(rv):
                return
            ratio_s = (f"{mv / rv.mean():.2f}×" if (ratio and rv.mean() > 0) else "—")
            print(f"{name:<22}{format(mv, fmt):>10}{format(rv.mean(), fmt):>10}"
                  f"{format(np.percentile(rv, 5), fmt):>10}"
                  f"{format(np.percentile(rv, 95), fmt):>10}"
                  f"{ratio_s:>10}{format(o[key], fmt):>10}")
            out.append({
                "budget_h": f"{b:g}", "frac_of_all": f"{b / all_cost:.3f}",
                "metric": name, "model": f"{mv:.4f}", "rand_mean": f"{rv.mean():.4f}",
                "rand_p05": f"{np.percentile(rv, 5):.4f}",
                "rand_p95": f"{np.percentile(rv, 95):.4f}",
                "ratio": f"{mv / rv.mean():.3f}" if rv.mean() > 0 else "",
                "oracle": f"{o[key]:.4f}",
                "strict": "1" if args.strict else "0",
            })

        line("异常召回率", "recall")
        line("精确率（分子级）", "prec_mol")
        line("放行后异常比例 ↓", "released_bad_rate", ratio=False)
        print(f"{'复核分子数':<22}{m['mol_rev']:>10}"
              f"{r['mol_rev'].mean():>10.1f}{np.percentile(r['mol_rev'], 5):>10.1f}"
              f"{np.percentile(r['mol_rev'], 95):>10.1f}{'—':>10}{o['mol_rev']:>10}")
        out.append({
            "budget_h": f"{b:g}", "frac_of_all": f"{b / all_cost:.3f}",
            "metric": "复核分子数", "model": str(m["mol_rev"]),
            "rand_mean": f"{r['mol_rev'].mean():.2f}",
            "rand_p05": f"{np.percentile(r['mol_rev'], 5):.1f}",
            "rand_p95": f"{np.percentile(r['mol_rev'], 95):.1f}",
            "ratio": "", "oracle": str(o["mol_rev"]),
            "strict": "1" if args.strict else "0",
        })
        print(f"{'漏掉的坏键':<22}{m['released_bad']:>10}"
              f"{r['released_bad'].mean():>10.1f}"
              f"{np.percentile(r['released_bad'], 5):>10.1f}"
              f"{np.percentile(r['released_bad'], 95):>10.1f}"
              f"{'—':>10}{o['released_bad']:>10}")
        out.append({
            "budget_h": f"{b:g}", "frac_of_all": f"{b / all_cost:.3f}",
            "metric": "漏掉的坏键", "model": str(m["released_bad"]),
            "rand_mean": f"{r['released_bad'].mean():.2f}",
            "rand_p05": f"{np.percentile(r['released_bad'], 5):.1f}",
            "rand_p95": f"{np.percentile(r['released_bad'], 95):.1f}",
            "ratio": "", "oracle": str(o["released_bad"]),
            "strict": "1" if args.strict else "0",
        })

        # 一句判读
        rr = m["recall"] / r["recall"].mean() if r["recall"].mean() > 0 else float("nan")
        pr = m["prec_mol"] / r["prec_mol"].mean() if r["prec_mol"].mean() > 0 else float("nan")
        inside = (np.percentile(r["recall"], 5) <= m["recall"]
                  <= np.percentile(r["recall"], 95))
        verdict = ("模型召回落在随机 90% 区间内 → 这一档分不出高下" if inside
                   else f"模型召回在随机 90% 区间外 → 这一档有真实差异（{rr:.2f}×）")
        print(f"\n  判读：{verdict}")
        print(f"        精确率相对随机 {pr:.2f}×"
              f"（随机期望 = 正例分子率 {base_prec:.1%}）")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["budget_h", "frac_of_all", "metric", "model",
                                         "rand_mean", "rand_p05", "rand_p95", "ratio",
                                         "oracle", "strict"])
        w.writeheader()
        w.writerows(out)
    print(f"\n→ {os.path.relpath(args.out, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
