#!/usr/bin/env python
"""按「推荐前 10% / 20% 的任务」重算筛选能力 —— 与预算脱钩的口径。

## 为什么单开一张表

`budget_tracks` 是按核时装的：40 核时能买几个分子、200 核时能买几个，
结果里混着「排序好不好」和「分子贵不贵」两个因素。评审要看的是另一个
问题：**名单只给这么长**（前 10%、前 20% 的任务），能抓到多少异常、
误报多少。

这个问题的答案与 DFT 快慢无关，所以分母换成「任务数」而不是「核时」。

## 两个粒度

  run  —— 一次弛豫算一个任务。TISHEI/mn20 与 TISHEI/mn100 是两个任务，
          它们同键、结论可互相印证，但确实是两趟独立计算、两份成本。
  mol  —— 一个分子算一个任务。同分子的多个 run 合并，分数取最高，
          坏记录求和。这是「实际要不要查这个分子」的真实决策粒度。

两个都报，因为前者是执行视角、后者是决策视角。

## 口径

用 `--relabel`（严格口径：加强搜索后仍不自洽的待定标签不计入正例）。
数字与 `budget_tracks_v13.csv` 的 topo_den + numeric_den 对齐，
差异会打印出来 —— YUPCIV 的 deep 结果本轮才落地，正例数会比 v13 的
32 条多一条，这是数据前进而不是口径变化。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_tracks as bt  # noqa: E402
import miss_audit as ma  # noqa: E402
import ml_baseline as mb  # noqa: E402
import two_track as tt  # noqa: E402

FRACS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
N_RAND = 2000


# ---------------------------------------------------------------- 聚合
def run_rows(units, score):
    """run 级：分数取该 run 最可疑的一根键。"""
    idx = {}
    for i, u in enumerate(units):
        idx.setdefault(u["run_id"], []).append(i)
    out = []
    for rid in sorted(idx):
        ii = idx[rid]
        out.append({
            "key": rid,
            "mol_id": units[ii[0]]["mol_id"],
            "score": float(max(score[i] for i in ii)),
            "n_bad": int(sum(1 for i in ii if units[i]["bad"])),
            "n_topo": int(sum(1 for i in ii if units[i]["kind"] == "拓扑")),
            "n_num": int(sum(1 for i in ii if units[i]["kind"] == "数值")),
            "n_units": len(ii),
        })
    return out


def mol_rows(units, score):
    """分子级：同分子多 run 合并，分数取最高，坏记录求和。"""
    idx = {}
    for i, u in enumerate(units):
        idx.setdefault(u["mol_id"], []).append(i)
    out = []
    for mid in sorted(idx):
        ii = idx[mid]
        out.append({
            "key": mid,
            "mol_id": mid,
            "score": float(max(score[i] for i in ii)),
            "n_bad": int(sum(1 for i in ii if units[i]["bad"])),
            "n_topo": int(sum(1 for i in ii if units[i]["kind"] == "拓扑")),
            "n_num": int(sum(1 for i in ii if units[i]["kind"] == "数值")),
            "n_units": len(ii),
            "n_runs": len({units[i]["run_id"] for i in ii}),
        })
    return out


# ---------------------------------------------------------------- 统计
def summarize(rows, picked):
    """给定被推荐的任务集合，算这张表的四列。"""
    hit = [r for r in rows if r["key"] in picked]
    n_problem = sum(1 for r in hit if r["n_bad"] > 0)
    n_fp = len(hit) - n_problem
    caught = sum(r["n_bad"] for r in hit)
    caught_t = sum(r["n_topo"] for r in hit)
    caught_n = sum(r["n_num"] for r in hit)
    return {
        "n_rec": len(hit),
        "n_problem": n_problem,
        "n_fp": n_fp,
        "caught": caught,
        "caught_topo": caught_t,
        "caught_num": caught_n,
        "precision": n_problem / len(hit) if hit else float("nan"),
    }


def topk(rows, frac):
    k = int(np.ceil(len(rows) * frac))
    ordered = sorted(rows, key=lambda r: (-r["score"], r["key"]))
    return {r["key"] for r in ordered[:k]}, k, ordered


def random_dist(rows, frac, n=N_RAND, seed=0):
    """同样规模随机点名，给 p05 / 中位 / p95。"""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(len(rows) * frac))
    keys = [r["key"] for r in rows]
    bad = {r["key"]: r["n_bad"] for r in rows}
    caught, prob = [], []
    for _ in range(n):
        pick = set(rng.choice(keys, size=k, replace=False))
        caught.append(sum(bad[x] for x in pick))
        prob.append(sum(1 for x in pick if bad[x] > 0))
    return {
        "k": k,
        "caught": (float(np.percentile(caught, 5)), float(np.median(caught)),
                   float(np.percentile(caught, 95))),
        "problem": (float(np.percentile(prob, 5)), float(np.median(prob)),
                    float(np.percentile(prob, 95))),
    }


def oracle(rows, frac):
    k = int(np.ceil(len(rows) * frac))
    ordered = sorted(rows, key=lambda r: (-r["n_bad"], r["key"]))
    return {r["key"] for r in ordered[:k]}


# ---------------------------------------------------------------- 输出
def fmt_row(name, s, total):
    return (f"| {name} | {s['n_rec']} | {s['n_problem']} | {s['n_fp']} | "
            f"{s['caught']}/{total} ({s['caught'] / total:.1%}) | "
            f"{s['caught_topo']}+{s['caught_num']} | {s['precision']:.0%} |")


def print_block(title, rows, total, total_topo, total_num, names):
    print(f"\n{'=' * 96}")
    print(title)
    print(f"任务数 {len(rows)}｜异常记录 {total}（拓扑 {total_topo} + 数值 {total_num}）")
    print("=" * 96)
    for frac in FRACS:
        k = int(np.ceil(len(rows) * frac))
        print(f"\n-- 前 {frac:.0%}（{k} 个任务）")
        print("")
        print("| 排序方式 | 推荐任务数 | 真有问题 | 误报 | 覆盖异常 | 拓扑+数值 | 精确率 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name in names:
            pick = {r["key"] for r in sorted(
                rows, key=lambda r: (-r["score_of"][name], r["key"]))[:k]}
            print(fmt_row(name, summarize(rows, pick), total))
        rd = random_dist(rows, frac)
        lo, mid, hi = rd["caught"]
        plo, pmid, phi = rd["problem"]
        print(f"| 随机（{N_RAND} 次） | {rd['k']} | "
              f"{pmid:.0f} [{plo:.0f}–{phi:.0f}] | "
              f"{rd['k'] - pmid:.0f} | "
              f"{mid:.0f}/{total} ({mid / total:.1%}) [{lo:.0f}–{hi:.0f}] | — | — |")
        print(fmt_row("oracle（上界）", summarize(rows, oracle(rows, frac)), total))


# ---------------------------------------------------------------- main
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--audit", default=os.path.join(HERE, "eval_out_v2", "audit_topo.csv"))
    ap.add_argument("--verdict", default=os.path.join(HERE, "eval_out_v2", "label_verdict.csv"))
    ap.add_argument("--relabel", default=os.path.join(HERE, "eval_out_v2", "label_relabel_deep.csv"))
    ap.add_argument("--forces", default=os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out_v2", "topk_tasks.md"))
    ap.add_argument("--fracs", default=None,
                    help="逗号分隔的比例，如 0.1,0.2,...,1.0。默认用模块级 FRACS")
    args = ap.parse_args(argv[1:])

    if args.fracs:
        global FRACS
        FRACS = tuple(float(x) for x in args.fracs.split(","))

    # 同时落盘，免得表格只能从终端复制
    orig = sys.stdout

    class Tee:
        def __init__(self, path):
            self.f = open(path, "w", encoding="utf-8")

        def write(self, s):
            orig.write(s)
            self.f.write(s)

        def flush(self):
            orig.flush()
            self.f.flush()

    sys.stdout = Tee(args.out)

    uncertain = ma.load_uncertain(args.relabel) if os.path.exists(args.relabel) else None
    units, dropped = ma.load_all(args.units, args.audit, args.verdict,
                                 strict=False, uncertain=uncertain)
    af = mb.load_atomforce(args.forces)

    y = np.array([1 if u["bad"] else 0 for u in units])
    groups = np.array([u["mol_id"] for u in units])
    total = int(y.sum())
    total_topo = sum(1 for u in units if u["kind"] == "拓扑")
    total_num = sum(1 for u in units if u["kind"] == "数值")

    # 三套排序：纯键长的 LR、键长+邻居数的 LR、无训练组合规则
    strategies = {}
    for code in ("A1", "A2"):
        cols = bt.FEATURE_SETS[code][0]
        X = tt.design(units, af, cols)
        strategies[f"LR({code} = {'+'.join(cols)})"] = tt.logo_scores(
            X, y, groups, seeds=ma.SEEDS)
    rules = bt.rule_scores(units, af)
    strategies["rule:len+relabs"] = rules["rule:len+relabs"]

    print(f"单元 {len(units)}｜剔除 {len(dropped)}｜正例 {total}"
          f"（拓扑 {total_topo} + 数值 {total_num}）")
    print(f"待定标签 {len(uncertain) if uncertain else 0} 条已不计入正例")

    lines = []
    for title, fn in (("粒度 A：一次弛豫 = 一个任务（run）", run_rows),
                      ("粒度 B：一个分子 = 一个任务（同分子多 run 合并）", mol_rows)):
        rows = fn(units, np.zeros(len(units)))
        # 每个策略的分数挂到 rows 上（按 key 对齐，不同粒度的 key 不同）
        for r in rows:
            r["score_of"] = {}
        for name, sc in strategies.items():
            m = {r["key"]: r["score"] for r in fn(units, sc)}
            for r in rows:
                r["score_of"][name] = m[r["key"]]
        print_block(title, rows, total, total_topo, total_num, list(strategies))

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
