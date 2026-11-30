#!/usr/bin/env python3
"""漏检清单 + 原因分类表 —— 固定一个模型、固定 200 核时预算，逐条问「为什么漏」。

## 这一步要回答的唯一问题

漏掉的坏键，是**模型没认出来**，还是**认出来了但预算没选中**？

这两件事的修法完全不同：前者要换特征/补样本，后者要换预算策略或降成本。
不分开，就只能盲目调模型。

## 固定下来的配置（本轮不改，改了就没法对比）

| 项 | 取值 | 理由 |
| --- | --- | --- |
| 模型 | 逻辑回归，特征 = `r_mlip` + `f0_shear` | 当前唯一在拓扑轨上比基线高的组合（0.300→0.422），不必再挑 |
| 打分 | LeaveOneGroupOut，group = mol_id，3 个随机种子平均 | 折外分数，不用 in-sample（会虚高） |
| 粒度 | mol2bond | 一次 QTAIM 给整个分子的临界点，**没法只复核一根键** |
| 预算 | 200 核时 | 用户指定 |
| 成本 | `core_h.json` 逐分子实测（单点 + Multiwfn） | 跨分子差 45 倍，常数会毁掉成本维度 |

## 200 核时到底买的是什么（必须写清，不能含糊）

    核时 = 墙钟小时 × 实得线程数
    买的是：在**待评的 MLIP 几何**上做 1 次 PBE0/def2-TZVP 单点
            + 1 次 Multiwfn QTAIM 拓扑分析

**不含**几何优化、频率、溶剂化。所以这张表的结论**不能**外推成「省了多少
DFT 结构优化时间」—— opt+freq 比单点贵一到两个数量级，两者不可换算。
参照侧（orig）那次单点不进成本，那是本研究为了拿真值额外付的。

## 一个必须先说的前提：200 核时这个预算太松

全套 28 个分子复核一遍要 257.6 核时，200 核时已经买得起 **78%**。
也就是说预算几乎不咬人，真正被筛掉的是少数几个贵分子。所以主表按用户要求
给 200 核时，但同时给 100 核时（39%）作对照 —— 那才是能看出方法差异的量级。

## 原因码

    A 排序不足     分子按分数排在中位成本能买下的名次之外 —— 就算全分子一样便宜也轮不到
    B 成本挡路     名次够高，但它自己比中位贵，装篮时剩余预算不够
    C 预算耗尽     名次够高、也不贵，但轮到它时预算已被更靠前的分子用光
    D 标签无效     复核剔除 / 属于已确认的数据 bug 分子，不进统计

用法：
    python miss_audit.py
    python miss_audit.py --budget 100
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
import two_track as tt

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_COLS = ["r", "f0shear"]
SEEDS = (20261127, 7, 13)
N_RAND = 500


def load_uncertain(relabel_path, only=("undetermined",), exclude_runs=None):
    """label_relabel_deep.csv -> {(run_id, bond)}，供严格口径剔除。

    `undetermined` 里混着两件事：**跑过加强搜索但仍不自洽**（真有疑点）
    和**根本还没跑**（第 3 组没完成）。严格口径要剔的是前者 —— 后者
    其实也不该当正常，但那属于「等数据」而不是「判它可疑」，
    所以这里让调用方用 exclude_runs 显式区分，而不是在函数里猜。
    """
    if not relabel_path or not os.path.exists(relabel_path):
        return set()
    keep = set()
    with open(relabel_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["new_class"] not in only:
                continue
            if exclude_runs and r["run_id"] in exclude_runs:
                continue
            keep.add((r["run_id"], r["bond"]))
    return keep


def load_all(units_path, audit_path, verdict_path=None, strict=False,
             uncertain=None):
    """返回 (参与评测的单元, 被剔除的单元)。剔除原因同时记下来。

    标签一律读 label_verdict.csv：剔 data_bug 与 label_error，其余保留
    （见 two_track.verdict_drop）。strict=True 额外剔掉 5 条阈值边缘的数值样本，
    只是敏感性变体。uncertain 是严格口径的待定标签集合，None 表示不启用。
    """
    keep, drop = [], []
    aud = tt.verdict_drop(verdict_path, also_marginal=strict,
                          uncertain=uncertain)
    with open(units_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "absent":
                continue
            u = {
                "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
                "group": r["group"], "elem_pair": r["elem_pair"],
                "status": r["status"],
                "r_mlip": float(r["r_mlip_A"]) if r["r_mlip_A"] else float("nan"),
                "rho_mlip": float(r["value_mlip"]) if r["value_mlip"] else float("nan"),
                "rel_dev": float(r["rel_dev"]) if r["rel_dev"] else None,
                "abs_dev": float(r["abs_dev"]) if r["abs_dev"] else None,
            }
            u["kind"] = ("拓扑" if u["status"] in ("lost", "new")
                         else ("数值" if (u["rel_dev"] is not None
                                          and abs(u["rel_dev"]) >= tt.THR) else ""))
            u["bad"] = bool(u["kind"])
            if u["mol_id"] in tt.EXCLUDE_MOL:
                drop.append((u, f"D 数据bug:{u['mol_id']}"))
            elif (u["run_id"], u["bond"]) in aud:
                # 区分「按固定规则剔」和「严格口径剔待定」——两者混在
                # 同一个计数里，就没法跟历史数字对齐了。
                why = ("D 待定标签" if uncertain and (u["run_id"], u["bond"]) in uncertain
                       else "D 复核剔除")
                drop.append((u, why))
            else:
                keep.append(u)
    return keep, drop


def mol_table(units, scores, cost_map):
    """按分子汇总：分数取该分子最可疑的一根键，成本取实测值。"""
    idx = be.mol_index([u["run_id"] for u in units])
    runs = sorted(idx)
    rows = []
    for r in runs:
        ii = idx[r]
        rows.append({
            "run_id": r, "mol_id": units[ii[0]]["mol_id"],
            "score": float(max(scores[i] for i in ii)),
            "cost": float(cost_map.get(r, be.CORE_H_PER_MOL)),
            "n_units": len(ii),
            "n_bad": int(sum(1 for i in ii if units[i]["bad"])),
        })
    return rows


def select(rows, budget):
    """按分数从高到低装篮，装不下就跳过继续装便宜的。

    返回 (被选中的 run 集合, 每个分子被处理时的剩余预算, 实际花费)。
    这套规则和 `budget_eval.evaluate_coreh` 一致 —— 不一致的话两张表不可比。
    """
    spent, picked, remain_at = 0.0, set(), {}
    for r in rows:
        remain_at[r["run_id"]] = budget - spent
        if spent + r["cost"] > budget:
            continue
        picked.add(r["run_id"])
        spent += r["cost"]
    return picked, remain_at, spent


def metrics(units, rows, picked, total_budget_frac):
    """决策语言的四个指标。"""
    n_bad = sum(1 for u in units if u["bad"])
    caught = sum(1 for u in units if u["bad"] and u["run_id"] in picked)
    n_units_rev = sum(r["n_units"] for r in rows if r["run_id"] in picked)
    bad_rev = sum(r["n_bad"] for r in rows if r["run_id"] in picked)
    n_units = len(units)
    mol_rev = len(picked)
    mol_hit = sum(1 for r in rows if r["run_id"] in picked and r["n_bad"] > 0)
    return {
        "recall": caught / n_bad if n_bad else float("nan"),
        "n_caught": caught, "n_bad": n_bad,
        "prec_mol": mol_hit / mol_rev if mol_rev else float("nan"),
        "prec_bond": bad_rev / n_units_rev if n_units_rev else float("nan"),
        "released_bad_rate": ((n_bad - caught) / (n_units - n_units_rev)
                              if n_units > n_units_rev else float("nan")),
        "released_bad": n_bad - caught,
        "released_units": n_units - n_units_rev,
        "coverage": n_units_rev / n_units,
        "mol_rev": mol_rev, "mol_total": len(rows),
        "frac_of_all_cost": total_budget_frac,
    }


def prepare(units_path, audit_path, forces_path, coreh_path,
            verdict_path=None, strict=False, quiet=False):
    """装载 + 固定模型打分 + 按分子聚合。抽出来给 budget_vs_random.py 复用，
    免得同一个 LOGO 打分跑两遍（三种子 × 留一，跑一次几十秒）。

    返回 (units, rows, score, all_cost, cost_map, med_cost)。
    rows 已按分数降序、并写好了 rank。
    """
    units, dropped = load_all(units_path, audit_path, verdict_path, strict)
    af = mb.load_atomforce(forces_path)
    raw = be._load_core_h(coreh_path)
    cost_map = {u["run_id"]: raw[u["run_id"].split("/")[0]]
                for u in units if u["run_id"].split("/")[0] in raw}
    all_cost = sum(raw.values())
    if not quiet:
        print(f"单元 {len(units)}｜坏键 {sum(1 for u in units if u['bad'])}"
              f"（拓扑 {sum(1 for u in units if u['kind'] == '拓扑')}，"
              f"数值 {sum(1 for u in units if u['kind'] == '数值')}）")
        print(f"剔除 {len(dropped)} 条："
              + ", ".join(f"{k}×{sum(1 for _, v in dropped if v == k)}"
                          for k in sorted({v for _, v in dropped})))
    if not cost_map:
        raise SystemExit("成本表为空")

    X = tt.design(units, af, MODEL_COLS)
    groups = np.array([u["mol_id"] for u in units])
    y = np.array([1 if u["bad"] else 0 for u in units])
    score = tt.logo_scores(X, y, groups, seeds=SEEDS)
    if not quiet:
        print(f"模型：LR({'+'.join(MODEL_COLS)})，LOGO 折外，{len(SEEDS)} 种子平均"
              f"｜AP = {be.ap_score(score, y):.3f}")

    rows = mol_table(units, score, cost_map)
    rows.sort(key=lambda r: (-r["score"], r["run_id"]))
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    med_cost = float(np.median([r["cost"] for r in rows]))
    return units, rows, score, all_cost, cost_map, med_cost


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--audit", default=os.path.join(HERE, "eval_out_v2", "audit_topo.csv"))
    ap.add_argument("--forces", default=os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    ap.add_argument("--coreh", default=os.path.join(HERE, "eval_out_v2", "core_h.json"))
    ap.add_argument("--budget", type=float, default=200.0)
    ap.add_argument("--strict", action="store_true",
                    help="只把 label_verdict 判为 real/definite 的标签算作异常")
    ap.add_argument("--verdict", default=os.path.join(HERE, "eval_out_v2", "label_verdict.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out_v2", "miss_audit.csv"))
    ap.add_argument("--suffix", default="", help="输出文件名后缀，用来并存不同口径")
    args = ap.parse_args(argv[1:])

    units, dropped = load_all(args.units, args.audit, args.verdict, args.strict)
    af = mb.load_atomforce(args.forces)
    raw = be._load_core_h(args.coreh)
    cost_map = {u["run_id"]: raw[u["run_id"].split("/")[0]]
                for u in units if u["run_id"].split("/")[0] in raw}
    all_cost = sum(raw.values())
    print(f"单元 {len(units)}｜坏键 {sum(1 for u in units if u['bad'])}"
          f"（拓扑 {sum(1 for u in units if u['kind'] == '拓扑')}，"
          f"数值 {sum(1 for u in units if u['kind'] == '数值')}）")
    print(f"剔除 {len(dropped)} 条："
          + ", ".join(f"{k}×{sum(1 for _, v in dropped if v == k)}"
                      for k in sorted({v for _, v in dropped})))
    print(f"成本：{len(cost_map)} 个 run 有实测值，全套 {all_cost:.1f} 核时，"
          f"预算 {args.budget:g} 核时 = 全套的 {args.budget / all_cost:.0%}")
    if not cost_map:
        raise SystemExit("成本表为空")
    miss_cost = sorted({u["run_id"] for u in units} - set(cost_map))
    if miss_cost:
        print(f"!! 以下 run 无实测成本，回退常数 {be.CORE_H_PER_MOL:g}：{miss_cost}")

    # ---- 固定模型打分
    X = tt.design(units, af, MODEL_COLS)
    groups = np.array([u["mol_id"] for u in units])
    y = np.array([1 if u["bad"] else 0 for u in units])
    score = tt.logo_scores(X, y, groups, seeds=SEEDS)
    print(f"模型：LR({'+'.join(MODEL_COLS)})，LOGO 折外，{len(SEEDS)} 种子平均"
          f"｜AP = {be.ap_score(score, y):.3f}")

    rows = mol_table(units, score, cost_map)
    rows.sort(key=lambda r: (-r["score"], r["run_id"]))
    for i, r in enumerate(rows):
        r["rank"] = i + 1

    # 中位成本能买下几个分子 —— 用它把「排序不足」和「成本挡路」分开
    med_cost = float(np.median([r["cost"] for r in rows]))
    rank_cap = int(args.budget // med_cost)

    picked, remain_at, spent = select(rows, args.budget)
    m = metrics(units, rows, picked, args.budget / all_cost)
    print(f"\n中位成本 {med_cost:.2f} 核时 → 若全分子一样便宜，"
          f"{args.budget:g} 核时装得下 {rank_cap}/{len(rows)} 个分子（名次线）")
    print(f"实际选中 {m['mol_rev']}/{m['mol_total']} 个分子，花掉 {spent:.1f} 核时")

    # ---- 逐条给原因
    by_run = {r["run_id"]: r for r in rows}
    out_rows = []
    for u in units:
        if not u["bad"]:
            continue
        r = by_run[u["run_id"]]
        if u["run_id"] in picked:
            code, why = "命中", "分子被复核"
        elif r["rank"] > rank_cap:
            code, why = "A 排序不足", f"名次 {r['rank']} > 线 {rank_cap}"
        elif r["cost"] > med_cost and remain_at[u["run_id"]] < r["cost"]:
            code, why = ("B 成本挡路",
                         f"名次 {r['rank']} 够，但成本 {r['cost']:.1f} > "
                         f"剩余 {remain_at[u['run_id']]:.1f}")
        else:
            code, why = ("C 预算耗尽",
                         f"名次 {r['rank']} 够、成本 {r['cost']:.1f} 不高，"
                         f"但轮到它时只剩 {remain_at[u['run_id']]:.1f}")
        out_rows.append({
            "run_id": u["run_id"], "mol_id": u["mol_id"], "bond": u["bond"],
            "type": u["kind"], "status": u["status"],
            "dr_A": "" if u["status"] == "paired" else "",
            "rel_dev": "" if u["rel_dev"] is None else f"{u['rel_dev']:+.4f}",
            "abs_dev": "" if u["abs_dev"] is None else f"{u['abs_dev']:+.4f}",
            "unit_score": round(float(score[units.index(u)]), 4),
            "mol_score": round(r["score"], 4), "mol_rank": r["rank"],
            "rank_cap": rank_cap, "cost_h": round(r["cost"], 2),
            "remain_h": round(remain_at[u["run_id"]], 2),
            "reason": code, "detail": why,
        })

    out_rows.sort(key=lambda d: (d["reason"] != "A 排序不足", d["mol_rank"]))
    miss = [d for d in out_rows if d["reason"] != "命中"]
    print(f"\n{'=' * 96}")
    print(f"漏检清单（{args.budget:g} 核时）：漏掉 {len(miss)} 根坏键")
    print(f"{'=' * 96}")
    hdr = (f"{'run':13s}{'bond':10s}{'类':4s}{'rel_dev':>9}{'abs_dev':>9}"
           f"{'键分':>7}{'分子分':>8}{'名次':>5}{'成本':>7}{'剩余':>7}  原因")
    print(hdr)
    print("-" * len(hdr))
    for d in miss:
        print(f"{d['run_id']:13s}{d['bond']:10s}{d['type']:4s}"
              f"{d['rel_dev']:>9}{d['abs_dev']:>9}"
              f"{d['unit_score']:>7.3f}{d['mol_score']:>8.3f}"
              f"{d['mol_rank']:>5}{d['cost_h']:>7.1f}{d['remain_h']:>7.1f}  {d['reason']}")

    # ---- 原因分类汇总
    print(f"\n原因分类：")
    kinds = ["A 排序不足", "B 成本挡路", "C 预算耗尽"]
    print(f"  {'原因':<12}{'拓扑':>6}{'数值':>6}{'合计':>6}")
    for k in kinds:
        sub = [d for d in miss if d["reason"] == k]
        print(f"  {k:<12}{sum(1 for d in sub if d['type'] == '拓扑'):>6}"
              f"{sum(1 for d in sub if d['type'] == '数值'):>6}{len(sub):>6}")
    print(f"  {'命中':<12}{sum(1 for d in out_rows if d['reason'] == '命中' and d['type'] == '拓扑'):>6}"
          f"{sum(1 for d in out_rows if d['reason'] == '命中' and d['type'] == '数值'):>6}"
          f"{sum(1 for d in out_rows if d['reason'] == '命中'):>6}")

    # ---- 对照：换 oracle 排序，同样 200 核时，还剩多少漏
    orc = []
    for r in rows:
        orc.append({**r, "score": (1e6 if r["n_bad"] else 0.0) + r["n_bad"]})
    orc.sort(key=lambda r: (-r["score"], r["run_id"]))
    p_o, _, s_o = select(orc, args.budget)
    m_o = metrics(units, orc, p_o, args.budget / all_cost)
    print(f"\n对照（同样 {args.budget:g} 核时，把模型换成「知道答案」的排序）："
          f"召回 {m_o['recall']:.0%}，仍漏 {m_o['released_bad']} 根，花 {s_o:.1f} 核时")
    print(f"→ 这 {m_o['released_bad']} 根是**预算本身**的代价，与模型无关。")

    # ---- 四项指标 + 随机基线
    print(f"\n四项指标（{args.budget:g} 核时，mol2bond）：")
    rng = np.random.default_rng(be.SEED)
    rand_rec = []
    for _ in range(N_RAND):
        perm = rng.permutation(len(rows))
        sh = [{**rows[i], "score": -float(j)} for j, i in enumerate(perm)]
        sh.sort(key=lambda r: (-r["score"], r["run_id"]))
        p_r, _, _ = select(sh, args.budget)
        rand_rec.append(metrics(units, sh, p_r, args.budget / all_cost)["recall"])
    rand_rec = np.array(rand_rec)
    print(f"  异常召回率        {m['recall']:.1%}（{m['n_caught']}/{m['n_bad']} 根）")
    print(f"                    随机基线 {rand_rec.mean():.1%}"
          f" [p05 {np.percentile(rand_rec, 5):.1%}, p95 {np.percentile(rand_rec, 95):.1%}]"
          f" → 相对收益 {m['recall'] / rand_rec.mean():.2f}×")
    print(f"  精确率（分子级）  {m['prec_mol']:.1%}（复核 {m['mol_rev']} 个分子，"
          f"{sum(1 for r in rows if r['run_id'] in picked and r['n_bad']):} 个确有坏键）")
    print(f"  精确率（键级）    {m['prec_bond']:.1%}（复核到的 {m['coverage']:.0%} 键里）")
    print(f"  放行后异常比例    {m['released_bad_rate']:.1%}"
          f"（放行 {m['released_units']} 根里还藏着 {m['released_bad']} 根）")
    print(f"  相对随机收益      {m['recall'] / rand_rec.mean():.2f}×"
          f"（同样 {args.budget:g} 核时）")

    # ---- 其他预算档对照
    print(f"\n预算档对照（同一模型、同一排序，只改预算）：")
    print(f"  {'预算':>6}{'占全套':>8}{'分子':>6}{'召回':>8}{'漏':>5}"
          f"{'放行后异常':>11}{'A':>4}{'B':>4}{'C':>4}")
    for b in (40.0, 100.0, 200.0, 260.0):
        p_b, rem_b, s_b = select(rows, b)
        mb_ = metrics(units, rows, p_b, b / all_cost)
        cnt = {"A 排序不足": 0, "B 成本挡路": 0, "C 预算耗尽": 0}
        rc = int(b // med_cost)
        for u in units:
            if not u["bad"] or u["run_id"] in p_b:
                continue
            r = by_run[u["run_id"]]
            if r["rank"] > rc:
                cnt["A 排序不足"] += 1
            elif r["cost"] > med_cost and rem_b[u["run_id"]] < r["cost"]:
                cnt["B 成本挡路"] += 1
            else:
                cnt["C 预算耗尽"] += 1
        print(f"  {b:>6.0f}{b / all_cost:>8.0%}{mb_['mol_rev']:>6}{mb_['recall']:>8.0%}"
              f"{mb_['released_bad']:>5}{mb_['released_bad_rate']:>11.1%}"
              f"{cnt['A 排序不足']:>4}{cnt['B 成本挡路']:>4}{cnt['C 预算耗尽']:>4}")

    out_path = args.out
    if args.suffix:
        root, ext = os.path.splitext(args.out)
        out_path = f"{root}_{args.suffix}{ext}"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n-> {os.path.relpath(out_path, HERE)}（含命中的行，reason=命中）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
