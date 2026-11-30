#!/usr/bin/env python
"""第 3 步：固定标签与选择策略，分轨重算预算效果 —— 每档都配随机与简单规则。

## 这一步要修的两个口径问题

**问题一：两轨混着报，结论会被其中一轨带偏。**

v0.10 报过「`|dr|` 比现用特征强 3–4 倍」。v0.11 收回了一半：那是**只在数值轨
子集上**成立，两轨合起来只有 1.3 倍。原因是拓扑轨上 `r_mlip` 本来就有用
（AP 0.231 → 0.444），数值轨上几乎没用。合在一起报，等于让有用那一轨的
样本量（27）盖过没用那一轨（14），谁也看不出差别在哪。

所以这里把召回拆成三个数同时报：`recall_all` / `recall_topo` / `recall_numeric`。
装篮仍然按分子（成本是分子级的，一个分子要买一次 PBE0 单点 + 一次 QTAIM），
但**命中归属分开数**。这是唯一既保留真实成本约束、又能归因的口径。

**问题二：只跟随机比，等于给自己放水。**

预算越松随机越接近 100%（260 核时能买下全套的 101%，随机也召回到 100%），
模型的相对优势被结构性地压平。反过来，预算很紧时（40 核时）随机只复核
6 个分子，任何一个「按最长键排」的笨规则都能赢随机。

所以每一档都放三类对照：

  · 随机（2000 次置换，给 p05/p95）
  · **简单规则**（零训练，只用 EqV2 那一份几何就能算）
  · oracle（知道答案的上界）

简单规则一共四条，全都只用 EqV2 单次弛豫的几何，不需要 DFT：

  rule:len         键长降序 —— 「最长的键最可疑」
  rule:relabs      |键长 / 同分子同元素对中位数 − 1| 降序 —— 「相对同类被拉得最狠」
  rule:len+relabs  两个秩求和 —— 无训练的「组合规则」，用来卡住 LR 的下限
  rule:len+relabs/cost  同上再除以分子成本，试「性价比排序」
  rule:f0shear     弛豫末态剪切力降序 —— **要 DFT 起点，本条只作对照**

如果 LR 打不过 `rule:len+relabs`，那这个模型就没有存在理由，因为后者不需要
训练、不需要留一验证、也不会因为换一批数据就漂。

## 三套特征集的可得性

v0.11 的核心结论是「几何变化信息有用但拿不到」：`dr`（以 DFT 几何为起点
的位移）和 `f0shear`（把 DFT 几何喂给 EqV2 取力）都需要参照几何。而这批
数据里 `run_relax.sh` 把 `gauss/TISHEI.xyz`（DFT 几何）直接喂给了
`eqv2_relax.py` —— 所以现用模型 `["r","f0shear"]` 是**带泄漏**的。

  A1  ["r"]              免费。裸键长。
  A2  ["r","len"]        免费。加「同分子同元素对的相对长度」。v0.11 实测
                         AP 0.461，与带泄漏的 0.486 区间大幅重叠。
  B1  ["r","f0shear"]    要 DFT 起点。现用，只作对照，**不能当部署方案**。

## 用法

    python budget_tracks.py
    python budget_tracks.py --strict          # 只用核实通过的标签
    python budget_tracks.py --n-rand 500      # 少跑几次置换，调快

输出 `eval_out_v2/budget_tracks.csv`，并在屏上按预算档分组打印。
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
import ml_baseline as mb
import two_track as tt

# 特征集：代号 -> (列, 可得性说明)
FEATURE_SETS = {
    "A1": (["r"], "免费"),
    "A2": (["r", "len"], "免费"),
    "B1": (["r", "f0shear"], "要 DFT 起点"),
}

# 简单规则：代号 -> (说明, 是否需要 DFT 起点)
RULES = {
    "rule:len":            ("键长降序", False),
    "rule:relabs":        ("相对同类键长偏离降序", False),
    "rule:len+relabs":       ("两个秩求和（无训练组合）", False),
    "rule:len+relabs/cost":  ("同上再除以分子成本", False),
    "rule:f0shear":      ("末态剪切力降序", True),
}

BUDGETS = (40.0, 100.0, 200.0, 260.0)
N_RAND_DEFAULT = 2000


# ---------------------------------------------------------------------------
# 指标：在 ma.metrics 的基础上加分轨召回
# ---------------------------------------------------------------------------
def metrics_split(units, rows, picked, frac):
    """分子级装篮，分轨数命中。

    ma.metrics 给的 recall 是两轨合并的。这里保留它（命名 recall_all），
    再各算一遍单轨召回。分母是**全部**该轨正例，不是该轨里被复核到的部分 ——
    后者会把「没复核到的分子」从分母里偷偷扣掉，等于自欺。
    """
    m = ma.metrics(units, rows, picked, frac)
    m["recall_all"] = m["recall"]
    for kind, key in (("拓扑", "recall_topo"), ("数值", "recall_numeric")):
        den = sum(1 for u in units if u["kind"] == kind)
        hit = sum(1 for u in units
                  if u["kind"] == kind and u["run_id"] in picked)
        m[key] = hit / den if den else float("nan")
        m[key + "_hit"] = hit
        m[key + "_den"] = den
    return m


# ---------------------------------------------------------------------------
# 四条简单规则
# ---------------------------------------------------------------------------
def _rankdata(v):
    """平均秩（并列取平均），与 scipy.stats.rankdata 同义，避免多一个依赖。"""
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), float)
    ranks[order] = np.arange(1, len(v) + 1, dtype=float)
    # 处理并列：同一值的秩取平均
    vals, inv = np.unique(v, return_inverse=True)
    if len(vals) < len(v):
        for i, val in enumerate(vals):
            sel = inv == i
            if sel.sum() > 1:
                ranks[sel] = ranks[sel].mean()
    return ranks


def rule_scores(units, af):
    """返回 {规则名: 单元级分数数组}。全部越大越可疑。"""
    n = len(units)
    r = np.array([u["r_mlip"] if u["r_mlip"] == u["r_mlip"] else 3.0 for u in units])
    rel = np.array(mb._rel_len(units), float)
    absrel = np.abs(rel - 1.0)

    out = {"rule:len": r, "rule:relabs": absrel}
    # 无训练组合：两个秩求和。用秩而不是 z-score，是因为键长和相对偏离
    # 量纲差十几个数量级，标准化后仍会被长尾拖走。
    combined = (_rankdata(r) + _rankdata(absrel)) / 2.0
    out["rule:len+relabs"] = combined
    # 剪切力：需要 DFT 起点，单独放一张表取
    f = tt.design(units, af, ["f0shear"])[:, 0]
    out["rule:f0shear"] = np.nan_to_num(f, nan=0.0)
    return out


def ratio_score(units, base, cost_map, med_cost):
    """把分数除以分子成本，得到「性价比」排序。

    为什么要有这一条：成本跨度极大 —— TISHEI 只要 1.0 核时（它是 22 原子
    的小体系），YUPCIV 要 46.1 核时（8 倍）。纯按可疑度排序时，一个 46 核时
    的分子会吃掉 40 核时档的全部预算；而按性价比排，同样的钱能查十几个
    便宜分子。这不是模型问题，是装篮问题。

    分子级成本在单元级是常数，所以这里按单元所属 run 的实测成本除。
    """
    num = np.asarray(base, float)
    den = np.array([cost_map.get(u["run_id"], med_cost) for u in units], float)
    den[den <= 0] = med_cost
    return num / den


# ---------------------------------------------------------------------------
# 装篮 + 打分：给定单元级分数，走完整的「按分子聚合 -> 装篮 -> 出指标」
# ---------------------------------------------------------------------------
def eval_with_scores(units, score, cost_map, budget, all_cost):
    rows = ma.mol_table(units, score, cost_map)
    rows.sort(key=lambda x: (-x["score"], x["run_id"]))
    picked, _, spent = ma.select(rows, budget)
    m = metrics_split(units, rows, picked, budget / all_cost)
    m["spent"] = spent
    return m


def eval_random(units, cost_map, budget, all_cost, n, seed):
    """打乱分子顺序重装篮。返回各指标分布。

    注意：这里打乱的是**分子**，不是键。因为装篮的单位是分子，
    随机化的正确对象就是分子的顺序。
    """
    rng = np.random.default_rng(seed)
    dummy = np.zeros(len(units))
    rows0 = ma.mol_table(units, dummy, cost_map)
    keys = ["recall_all", "recall_topo", "recall_numeric",
            "prec_mol", "released_bad_rate", "mol_rev", "released_bad"]
    acc = {k: [] for k in keys}
    for _ in range(n):
        perm = rng.permutation(len(rows0))
        sh = [rows0[i] for i in perm]
        picked, _, _ = ma.select(sh, budget)
        m = metrics_split(units, sh, picked, budget / all_cost)
        for k in keys:
            v = m[k]
            if v == v:
                acc[k].append(v)
    return {k: np.array(v) for k, v in acc.items()}


def eval_oracle(units, cost_map, budget, all_cost):
    dummy = np.zeros(len(units))
    rows = ma.mol_table(units, dummy, cost_map)
    # 坏键多的排前面，同分按坏键数降序（与 budget_vs_random.run_oracle 一致）
    rows.sort(key=lambda x: (-x["n_bad"], x["run_id"]))
    picked, _, spent = ma.select(rows, budget)
    m = metrics_split(units, rows, picked, budget / all_cost)
    m["spent"] = spent
    return m


# ---------------------------------------------------------------------------
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--audit", default=os.path.join(HERE, "eval_out_v2", "audit_topo.csv"))
    ap.add_argument("--forces", default=os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    ap.add_argument("--coreh", default=os.path.join(HERE, "eval_out_v2", "core_h.json"))
    ap.add_argument("--verdict", default=os.path.join(HERE, "eval_out_v2", "label_verdict.csv"))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--relabel", default=None,
                    help="label_relabel_deep.csv 的路径。给了才启用 --drop-undetermined")
    ap.add_argument("--drop-undetermined", action="store_true",
                    help="严格口径：把「加强搜索后仍不自洽」的待定标签剔出正例集。"
                         "对应要求『不把存疑记录当正常』。缺 --relabel 时无效，"
                         "因为光看 verdict 字段分不出『跑过仍可疑』和『还没跑』")
    ap.add_argument("--n-rand", type=int, default=N_RAND_DEFAULT)
    ap.add_argument("--budgets", default=None,
                    help="逗号分隔的核时档，覆盖默认的 40/100/200/260。"
                         "补中间档（如 40,60,80,100,120）时用，"
                         "避免为了看一个中间点重跑全部默认档")
    ap.add_argument("--out", default=None,
                    help="默认 budget_tracks.csv；--strict 时默认 budget_tracks_strict.csv，"
                         "两个口径并存，别互相覆盖")
    args = ap.parse_args(argv[1:])

    if args.budgets:
        global BUDGETS
        BUDGETS = tuple(float(x) for x in args.budgets.split(","))

    if args.out is None:
        args.out = os.path.join(
            HERE, "eval_out_v2",
            "budget_tracks_strict.csv" if args.strict else "budget_tracks.csv")

    uncertain = None
    if args.drop_undetermined:
        if not args.relabel:
            raise SystemExit("--drop-undetermined 需要同时给 --relabel "
                             "（label_relabel_deep.csv），否则无法区分"
                             "『跑过仍不自洽』与『还没跑』")
        uncertain = ma.load_uncertain(args.relabel)
        print(f"严格口径：从 {os.path.basename(args.relabel)} 剔出待定标签 "
              f"{len(uncertain)} 条")

    # 只装数据，不要 ma.prepare —— prepare 把 score 钉死在 MODEL_COLS 上，
    # 而这里要换三套特征集，必须自己算。
    units, dropped = ma.load_all(args.units, args.audit, args.verdict, args.strict,
                                 uncertain=uncertain)
    af = mb.load_atomforce(args.forces)
    raw = be._load_core_h(args.coreh)
    cost_map = {u["run_id"]: raw[u["run_id"].split("/")[0]]
                for u in units if u["run_id"].split("/")[0] in raw}
    all_cost = sum(raw.values())
    if not cost_map:
        raise SystemExit("成本表为空")

    groups = np.array([u["mol_id"] for u in units])
    y = np.array([1 if u["bad"] else 0 for u in units])
    n_topo = sum(1 for u in units if u["kind"] == "拓扑")
    n_num = sum(1 for u in units if u["kind"] == "数值")

    if args.strict:
        tag = "干净标签（只留 real/definite，另剔边缘数值）"
    elif uncertain:
        tag = "严格口径（待定拓扑标签不计入正例）"
    else:
        tag = "全部标签（含存疑）"
    print(f"\n口径：{tag}")
    print(f"单元 {len(units)}｜分子 {len(set(u['mol_id'] for u in units))}"
          f"｜剔除 {len(dropped)}｜全套 {all_cost:.1f} 核时")
    print(f"坏键 {int(y.sum())}：拓扑 {n_topo}，数值 {n_num}")
    print(f"预算档 {', '.join(f'{b:g}' for b in BUDGETS)} 核时"
          f"（100 核时 = 全套的 {100 / all_cost:.0%}）")

    # ---- 三套特征集各训一次 LOGO（复用同一个 y/groups）
    lr = {}
    for code, (cols, avail) in FEATURE_SETS.items():
        X = tt.design(units, af, cols)
        s = tt.logo_scores(X, y, groups, seeds=ma.SEEDS)
        apv = be.ap_score(s, y)
        lr[code] = (s, apv)
        print(f"  LR({code} = {'+'.join(cols)}，{avail})  AP = {apv:.3f}")

    # ---- 单元级分数的两套
    rules = rule_scores(units, af)
    med_cost = float(np.median(list(cost_map.values())))
    rules["rule:len+relabs/cost"] = ratio_score(units, rules["rule:len+relabs"],
                                            cost_map, med_cost)
    print("  简单规则（单元级，零训练）：" + "，".join(RULES))

    out = []
    for b in BUDGETS:
        print()
        print("=" * 104)
        print(f"预算 {b:g} 核时（全套的 {b / all_cost:.0%}）")
        print("=" * 104)
        hdr = (f"{'策略':<18}{'可得性':>10}{'召回全':>8}{'拓扑':>8}{'数值':>8}"
               f"{'精确率':>8}{'放行坏率':>9}{'复核分子':>9}{'漏坏键':>8}")
        print(hdr)
        print("-" * 104)

        rnd = eval_random(units, cost_map, b, all_cost, args.n_rand, be.SEED)
        orc = eval_oracle(units, cost_map, b, all_cost)

        def _p(v):
            # nan 是合法结果，不是 bug：260 核时把全套都买下，就再没有
            # 「放行的键」可算比例了，分母为 0。写成 — 比写成 nan% 诚实。
            return "—" if v != v else f"{v:.1%}"

        def emit(name, avail, m, is_rand=False):
            print(f"{name:<18}{avail:>10}"
                  f"{_p(m['recall_all']):>8}{_p(m['recall_topo']):>8}"
                  f"{_p(m['recall_numeric']):>8}"
                  f"{_p(m['prec_mol']):>8}{_p(m['released_bad_rate']):>9}"
                  f"{m['mol_rev']:>9d}{m['released_bad']:>8d}")
            out.append({
                "budget_h": f"{b:g}", "frac_of_all": f"{b / all_cost:.3f}",
                "strategy": name, "availability": avail,
                "recall_all": f"{m['recall_all']:.4f}",
                "recall_topo": f"{m['recall_topo']:.4f}",
                "recall_numeric": f"{m['recall_numeric']:.4f}",
                "topo_den": m.get("recall_topo_den", n_topo),
                "numeric_den": m.get("recall_numeric_den", n_num),
                "prec_mol": f"{m['prec_mol']:.4f}",
                "released_bad_rate": f"{m['released_bad_rate']:.4f}",
                "mol_rev": m["mol_rev"], "released_bad": m["released_bad"],
                "strict": "1" if args.strict else "0",
            })

        # LR 三套
        for code in ("A2", "B1", "A1"):
            s, _ = lr[code]
            cols, avail = FEATURE_SETS[code]
            emit(f"LR({code})", avail,
                 eval_with_scores(units, s, cost_map, b, all_cost))

        # 简单规则四条
        for rname in RULES:
            desc, need_dft = RULES[rname]
            emit(rname, "要 DFT 起点" if need_dft else "免费",
                 eval_with_scores(units, rules[rname], cost_map, b, all_cost))

        # 随机
        rm = {}
        for k, v in rnd.items():
            # 全 nan 是合法情况（例如 260 核时把全套买下，released_bad_rate
            # 的分母为 0），此时直接取 nan，不要让 numpy 报 empty-slice 警告。
            rm[k] = float(np.mean(v)) if len(v) else float("nan")
        rm["mol_rev"] = int(round(rm["mol_rev"]))
        rm["released_bad"] = int(round(rm["released_bad"]))
        emit("随机（2000 次均值）", "免费", rm, is_rand=True)
        # 随机区间单独一行：模型值落在区间内就说明「这一档分不出高下」，
        # 这是唯一能挡住「模型赢随机 3 个百分点」式结论的东西。
        ci = (f"{'':<18}{'':>10}"
              f"  全[{np.percentile(rnd['recall_all'], 5):>5.1%},"
              f"{np.percentile(rnd['recall_all'], 95):>5.1%}]"
              f"  拓扑[{np.percentile(rnd['recall_topo'], 5):>5.1%},"
              f"{np.percentile(rnd['recall_topo'], 95):>5.1%}]"
              f"  数值[{np.percentile(rnd['recall_numeric'], 5):>5.1%},"
              f"{np.percentile(rnd['recall_numeric'], 95):>5.1%}]")
        print(ci)

        emit("oracle（上界）", "—", orc)

    # ---- 一句判读：LR(A2) 有没有超过最强的免费简单规则
    print()
    print("=" * 104)
    print("判读：LR(A2) 对比最强的免费简单规则（按 100 和 200 核时两档看）")
    print("=" * 104)
    for b in (100.0, 200.0):
        m_lr = eval_with_scores(units, lr["A2"][0], cost_map, b, all_cost)
        best_name, best = None, -1.0
        for rname in RULES:
            if RULES[rname][1]:          # 跳过要 DFT 起点的
                continue
            m = eval_with_scores(units, rules[rname], cost_map, b, all_cost)
            if m["recall_all"] > best:
                best, best_name = m["recall_all"], rname
        gap = m_lr["recall_all"] - best
        verdict = ("LR 没有超过简单规则 → 这个模型不值得部署"
                   if gap <= 0 else
                   f"LR 高 {gap:.1%} → 收益真实但幅度需权衡")
        print(f"  {b:g} 核时：LR(A2) 召回 {m_lr['recall_all']:.1%}"
              f"｜最强免费规则 {best_name} {best:.1%}｜{verdict}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"\n→ {os.path.relpath(args.out, HERE)}（{len(out)} 行）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
