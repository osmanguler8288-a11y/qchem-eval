#!/usr/bin/env python3
"""同一 DFT 预算下的决策效果评估 —— 第 4 步的度量尺子。

## 为什么预算必须钉死

`rule_baseline.py` 比规则的方式是「这条规则选出的集合抓到了多少 bad」，但每条
规则的复核量由它自己决定（U1 是 7.4%、U2 是 9.7%），所以说不清「U2 更好」还是
「U2 只是多花了 2% 的钱」。钉死预算才能比：给定 k 的复核量，谁漏得少。

实测排名确实会随预算翻转（k=5% 时 U2 强，k=10% 时 U3 反强）。所以**只报单点
会得出相反的结论**，必须报曲线。

## 为什么成本单位是分子

一次 QTAIM 给出整个分子的所有临界点，**没法只复核一根 Ti–C 键**。所以

    成本 = 复核的分子数 × (1 次 PBE0 单点 + 1 次 Multiwfn) ≈ 32 核时/分子

键级预算只是代理量（样本多、标度细，适合调规则/训模型）。三种粒度都算：

  bond      按键取前 k%，忽略「复核一个分子会连带复核它所有键」
  molecule  按分子取前 k%，分子标签 = 它有没有 bad 键
  mol2bond  按分子取前 k%（分子分数取它最可疑的那根键），召回按**键**算
            —— 这个最接近真实：你决定复核哪些分子，拿回的是这些分子的所有键

## 指标（决策语言，不是回归语言）

    cost / core_h   成本（分子数、核时）
    recall          抓到的 bad / 全部 bad
    miss            没抓到的 bad 数 —— **真正的代价**
    efficiency      抓到的 bad / 成本
    AP              与预算无关的排序质量，用于挑模型

用法：
    python budget_eval.py                      # 键级
    python budget_eval.py --level mol2bond     # 真实成本口径
    python budget_eval.py --scores s.csv       # 接入 XGBoost/MLP 打分
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEAK_PAIRS = ("Cl-H", "H-H")
N_RANDOM = 500
SEED = 20261127
BUDGETS = (0.10, 0.25, 0.50)
COREH_BUDGETS = (40.0, 100.0, 200.0)
CORE_H_PER_MOL = 32.0      # 兜底常数。实测偏低见下：
# 2026-11-28 用 core_h.py 从日志实测（16 线程、PBE0/def2-TZVP 单点）：
#   TISHEI（26 原子）1.0 核时、BARQIV（约 45 原子）5.1 核时。
# 也就是说 32 核时/分子高估了 6–30 倍，而且**跨分子差 5 倍**（不是平的）。
# 正式表格必须用 `--coreh core_h.json` 的逐分子实测值；这个常数只保留给
# 「复现 2026-11 之前那些用常数算的表」。核时口径是墙钟 × 实得线程数，
# 不是「申请了多少核」。


# ---------------------------------------------------------------- 数据装载

def load_units(path, label_col="label"):
    """读 `units.csv`。

    两件事在这里定死：
      · `label == "undefined"` 的单元**不进分母**。它们既没描述符可算、也谈不上
        好坏，混进分母只会把召回率压低而没有任何意义（absent 的 11 个单元就是这种）。
      · `value_mlip` 为空表示 MLIP 侧没有该临界点，记 NaN，**不许塞 0.0**。
        塞 0 会让「没有值」和「值很小」在打分上不可分辨。

    `label_col` 用来做**分层统计**：同一份 units.csv 里多放几列标签，就能分别
    问「数值偏移这一类检出多少」和「临界点消失/新增这一类检出多少」。
    2026-11-29 修：这个参数以前在 argparse 里声明了却从来没传下来，
    所以 `--label-col` 一直是个死参数（和预算守卫那个 bug 同一类：看着能调，
    实际调了没用）。
    """
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} 是空的")
    if label_col not in rows[0]:
        raise SystemExit(f"{path} 缺 {label_col} 列。现有列："
                         + ", ".join(rows[0].keys()))

    units = []
    for r in rows:
        if r[label_col] == "undefined":
            continue
        units.append({
            "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
            "group": r.get("group", ""), "elem_pair": r["elem_pair"],
            "status": r["status"],
            "r_mlip": float(r["r_mlip_A"]) if r["r_mlip_A"] else float("nan"),
            "rho_mlip": float(r["value_mlip"]) if r["value_mlip"] else float("nan"),
            "rel_dev": float(r["rel_dev"]) if r["rel_dev"] else None,
            "bad": r[label_col] == "bad",
        })
    return units


# ---------------------------------------------------------------- 打分器
# 约定：分数越大越该复核。特征必须「**花钱之前**手上就有」——这是 2026-11-29
# 更正后的口径。旧注释写的是「只用 MLIP 几何与 MLIP 侧 QTAIM」，把 MLIP 侧
# QTAIM 当成了免费量，那是错的：
#
#   MLIP 侧 QTAIM = 对 MLIP 几何做一次 PBE0/def2-TZVP 单点 + 一次 Multiwfn，
#   这一次单点正是成本口径里「复核一个分子」的全部代价。它不在复核前，
#   它在复核后。拿它打分等于先把钱花完、拿到答案，再给候选排序。
#
# 所以 U2 / U6 这两条（读 value_mlip）是**泄漏规则**，不是廉价规则。
# 它们只在 `--legal` 关闭时出现，用来量化泄漏值多少个百分点。

LEGAL_RULES = ("rule:U1 按元素对", "rule:U3 长键 r_mlip")


def scorers_bond():
    def s_low_rho(u):
        # 【泄漏】value_mlip 为空 = MLIP 侧没有临界点，而这正是标签的 lost。
        # 且要拿到它必须先做 DFT 单点。保留只为对照。
        v = u["rho_mlip"]
        return float("inf") if np.isnan(v) else 1.0 / (abs(v) + 1e-3)

    def s_long(u):
        # 合法：EqV2 几何里的键长，零额外成本
        return 0.0 if np.isnan(u["r_mlip"]) else u["r_mlip"]

    def s_long_low_rho(u):
        # 【泄漏】同上
        v = u["rho_mlip"]
        return float("inf") if np.isnan(v) else u["r_mlip"] / (abs(v) + 1e-3)

    def s_pair(u):
        # R3 里元素对只有 C-Ti / Cl-Ti / N-Ti / S-Ti 几种，本身没什么信息量；
        # 留着是为了给「按元素类别一律复核」这条最朴素的策略一个数字。
        return {"C-Ti": 2.0, "N-Ti": 1.5, "S-Ti": 1.5, "Cl-Ti": 1.0}.get(u["elem_pair"], 0.0)

    return [
        ("rule:U1 按元素对", s_pair),
        ("rule:U2 1/|lap_mlip|", s_low_rho),
        ("rule:U3 长键 r_mlip", s_long),
        ("score:U6 r_mlip/|lap|", s_long_low_rho),
    ]


# ---------------------------------------------------------------- 预算评估

def take_top(scores, n_review, keys):
    """取分数最高的 n_review 个；平局由**外部传入的固定 key 向量**打破。

    不打破平局的话，离散规则会退化成「文件里谁在前谁入选」，结果依赖行序。
    U1（按元素对）里大量键同分，这个影响是实质的。

    关键：keys 必须**在多个预算点之间复用同一份**。第一版是每个 k 重新抽一次，
    结果同一条打分在 k=75% 时抓到的 bad 反而比 k=50% 少 —— 因为平局重抽后
    选中的分子集合不是包含关系。预算曲线不单调，说明不了任何事。
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    n_review = int(min(max(n_review, 0), n))
    if n_review == 0:
        return np.array([], dtype=int)
    return np.lexsort((keys, -scores))[:n_review]


def ap_score(scores, labels):
    labels = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    if labels.sum() == 0:
        return float("nan")
    lab = labels[np.argsort(-s, kind="mergesort")]
    tp = np.cumsum(lab)
    prec = tp / np.arange(1, len(lab) + 1)
    return float((prec * lab).sum() / labels.sum())


def mol_index(run_ids):
    """run_id -> 该 run 内所有单元的列索引。"""
    idx = {}
    for i, r in enumerate(run_ids):
        idx.setdefault(r, []).append(i)
    return idx


def evaluate(labels, mol_idx, scores, k, level, keys):
    """返回 (cost, n_caught, n_bad_total, picked_runs)。三档粒度只在这里分叉。

    第四个返回值是**被复核的 run 名单**，给核时统计用：一次复核的成本取决于
    具体是哪个分子（30 原子和 50 原子的单点差 3 倍），所以不能拿「分子数 ×
    常数」估，得把选中的分子查出来逐个加。bond 级返回 None —— 键级预算本来
    就不是真实成本口径，硬凑一个核时反而会让人误读。

    分母必须随粒度走：molecule 级的分母是**坏分子数**，不是坏键数。第一版
    忘了这条，拿 5 个坏键当分母去除以 1 个抓到的坏分子，得出一串看起来
    很低但没有意义的召回率。
    """
    if level == "bond":
        sel = take_top(scores, round(k * len(labels)), keys)
        return (len(sel), int(labels[sel].sum()) if len(sel) else 0,
                int(labels.sum()), None)

    runs = sorted(mol_idx)
    mol_scores = np.array([max(scores[i] for i in mol_idx[r]) for r in runs])
    mol_bad = np.array([bool(labels[mol_idx[r]].any()) for r in runs])
    n_rev = int(round(k * len(runs)))
    # 分子级的平局 key：把键级 key 按分子取最小，保证同分分子之间顺序稳定
    mol_keys = np.array([min(keys[i] for i in mol_idx[r]) for r in runs])
    order = take_top(mol_scores, n_rev, mol_keys)
    picked = [runs[i] for i in order]

    if level == "molecule":
        return len(picked), int(mol_bad[order].sum()), int(mol_bad.sum()), picked

    # mol2bond：选中的分子里所有 bad 键都算抓到
    caught = sum(1 for r in picked for i in mol_idx[r] if labels[i])
    return len(picked), caught, int(labels.sum()), picked


def evaluate_coreh(labels, mol_idx, scores, budget_h, cost_map, keys):
    """**核时预算**：按分数从高到低往篮子里装分子，装不下一个就停。

    为什么还要这一档：`molecule`/`mol2bond` 的预算是"复核 k% 个分子"，但分子
    之间的真实代价差 46 倍（实测 1.0–46.1 核时）。同样复核 7 个分子，选出
    YUPCIV（46 核时）和选出 QOLPEM（5 核时）花掉的钱差 9 倍，直接比 miss 就是
    在比"谁的排序恰好落在便宜分子上"，不是比方法好坏。

    固定核时预算把这一层抹平：**同样花 100 核时，谁漏得少**。这才是提给
    化学家的那句话——预算通常是以机时/钱的形式给的，不是以"能看几个分子"。

    返回 (复核分子数, 抓到的 bad, 分母, 被复核的 run 名单, 实际花掉核时)。
    """
    runs = sorted(mol_idx)
    mol_scores = np.array([max(scores[i] for i in mol_idx[r]) for r in runs])
    mol_keys = np.array([min(keys[i] for i in mol_idx[r]) for r in runs])
    order = np.lexsort((mol_keys, -mol_scores))

    spent, picked = 0.0, []
    for i in order:
        c = float(cost_map.get(runs[i], CORE_H_PER_MOL))
        # 装不下就**跳过这一个，继续往下装便宜的**，而不是整体停。
        # 第一版用 break，结果 MLP 在 40 核时预算下只装进 1 个分子、花掉 5 核时
        # 就把预算"用完"了——剩下 35 核时空着。那是排序方法的问题，不是预算
        # 的问题，却被记成了低召回。跳过才有可比性：每个方法都基本花满预算。
        #
        # 2026-11-29 修：原来写的是 `if picked and spent + c > budget_h`，那个
        # `picked and` 让**排序第一的分子无条件通过预算检查**。后果很具体：
        # 全场最贵的 YUPCIV（46.13 核时）被 XGBoost 排到第一，于是它花 46.13
        # 塞进 40 核时（超支 15%），然后一个分子都装不下了 —— 40 核时档只剩
        # 1 个分子、召回 12.5%，被记成"XGBoost 不如随机"。那不是模型的问题。
        #
        # 现在改成无条件查预算：单个分子比预算还贵就是查不了，这一条本身也是
        # 结论（"40 核时的项目买不起 YUPCIV"）。全装不下就返回空篮子，
        # 召回 0 是诚实的 0，不是硬塞一个贵分子换来的假数字。
        if spent + c > budget_h:
            continue
        picked.append(runs[i])
        spent += c
    caught = sum(1 for r in picked for i in mol_idx[r] if labels[i])
    return len(picked), caught, int(labels.sum()), picked, spent


def sweep(units, scorer, level, name, rng, budgets=BUDGETS, n_rand=N_RANDOM,
          cost_map=None):
    """cost_map: run_id -> 实测核时（该分子复核一次的真实代价）。

    不给 cost_map 就退回常数 CORE_H_PER_MOL，只作为历史结果的可复现路径；
    正式表格一律用实测值，理由见文件头「为什么成本单位是分子」那一节的补充。
    """
    labels = np.array([u["bad"] for u in units])
    scores = np.array([scorer(u) for u in units])
    m_idx = mol_index([u["run_id"] for u in units])
    n_bad = int(labels.sum())
    keys = rng.random(len(units))        # 平局 key：整条曲线复用同一份
    # 随机基线：**随机排序**，不是随机打破平局。后者对连续打分几乎不生效
    # （没有平局），会退化成和点估计一模一样的数，看着像「随机做事就等于
    # 这个方法本身」——一个很隐蔽的假象。
    rand_keys = [rng.random(len(units)) for _ in range(n_rand)]
    out = []
    for k in budgets:
        if level == "coreh":
            cost, caught, n_den, picked, spent = evaluate_coreh(
                labels, m_idx, scores, k, cost_map or {}, keys)
            rec = []
            for rk in rand_keys:
                _, c, d, _, _ = evaluate_coreh(labels, m_idx, rk, k,
                                               cost_map or {}, rk)
                rec.append(c / d if d else float("nan"))
            out.append({
                "method": name, "level": level, "budget": k, "cost": cost,
                "core_h": spent, "n_bad": n_den, "n_caught": caught,
                "recall": caught / n_den if n_den else float("nan"),
                "n_miss": n_den - caught,
                "efficiency": caught / spent * 100 if spent else float("nan"),
                "caught_per_100h": 100.0 * caught / spent if spent else float("nan"),
                "ap": ap_score(scores, labels),
                "rand_recall_mean": float(np.nanmean(rec)),
                "rand_recall_p05": float(np.nanpercentile(rec, 5)),
                "rand_recall_p95": float(np.nanpercentile(rec, 95)),
            })
            continue
        cost, caught, n_den, picked = evaluate(labels, m_idx, scores, k, level, keys)
        rec = []
        for rk in rand_keys:
            _, c, d, _ = evaluate(labels, m_idx, rk, k, level, rk)
            rec.append(c / d if d else float("nan"))
        if picked is None:
            core_h = float("nan")
        elif cost_map:
            core_h = float(sum(cost_map.get(p, CORE_H_PER_MOL) for p in picked))
        else:
            core_h = cost * CORE_H_PER_MOL
        out.append({
            "method": name, "level": level, "budget": k, "cost": cost,
            "core_h": core_h,
            "n_bad": n_den, "n_caught": caught,
            "recall": caught / n_den if n_den else float("nan"),
            "n_miss": n_den - caught,
            "efficiency": caught / cost if cost else float("nan"),
            # 每 100 核时抓到的 bad 数：跨预算、跨分子规模都能比的效率单位
            "caught_per_100h": (100.0 * caught / core_h
                                if core_h and core_h == core_h and core_h > 0
                                else float("nan")),
            "ap": ap_score(scores, labels) if level != "molecule" else float("nan"),
            "rand_recall_mean": float(np.nanmean(rec)),
            "rand_recall_p05": float(np.nanpercentile(rec, 5)),
            "rand_recall_p95": float(np.nanpercentile(rec, 95)),
        })
    return out


def _load_core_h(path):
    """读 core_h.json：{"NEQYOA": 9.8, ...}，单位是核时（= 线程数 × 墙钟小时）。

    坑（2026-11-29 修）：这个文件里的 key **大小写不统一**。实测有
    `barqiv` / `tishei` / `xuycav` 三个是小写，其余 25 个是大写。
    原来按原样建字典，于是这三个查不到、静默退回常数 32 核时：
    TISHEI 真实成本 1.03 核时被当成 32（高估 31 倍）、BARQIV 4.97 被当成 32
    （6.4 倍）、XUYCAV 11.99 被当成 32（2.7 倍）。后果很具体：**便宜的分子
    被当成贵的，在固定核时预算下被排到后面去**，正好把「省机时」这件事反过来算。
    全流程统一转大写再比对。
    """
    import json
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        k = str(k).upper()
        if isinstance(v, dict):
            v = v.get("total") or v.get("core_h")
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _load_scores(path):
    ext = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ext[(r["run_id"], r["bond"])] = float(r["score"])
    return ext


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out", "units.csv"))
    ap.add_argument("--out", default="")
    ap.add_argument("--level", choices=("bond", "molecule", "mol2bond", "coreh"),
                    default="bond",
                    help="coreh = 固定核时预算（budgets 解释为绝对核时）")
    ap.add_argument("--scores", default="", help="外部打分 csv：run_id,bond,score")
    ap.add_argument("--scores-dir", default="",
                    help="目录下所有 scores_*.csv 一次比完（第 4 步的主表）")
    ap.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--coreh", default="",
                    help="core_h.json（mol_id -> 实测核时），由 core_h.py 生成。"
                         "不给则用常数 32 核时/分子。")
    ap.add_argument("--legal", action="store_true",
                    help="只留不泄漏的方法：去掉读 value_mlip 的 U2/U6，"
                         "以及会误导的「oracle 真值排序」")
    args = ap.parse_args(argv[1:])

    budgets = tuple(float(x) for x in args.budgets.split(","))
    if args.level == "coreh" and max(budgets) < 5:
        # 核时预算给 0.1/0.25/0.5 这种比例是没有意义的（连一个分子都装不下）
        budgets = COREH_BUDGETS
        print(f"核时预算用默认 {budgets}（核时）；--budgets 在 coreh 档是绝对值")
    units = load_units(args.units, args.label_col)
    n_bad = sum(1 for u in units if u["bad"])
    n_mol = len({u["run_id"] for u in units})

    # core_h.json 是按 mol_id 记的（一个分子的复核成本与它跑了几档 mn 无关），
    # 而预算评估的单位是 run_id（TISHEI/mn20 与 /mn100 是两个 run）。所以在
    # 这里按 run_id 的前缀展开一次，下游就不用再管两套名字。
    cost_map = None
    if args.coreh:
        raw = _load_core_h(args.coreh)
        cost_map = {}
        for u in units:
            mid = u["run_id"].split("/")[0]
            if mid in raw:
                cost_map[u["run_id"]] = raw[mid]
        if cost_map:
            print(f"核时：{len(cost_map)}/{n_mol} 个 run 用实测值，其余按 "
                  f"{CORE_H_PER_MOL:g} 核时/分子。")
        else:
            print(f"核时：{args.coreh} 里没有一个 mol_id 能对上 units.csv")
            cost_map = None

    print(f"粒度 {args.level}｜单元 {len(units)} / {n_mol} 个 run｜bad {n_bad}"
          f"（{n_bad / len(units):.1%}）｜预算 "
          + (", ".join(f"{b:g} 核时" for b in budgets) if args.level == "coreh"
             else ", ".join(f"{b:.0%}" for b in budgets)))

    methods = list(scorers_bond())
    if args.legal:
        methods = [(n, f) for n, f in methods if n in LEGAL_RULES]
    # 「oracle 真值排序」在核时预算下不是上界，反而会低于实测方法（它先把最贵的
    # 坏分子装进来）。留着它只会让读者以为"模型打败了真值"。--legal 时一并去掉。
    if not args.legal:
        methods.append(("oracle 真值排序（上界）", lambda u: np.inf if u["bad"] else 0.0))
    if cost_map:
        # 核时预算下，"按有无 bad 排序"并不是上界：它会先把最贵的坏分子装进来，
        # 把预算烧在便宜分子本可以覆盖的地方。真正的上界是按 bad/核时 的性价比
        # 排——这相当于背包问题的最佳密度优先解。实测 100 核时下前者 65%、
        # 后者 71%+，差得不多但足以说明"上界"这个词不能乱用。
        # 密度必须带**坏键个数**，不能只用 1/核时：一个分子里 7 根坏键和 1 根
        # 坏键花一样的钱，单用 1/核时会把它们排成同级，于是"上界"反而低于实测
        # 方法（第一版 GBDT 52% vs 上界 38%，一眼就露了）。
        _nbad = {}
        for u in units:
            _nbad[u["run_id"]] = _nbad.get(u["run_id"], 0) + (1 if u["bad"] else 0)
        methods.append(("oracle 每核时（真上界）",
                        lambda u: _nbad[u["run_id"]] / cost_map.get(
                            u["run_id"], CORE_H_PER_MOL)))

    ext_pool = []
    if args.scores_dir:
        import glob
        for p in sorted(glob.glob(os.path.join(args.scores_dir, "scores_*.csv"))):
            ext_pool.append((os.path.basename(p)[7:-4], _load_scores(p)))
    if args.scores:
        ext_pool.append((os.path.basename(args.scores), _load_scores(args.scores)))

    for tag, ext in ext_pool:
        miss = sum(1 for u in units if (u["run_id"], u["bond"]) not in ext)
        if miss:
            print(f"  警告：{tag} 有 {miss} 个单元无打分，按最低分处理")
        methods.append((f"ext:{tag}",
                        lambda u, _e=ext: _e.get((u["run_id"], u["bond"]), -np.inf)))

    all_rows = []
    for name, fn in methods:
        rng = np.random.default_rng(SEED)
        rows = sweep(units, fn, args.level, name, rng, budgets, cost_map=cost_map)
        all_rows += rows
        if args.quiet:
            continue
        print(f"\n{name}   AP={rows[0]['ap']:.3f}")
        print(f"  {'预算':>5}{'成本':>6}{'核时':>7}{'召回':>7}{'漏放':>6}{'效率':>7}"
              f"{'随机':>7}{'随机5-95':>12}")
        for r in rows:
            ci = f"{r['rand_recall_p05']:.0%}-{r['rand_recall_p95']:.0%}"
            ch = f"{r['core_h']:.0f}" if r["core_h"] == r["core_h"] else "—"
            print(f"  {r['budget']:>5.0%}{r['cost']:>6}{ch:>7}{r['recall']:>7.0%}"
                  f"{r['n_miss']:>6}{r['efficiency']:>7.0%}"
                  f"{r['rand_recall_mean']:>7.0%}{ci:>12}")

    cols = ["method", "level", "budget", "cost", "core_h", "n_bad", "n_caught",
            "recall", "n_miss", "efficiency", "ap",
            "rand_recall_mean", "rand_recall_p05", "rand_recall_p95"]
    out = args.out or os.path.join(HERE, "eval_out", f"budget_curve_{args.level}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
