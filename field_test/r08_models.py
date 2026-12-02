#!/usr/bin/env python
"""R08：LR / RF / 小型 MLP + 特征消融，在 20 核时预算下与规则、oracle 同表比较。

对应 `docs/实验报告_R08_小规模模型对照与特征消融.md`。

## 这一份要回答什么

R04 已经证明：**只要有标签，精确背包能在 20 核时里装进 4 个严重分子（16.1 核时）**。
但背包是 oracle —— 它偷看了答案。真正的问题是：**手上有哪些「花钱之前」就得到的量，
能把那 4 个分子排到前面？** 排序能力差 1 名，装篮结果就可能从 4 个掉到 2 个。

所以本脚本不比「谁的 AUC 高」，只比**同一把预算尺子下的装篮结果**。

## 三个设计决定，都是为了「不骗自己」

### 一、特征只准用「复核之前」就有的东西

复核一个分子 = 对 MLIP 几何做一次 PBE0/def2-TZVP 单点 + 一次 Multiwfn。这就是
预算里那个成本本身。所以任何 QTAIM 量（`value_ref`、`value_mlip`、`rel_dev`、
`abs_dev`、以及由它们派生的 `status`/`label`）**都是复核完才有的**，当特征用等于
先花掉全部的钱、拿到答案，再回头排序 —— 省机时这件事根本没发生。

特征分四块，前三块合法、第四块是泄漏上界：

  G 几何   r_ref / r_mlip / dr_A / 同元素对归一化键长 / 配位数      ← 免费
  E 环境   组成计数 / 元素对 / zsum / 是否 R3b                      ← 免费
  F 力     EqV2 在 **DFT 几何**上的逐原子力 f0_mag 的分子级聚合     ← 免费
  Q QTAIM  8 列描述符与 rel_dev                                     ← **花钱才有**

`f0` 与 `f1` 的区别见 `eqv2_atomforce.py`：`f0` 是把 DFT 几何喂给 EqV2、模型想
把每个原子推多远，**不需要参照答案**；`f1` 是弛豫末残余力，28 个分子全收敛在
0.028–0.050，信息量接近零。所以只有 `f0` 进特征，`f1` 不进。

### 二、标签用 `label_flicker` 重算，不用 `labels_mol` 的原值

原 `labels_mol.label_severe` 里 9/10 个分子的「严重」由 BCP 闪断提供（R07 §3）。
拿它当目标，模型学的是「哪根键的 BCP 在阈值附近翻面」，不是「哪个分子真有问题」。
这里按 R07 的口径重算，并把**四种目标并排报**，因为 D29（严重口径）还没定：

  sev05      th=0.05 下 severe>0          8/26   ← 主目标
  genuine05  th=0.05 下有真拓扑事件        7/26
  any05      去掉闪断后仍有任意异常        10/26
  old        原始 label_severe            10/26   ← 含闪断污染，仅作对照

`geo`（|rel_dev|>1）只有 YUPCIV 一个正例，正例数 1 训不了，只在表里标注不单独建靶。

### 三、模型只做 leave-one-out，不报折内指标

26 个分子 / 8 个正例。任何 5 折的折内指标都是噪声。所以：LOO 出折外分数 →
交给**同一个装篮函数** → 与规则、随机、oracle 走同一条尺子。RF 与 MLP 再对
5 个种子取概率平均，压掉初始化方差。

## 装篮规则：与 `budget_eval.evaluate_coreh` 同一套

按分数从高到低往篮子里装，**装不下就跳过、继续往下装便宜的**，不整体停。
这个「跳过」不是细节：R04 §1 的贪心缺陷之一就是「买不起就整条链断掉」，
被记成低召回。所有方法（含规则、含随机）共用这一个函数，才谈得上横比。

## 用法

    python r08_models.py --explore                 # 打印分子级特征表
    python r08_models.py                           # 主目标 sev05，全部消融
    python r08_models.py --target any05 --ablate   # 换目标
    python r08_models.py --budget 20,24,40         # 三档预算
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import budget_bound as bb   # noqa: E402
import label_flicker as lf  # noqa: E402

Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Si": 14,
     "Cl": 17, "Br": 35, "I": 53, "Ti": 22}

# 标签表里 n_confirmed=0 的分子不能进选品：它们没有确认记录，既不算干净也不算脏，
# 按 R01 协议「缺失不填 0」处理。它们仍在特征表里，只是不进分子级评估。
UNJUDGEABLE = ("HIXYES", "XUYCAV")

# MAPHAN 是全库唯一含 F 的分子（Ti + 2F + 13C + 14H），原子力 10.51 eV/Å 对次高
# 1.80 是 5.8 倍断层 —— R07 §2 判定为域外样本。这里保留它（全库最贵的一条真实
# 线索），但正例里它不算严重，所以它天然是「误报」侧的压力测试。
# 四条规则基线。前三条只用免费量；最后一条读 rel_dev（要 QTAIM），放进来是为了
# 量化「开卷」能多拿多少 —— 它不是一个可以部署的方法。
RULES = ("rule:max_r", "rule:max_zpair", "rule:max_f0", "rule:max_absrel")

OOD = ("MAPHAN",)


def fv(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def rd(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 分子级特征

def load_molecules():
    """返回 {mol: {...}}，含三块合法特征 + 一块泄漏特征 + 成本 + 组成。"""
    units = rd("units.csv")
    af = rd("atomforce_long.csv")
    cost = {r["mol_id"]: r for r in rd("cost_estimate.csv")}

    M = collections.defaultdict(lambda: {
        "bonds": [], "comp": collections.Counter(), "f0": [], "f0_ti": [],
    })

    for r in units:
        m = r["mol_id"]
        M[m]["bonds"].append({
            "bond": r["bond"], "pair": r["elem_pair"], "status": r["status"],
            "r_ref": fv(r["r_ref_A"]), "r_mlip": fv(r["r_mlip_A"]),
            "dr": fv(r["dr_A"]),
            "v_ref": fv(r["value_ref"]), "v_mlip": fv(r["value_mlip"]),
            "rel_dev": fv(r["rel_dev"]), "abs_dev": fv(r["abs_dev"]),
            "max_nb": fv(r["max_neighbors"]), "group": r["group"],
        })

    for r in af:
        m = r["mol_id"]
        e, f = r["element"], float(r["f0_mag_eV_per_A"])
        M[m]["comp"][e] += 1
        M[m]["f0"].append(f)
        if e == "Ti":
            M[m]["f0_ti"].append(f)

    for m in M:
        c = cost.get(m)
        M[m]["n_atoms"] = int(c["n_atoms"]) if c else len(M[m]["f0"])
        M[m]["cost_est"] = float(c["cost_est_A"])
        M[m]["cost_act"] = float(c["cost_actual_A"])
    return M


def mol_features(d):
    """把分子级原始量摊平成特征。

    返回 (dict, block_of) —— block_of 记录每个特征属于哪一块，消融时按块取列。
    """
    bs = d["bonds"]
    f = {}
    blk = {}

    def put(k, v, b):
        f[k] = float(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else 0.0
        blk[k] = b

    # ---- G：只看键长，两侧都免费（r_ref 来自参照几何的邻居表，r_mlip 来自模型弛豫）
    rr = [b["r_ref"] for b in bs if b["r_ref"] is not None]
    rm = [b["r_mlip"] for b in bs if b["r_mlip"] is not None]
    dr = [abs(b["dr"]) for b in bs if b["dr"] is not None]

    # 同分子同元素对归一化：|r_mlip - median(r_ref of that pair)| / median。
    # 这一列是「闪断检测器」的直接翻译 —— 不用 QTAIM 也能算。
    byp = collections.defaultdict(list)
    for b in bs:
        if b["r_ref"] is not None:
            byp[b["pair"]].append(b["r_ref"])
    med = {p: float(np.median(v)) for p, v in byp.items() if v}
    zs = []
    for b in bs:
        p, r = b["pair"], b["r_mlip"]
        if r is None or p not in med or med[p] <= 0:
            continue
        zs.append(abs(r - med[p]) / med[p])

    put("g_r_ref_max", max(rr) if rr else None, "G")
    put("g_r_mlip_max", max(rm) if rm else None, "G")
    put("g_dr_max", max(dr) if dr else None, "G")
    put("g_zpair_max", max(zs) if zs else None, "G")
    put("g_zpair_mean", float(np.mean(zs)) if zs else None, "G")
    put("g_n_long", sum(1 for r in rm if r > 2.45), "G")
    put("g_max_nb", max((b["max_nb"] or 0) for b in bs), "G")

    # ---- E：组成与配位环境
    c = d["comp"]
    put("e_n_atoms", d["n_atoms"], "E")
    put("e_n_bonds", len(bs), "E")
    put("e_zsum", sum(Z.get(e, 0) * k for e, k in c.items()), "E")
    for e in ("C", "H", "Cl", "O", "N", "S", "P", "F", "I", "Si", "Ti"):
        put(f"e_n_{e}", c.get(e, 0), "E")
    pc = collections.Counter(b["pair"] for b in bs)
    for p in ("C-Ti", "Cl-Ti", "O-Ti", "Ti-Ti", "I-Ti"):
        put(f"e_pair_{p}", pc.get(p, 0), "E")
    put("e_is_R3b", 1.0 if bs and bs[0]["group"] == "R3b" else 0.0, "E")

    # ---- F：EqV2 在 DFT 几何上的力（免费），分子级聚合
    f0 = d["f0"] or [0.0]
    ti = d["f0_ti"] or [0.0]
    others = [x for x in f0 if x > 0]
    put("f_max", max(f0), "F")
    put("f_mean", float(np.mean(f0)), "F")
    put("f_ti_max", max(ti), "F")
    put("f_nonTi_max", max([x for x in f0 if x not in ti] or [0.0]), "F")
    put("f_n_gt1", sum(1 for x in f0 if x > 1.0), "F")
    put("f_ratio_ti", (max(ti) / float(np.median(others))) if others and max(ti) > 0 else 0.0, "F")

    # ---- Q：QTAIM（泄漏，只做上界）
    rel = [abs(b["rel_dev"]) for b in bs if b["rel_dev"] is not None]
    vm = [b["v_mlip"] for b in bs if b["v_mlip"] is not None]
    put("q_absrel_max", max(rel) if rel else None, "Q")
    put("q_absrel_mean", float(np.mean(rel)) if rel else None, "Q")
    put("q_rho_mlip_min", min(vm) if vm else None, "Q")
    put("q_rho_mlip_max", max(vm) if vm else None, "Q")
    put("q_n_missing", sum(1 for b in bs if b["v_mlip"] is None), "Q")
    return f, blk


# ---------------------------------------------------------------- 标签

def track_labels(M, prov, th_dr=0.10, th_rho=1.0, th_f=1.5, mols=None):
    """四轨标签（R07 §7 D29 更正后的形式）。

    ①几何：max|dr_A| > th_dr            —— 免费
    ②密度：max|rel_dev| > th_rho        —— 要 QTAIM
    ③拓扑：genuine 事件（th 见 label_flicker） —— 要 QTAIM
    ④力　：max f0_mag > th_f            —— 免费

    四轨的「贵/便宜」属性不同，这正是不能合并成一个布尔值的原因：
    合并后你无法回答「这条结论是靠免费量得到的，还是靠花了钱才得到的」。
    """
    mols = mols or sorted(M)
    T = {}
    for m in mols:
        bs = M[m]["bonds"]
        geo = max([abs(b["dr"]) for b in bs if b["dr"] is not None] or [0.0]) > th_dr
        den = max([abs(b["rel_dev"]) for b in bs if b["rel_dev"] is not None] or [0.0]) > th_rho
        p = prov.get(m, {})
        topo = p.get("genuine", 0) > 0
        frc = max(M[m]["f0"] or [0.0]) > th_f
        T[m] = {"geo": int(geo), "den": int(den), "topo": int(topo), "frc": int(frc),
                "quad": int(geo or den or topo or frc)}
    return T


def load_targets(th=0.05):
    """四种分子级目标 + 严重分子集合。全部基于 label_flicker 重算。"""
    units, key = lf.load()
    verdict = lf.classify(units, th)
    prov = lf.relabel(units, key, verdict, th)
    old = {r["mol_id"]: int(r["label_severe"]) for r in rd("labels_mol.csv")}

    T = {}
    zero = {"severe": 0, "any": 0, "flicker": 0, "genuine": 0, "numeric": 0}
    for m in old:                       # 以全部 28 个分子为界，不漏掉全零分子
        p = prov.get(m, zero)           # relabel 是 defaultdict，只有 grade>0 才建键
        T[m] = {
            "sev05": int(p["severe"] > 0),
            "genuine05": int(p["genuine"] > 0),
            "any05": int((p["any"] - p["flicker"]) > 0),
            "old": int(old.get(m, 0) > 0),
        }
    return T, prov, old


# ---------------------------------------------------------------- 模型

def make_models(seed=20261205):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # LR：L2 + 平衡权重。26 样本下面是「几乎只能画一条直线」的模型，
    # 这正是它的用处 —— 如果直线就够，没必要上 RF。
    lr = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced",
                                   max_iter=2000, solver="lbfgs")),
    ])
    # RF：树很浅（深度 3、叶 2）。深树在这批数据上必然过拟合：26 样本里
    # 8 个正例，深度 5 就能把训练集背下来。
    rf = Pipeline([
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=3, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=seed, n_jobs=1)),
    ])
    # MLP：一个隐层 8 个单元、alpha=1.0 的强 L2，lbfgs 而不是 adam
    # （小样本上 lbfgs 更稳，不用调学习率）。
    mlp = Pipeline([
        ("sc", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(8,), alpha=1.0, max_iter=5000,
                              solver="lbfgs", random_state=seed)),
    ])
    return {"LR": lr, "RF": rf, "MLP": mlp}


def loo_scores(X, y, model, seeds=(20261205, 7, 13, 29, 41)):
    """leave-one-out 折外概率，多种子平均。返回长度 n 的分数数组。"""
    from sklearn.base import clone

    n = len(y)
    acc = np.zeros(n)
    for s in seeds:
        est = clone(model)
        # Pipeline 里的随机种子在末层估计器上，clone 后逐个改
        for step in getattr(est, "steps", []):
            obj = step[1]
            if hasattr(obj, "random_state"):
                obj.set_params(random_state=s)
        for i in range(n):
            tr = np.arange(n) != i
            if len(set(y[tr])) < 2:      # 训练侧只剩一类，退化成常数
                acc[i] += float(np.mean(y[tr])) if tr.any() else 0.0
                continue
            est.fit(X[tr], y[tr])
            p = est.predict_proba(X[i:i + 1])[0]
            acc[i] += float(p[1]) if len(p) > 1 else float(p[0])
    return acc / len(seeds)


# ---------------------------------------------------------------- 装篮

def pack(scores, cost, budget, mols):
    """按分数从高到低装篮，装不下就跳过继续往下。返回 (picked, spent)。"""
    order = sorted(range(len(mols)), key=lambda i: (-scores[i], mols[i]))
    spent, picked = 0.0, []
    for i in order:
        c = cost[mols[i]]
        if spent + c > budget:
            continue
        picked.append(mols[i])
        spent += c
    return picked, spent


def evaluate(picked, spent, mols, T, prov, target, cost):
    """实花 / 抓到 / 误报成本 / 超支。"""
    pos = {m for m in mols if T[m][target]}
    hit = [m for m in picked if m in pos]
    waste = sum(cost[m] for m in picked if m not in pos)
    anyhit = [m for m in picked if prov.get(m, {}).get("any", 0) - prov.get(m, {}).get("flicker", 0) > 0]
    return {
        "n": len(picked), "spent": spent, "hit": len(hit), "pos": len(pos),
        "waste": waste, "anyhit": len(anyhit),
        "recall": (len(hit) / len(pos)) if pos else float("nan"),
    }


def auroc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    # Mann-Whitney，含平局 0.5 处理
    r = np.argsort(np.argsort(s)) + 1.0
    order = np.argsort(s)
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


# ---------------------------------------------------------------- 规则基线

def rule_scores(M, mols, kind):
    """规则打分（分子级 = 该分子内逐键规则的极值）。"""
    out = {}
    for m in mols:
        bs = M[m]["bonds"]
        if kind == "rule:max_r":
            v = max([b["r_mlip"] for b in bs if b["r_mlip"] is not None] or [0.0])
        elif kind == "rule:max_zpair":
            byp = collections.defaultdict(list)
            for b in bs:
                if b["r_ref"] is not None:
                    byp[b["pair"]].append(b["r_ref"])
            med = {p: float(np.median(v_)) for p, v_ in byp.items() if v_}
            zs = [abs(b["r_mlip"] - med[b["pair"]]) / med[b["pair"]]
                  for b in bs if b["r_mlip"] is not None and b["pair"] in med
                  and med[b["pair"]] > 0]
            v = max(zs or [0.0])
        elif kind == "rule:max_f0":
            v = max(M[m]["f0"] or [0.0])
        elif kind == "rule:max_absrel":
            # 泄漏规则：rel_dev 要 QTAIM 才有。放进来只是为了量化「开卷」值多少。
            v = max([abs(b["rel_dev"]) for b in bs if b["rel_dev"] is not None] or [0.0])
        else:
            raise ValueError(kind)
        out[m] = v
    return np.array([out[m] for m in mols])


# ---------------------------------------------------------------- 主流程

def run(args):
    M = load_molecules()
    T, prov, old = load_targets(args.th)
    mols = sorted(m for m in M if m not in UNJUDGEABLE)
    tracks = track_labels(M, prov, args.th_dr, args.th_rho, args.th_f)
    for m in T:
        T[m].update(tracks[m])

    if args.tracks:
        print(f"四轨标签（dr>{args.th_dr} Å｜|rel_dev|>{args.th_rho}｜"
              f"genuine@{args.th}｜f0>{args.th_f} eV/Å）")
        print(f"{'分子':9s}{'geo':>5}{'den':>5}{'topo':>6}{'frc':>5}{'任一':>5}"
              f"{'max|dr|':>9}{'max|rel|':>9}{'f_max':>7}   原标签")
        for m in mols:
            t = tracks[m]
            bs = M[m]["bonds"]
            dr = max([abs(b["dr"]) for b in bs if b["dr"] is not None] or [0.0])
            rl = max([abs(b["rel_dev"]) for b in bs if b["rel_dev"] is not None] or [0.0])
            print(f"{m:9s}{t['geo']:>5}{t['den']:>5}{t['topo']:>6}{t['frc']:>5}"
                  f"{t['quad']:>5}{dr:>9.3f}{rl:>9.3f}{max(M[m]['f0'] or [0]):>7.2f}"
                  f"   {'severe' if T[m]['old'] else 'clean'}")
        print("\n各轨命中数：" + "，".join(
            f"{k}={sum(tracks[m][k] for m in mols)}"
            for k in ("geo", "den", "topo", "frc", "quad")))
        # 四轨之间的重叠：谁被某一轨单独抓出来
        for k in ("geo", "den", "topo", "frc"):
            only = [m for m in mols if tracks[m][k] and
                    sum(tracks[m][j] for j in ("geo", "den", "topo", "frc")) == 1]
            if only:
                print(f"  {k} 独占（其余三轨都没抓到）：{only}")
        return 0

    feats, blk = {}, None
    for m in mols:
        fx, blk = mol_features(M[m])
        feats[m] = fx
    names = list(feats[mols[0]].keys())
    blocks = {}
    for k in names:
        blocks.setdefault(blk[k], []).append(k)

    y = np.array([T[m][args.target] for m in mols])
    Xall = np.array([[feats[m][k] for k in names] for m in mols], float)
    cost_est = {m: M[m]["cost_est"] for m in mols}
    cost_act = {m: M[m]["cost_act"] for m in mols}

    if args.explore:
        print(f"分子 {len(mols)}｜目标 {args.target} 正例 {int(y.sum())}｜特征 {len(names)}")
        print(f"{'分子':9s}{'severe':>7}{'any':>5}{'gen':>5}{'est':>7}{'act':>7}"
              f"{'f_max':>8}{'zpair':>8}{'r_max':>8}")
        for m in mols:
            p = prov.get(m, {})
            print(f"{m:9s}{p.get('severe', 0):>7}{p.get('any', 0) - p.get('flicker', 0):>5}"
                  f"{p.get('genuine', 0):>5}{cost_est[m]:>7.2f}{cost_act[m]:>7.2f}"
                  f"{feats[m]['f_max']:>8.2f}{feats[m]['g_zpair_max']:>8.3f}"
                  f"{feats[m]['g_r_mlip_max']:>8.3f}")
        print(f"\n标签正例数：" + "，".join(
            f"{t}={sum(T[m][t] for m in mols)}" for t in ("sev05", "genuine05", "any05", "old")))
        print("特征块：" + "；".join(f"{b}={len(v)}" for b, v in sorted(blocks.items())))
        return 0

    # ---- 消融组合
    #
    # 关键的一组是 `G−zpair` 与 `zpair` 的对照：`g_zpair_max` 用的量
    # （|r_mlip − 同元素对中位| / 中位）和「闪断 vs 真断」的判据（|差| ≤ 0.15 Å）
    # 是同一个量的绝对版与相对版。也就是说，**这一列本身就在复述标签的定义**。
    # 把它单独拿出来、再从 G 里剔掉，才能看出「0.9 的 AUROC 里有多少是定义自带的」。
    combos = [
        ("G", lambda k, b: b == "G"),
        ("G−zpair", lambda k, b: b == "G" and "zpair" not in k),
        ("zpair", lambda k, b: "zpair" in k),
        ("E", lambda k, b: b == "E"),
        ("F", lambda k, b: b == "F"),
        ("G+E+F", lambda k, b: b in ("G", "E", "F")),
        ("G+E+F+Q(泄漏)", lambda k, b: True),
    ]
    if not args.ablate:
        combos = [("G+E+F", lambda k, b: b in ("G", "E", "F"))]

    models = make_models()

    # 所有方法的分数只算一次，后面所有表都复用 —— 避免「换个表换个分数」
    scores = {}
    for kind in RULES:
        scores[(kind, "—")] = rule_scores(M, mols, kind)
    for cname, cpred in combos:
        cols = [i for i, k in enumerate(names) if cpred(k, blk[k])]
        for mname, est in models.items():
            scores[(mname, cname)] = loo_scores(Xall[:, cols], y, est,
                                                seeds=tuple(args.seeds))

    cms = {"est": cost_est, "act": cost_act}

    # ---- 表 1：排序能力（不含预算）
    print("=" * 96)
    print(f"表 1｜排序能力　目标 {args.target}（正例 {int(y.sum())}/{len(mols)}）"
          f"｜th={args.th}｜特征 {len(names)} 列")
    print("=" * 96)
    print(f"{'方法':<20}{'特征块':<16}{'AUROC':>7}{'95%CI':>15}{'AP':>7}   备注")
    rank1 = sorted(scores.items(), key=lambda kv: -auroc(y, kv[1]))
    for (mn, fn), sc in rank1:
        note = ""
        if mn == "rule:max_absrel":
            note = "泄漏：rel_dev 要 QTAIM"
        if fn.endswith("(泄漏)"):
            note = "泄漏：Q 块要 QTAIM"
        if mn in ("RF", "MLP", "LR") and fn == "G+E+F":
            note = (note + "；" if note else "") + "合法口径"
        lo, hi = boot_ci(y, sc)
        print(f"{mn:<20}{fn:<16}{auroc(y, sc):>7.3f}"
              f"{f'[{lo:.2f},{hi:.2f}]':>15}{ap_score(y, sc):>7.3f}   {note}")

    # ---- 表 2：预算扫描（同一排序、不同预算）
    print("\n" + "=" * 96)
    print(f"表 2｜装篮结果　成本口径 = {args.cost}（选择时用的是这份报价）")
    print("=" * 96)
    cm = cms[args.cost]
    hdr = f"{'方法':<20}{'特征块':<16}"
    for b in args.budgets:
        hdr += f"{'H@' + format(b, '.0f'):>6}{'实花':>7}{'误报':>7}"
    print(hdr)
    for (mn, fn) in [k for k, _ in rank1]:
        line = f"{mn:<20}{fn:<16}"
        for b in args.budgets:
            picked, spent = pack(scores[(mn, fn)], cm, b, mols)
            r = evaluate(picked, spent, mols, T, prov, args.target, cm)
            line += f"{r['hit']:>6}{r['spent']:>7.2f}{r['waste']:>7.2f}"
        print(line)

    # 随机基线：同一预算下重抽 2000 次
    rng = np.random.default_rng(20261205)
    print(f"{'随机排序':<20}{'—':<16}", end="")
    for b in args.budgets:
        hs, ws = [], []
        for _ in range(args.n_rand):
            picked, spent = pack(rng.random(len(mols)), cm, b, mols)
            r = evaluate(picked, spent, mols, T, prov, args.target, cm)
            hs.append(r["hit"])
            ws.append(r["waste"])
        print(f"{np.mean(hs):>6.2f}{'':>7}{np.mean(ws):>7.2f}", end="")
    print(f"   （{args.n_rand} 次；实花随抽样变，不单列）")

    # ---- oracle：精确背包（偷看答案）
    hs = {m: T[m][args.target] for m in mols}
    Hmax = int(y.sum())
    print(f"\n{'oracle 精确背包（偷看答案）':<20}{'—':<16}", end="")
    for b in args.budgets:
        for tag in (args.cost,):
            at = bb.dp_min_cost(mols, min(10, Hmax), min(12, Hmax), cms[tag], hs, hs)
            best = max((k for k in range(min(10, Hmax) + 1) if at[k][k] <= b), default=0)
            print(f"{best:>6}{'':>7}{'':>7}", end="")
    print("   （该预算是「用报价算成本」下的可达最大 H）")

    print("\n达 H=k 的最低成本（报价口径）：")
    for tag in ("est", "act"):
        at = bb.dp_min_cost(mols, min(10, Hmax), min(12, Hmax), cms[tag], hs, hs)
        print(f"  {tag}: " + "  ".join(f"H={k}:{at[k][k]:.1f}"
                                       for k in range(min(10, Hmax) + 1) if at[k][k] < 1e9))

    # ---- KPI：这就是你定的目标 —— 模型 @ 少预算 是否达到规则 @ 多预算
    b_lo, b_hi = args.budgets[0], args.budgets[-1]
    print(f"\nKPI｜目标「{b_lo:.0f} 核时达到规则 {b_hi:.0f} 核时档」")
    print(f"{'方法':<20}{'特征块':<16}{f'H@{b_lo:.0f}':>7}{f'H@{b_hi:.0f}':>7}"
          f"{f'误报@{b_lo:.0f}':>10}   判定")
    rule_hi = {}
    rows_kpi = []
    for (mn, fn), sc in rank1:
        h = {}
        w = {}
        for b in (b_lo, b_hi):
            picked, spent = pack(sc, cm, b, mols)
            r = evaluate(picked, spent, mols, T, prov, args.target, cm)
            h[b], w[b] = r["hit"], r["waste"]
        if mn.startswith("rule:"):
            rule_hi[mn] = h[b_hi]
        rows_kpi.append((mn, fn, h, w))
    best_rule_hi = max(rule_hi.values()) if rule_hi else 0
    for mn, fn, h, w in rows_kpi:
        tag = ""
        if not mn.startswith("rule:"):
            tag = ("达标" if h[b_lo] >= best_rule_hi else
                   f"差 {best_rule_hi - h[b_lo]}")
            if fn.endswith("(泄漏)"):
                tag += "（泄漏）"
        print(f"{mn:<20}{fn:<16}{h[b_lo]:>7}{h[b_hi]:>7}{w[b_lo]:>10.2f}"
              f"   {tag}")
    print(f"\n  规则在 {b_hi:.0f} 档的最高 H = {best_rule_hi}"
          f"（{'、'.join(f'{k}:{v}' for k, v in rule_hi.items())}）")

    # ---- 表 3：成本口径敏感性（报价 vs 实际）
    print("\n" + "=" * 96)
    print(f"表 3｜成本口径：同一排序，「按报价装篮」后实际花了多少（预算 {args.budgets[0]:.0f}）")
    print("=" * 96)
    print(f"{'方法':<20}{'特征块':<16}{'报价实花':>9}{'实际实花':>9}{'偏差':>8}"
          f"{'H(报价)':>8}{'H(实际)':>8}")
    for (mn, fn) in [k for k, _ in rank1]:
        p_est, s_est = pack(scores[(mn, fn)], cost_est, args.budgets[0], mols)
        r_est = evaluate(p_est, s_est, mols, T, prov, args.target, cost_est)
        act_spent = sum(cost_act[m] for m in p_est)
        dev = (act_spent - s_est) / s_est if s_est else float("nan")
        print(f"{mn:<20}{fn:<16}{s_est:>9.2f}{act_spent:>9.2f}{dev:>7.0%}"
              f"{r_est['hit']:>8}{r_est['hit']:>8}")

    # ---- 表 4：置换检验（**必须重训**）
    if args.n_perm <= 0:
        print("\n（跳过表 4 置换检验：--n-perm 0）")
        return 0
    print("\n" + "=" * 96)
    print(f"表 4｜置换检验：打乱标签后**从头重训**（{args.n_perm} 次，单种子，"
          f"树上限 200 棵省时）")
    print("=" * 96)
    cols = [i for i, k in enumerate(names) if blk[k] in ("G", "E", "F")]
    Xg = Xall[:, cols]
    for mname, est in models.items():
        obs, p, null = perm_test(Xg, y, est, args.n_perm, seed=args.seeds[0])
        print(f"  {mname:<5} AUROC={obs:.3f}｜零分布 中位 {np.median(null):.3f} "
              f"p95 {np.percentile(null, 95):.3f}｜p={p:.3f}"
              f"｜{'超过零分布 95% 分位' if p < 0.05 else '落在零分布内'}")
    return 0


def boot_ci(y, s, n=2000, seed=20261205):
    """AUROC 的自助法 95% 区间：**重抽分子，不重训**。

    所以它度量的是「这一份分数的排序在这 26 个分子上的抽样误差」，
    不包含「换一批训练数据会让分数怎么变」。后者要靠重训，代价是 n 倍 LOO。
    区间只用来判断「0.75 和 0.93 算不算不同」，不能当成模型的泛化区间。
    """
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    rng = np.random.default_rng(seed)
    n_ = len(y)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, n_, n_)
        if len(set(y[idx])) < 2:
            continue
        v = auroc(y[idx], s[idx])
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ap_score(y, s):
    """平均精度（precision-recall 曲线下面积），正例少时比 AUROC 更敏感。"""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum()) if y.sum() else float("nan")


def perm_test(X, y, est, n_perm=100, seed=7):
    """标签置换 + 重训的零分布。

    为什么必须重训：只打乱标签、沿用同一份分数，等于问「这份分数和随机标签
    有多巧」—— 它检验的是分数的分布，不是「模型+标签」这条链。真正的零假设是
    「标签与特征无关」，那就必须让模型在打乱后的标签上重新拟合一次。
    代价是 n_perm 倍 LOO，所以这里单种子、树数压到 200。
    """
    from sklearn.base import clone

    def fast():
        e = clone(est)
        for step in getattr(e, "steps", []):
            if hasattr(step[1], "n_estimators"):
                step[1].set_params(n_estimators=100)
        return e

    obs = auroc(y, loo_scores(X, y, est, seeds=(seed,)))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        if len(set(yp)) < 2:
            continue
        sc = loo_scores(X, yp, fast(), seeds=(seed,))
        v = auroc(yp, sc)
        if not math.isnan(v):
            null.append(v)
    null = np.array(null)
    p = (np.sum(null >= obs) + 1) / (len(null) + 1)
    return obs, p, null


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="sev05",
                    choices=("sev05", "genuine05", "any05", "old",
                             "geo", "den", "topo", "frc", "quad"))
    ap.add_argument("--th", type=float, default=0.05)
    ap.add_argument("--th-dr", type=float, default=0.10)
    ap.add_argument("--th-rho", type=float, default=1.0)
    ap.add_argument("--th-f", type=float, default=1.5)
    ap.add_argument("--tracks", action="store_true", help="只打印四轨标签表")
    ap.add_argument("--budget", default="20,24,40", help="逗号分隔的核时预算")
    ap.add_argument("--cost", default="est", choices=("est", "act"))
    ap.add_argument("--seeds", default="20261205,7,13")
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--n-rand", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=50)
    args = ap.parse_args(argv[1:])
    args.budgets = [float(x) for x in args.budget.split(",")]
    args.seeds = [int(x) for x in args.seeds.split(",")]
    return run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
