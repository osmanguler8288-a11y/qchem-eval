#!/usr/bin/env python
"""成本估计重建：定位异常环节、按环节建模、保守化、重算预算名单。

对应 `docs/实验报告_R05_成本估计重建与超支率.md`（执行计划 v0.3 的 P0 首项）。

## 为什么要重建

旧估计量 `cost = 0.0007 · n_atoms^2.47`（R02）只有原子数一个特征，留一误差中位
17.6%、p90 40.1%，且对 YUPCIV 低估 7.7 倍。R03/R04 已证明这个误差不是"加噪声"，
而是**直接反转决策**：估计口径下 YUPCIV 是全库第 5 便宜的分子，会把它当便宜严重
分子买进来，20 核时实花 56–61 核时。

本脚本做四件事：

  1. 按环节分解成本（MLIP 单点 / QTAIM / DFT 参考），先看异常在哪一环；
  2. 用作业层的 wall/atom 做稳健离群检测（MAD z），判断 YUPCIV 是物理成本还是作业异常；
  3. 重建估计量：加电子数（ΣZ）与键数，留一验证；
  4. 保守化：预测 × κ，κ = exp(留一对数残差 p90)，再看 20 核时的超支率与达标情况。

用法：
    python cost_rebuild.py
    python cost_rebuild.py --boot 2000
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")

Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17,
     "Br": 35, "I": 53, "Ti": 22}


# ---------------------------------------------------------------- 数据装载
def load_ledger():
    """按分子聚合三个环节的核时；缺失环节记 None 而不是 0。"""
    core = collections.defaultdict(dict)
    wall = collections.defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(OUT, "cost_ledger.csv"), encoding="utf-8")):
        m, s = r["mol_id"].upper(), r["step"]
        if r["basis"] == "missing" or not r["core_h"]:
            core[m][s] = None
            wall[m][s] = None
        else:
            core[m][s] = float(r["core_h"])
            wall[m][s] = float(r["wall_h"] or 0.0)
    return core, wall


def load_comp():
    """从 atoms_long 取每分子的元素计数（按 atom_idx 去重）。"""
    seen = collections.defaultdict(set)
    comp = collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open(os.path.join(OUT, "atoms_long.csv"), encoding="utf-8")):
        m, i, e = r["mol_id"].upper(), r["atom_idx"], r["element"]
        if (i, e) in seen[m]:
            continue
        seen[m].add((i, e))
        comp[m][e] += 1
    return comp


def load_natoms():
    return {r["mol_id"].upper(): int(r["n_atoms"])
            for r in csv.DictReader(open(os.path.join(OUT, "cost_estimate.csv"), encoding="utf-8"))}


def load_old_est():
    return {r["mol_id"].upper(): float(r["cost_est_A"])
            for r in csv.DictReader(open(os.path.join(OUT, "cost_estimate.csv"), encoding="utf-8"))}


def load_nbonds():
    """距离连通得到的键数（不依赖 QTAIM，新分子也算得出）。"""
    n = collections.Counter()
    p = os.path.join(OUT, "units.csv")
    for r in csv.DictReader(open(p, encoding="utf-8")):
        n[r["mol_id"].upper()] += 1
    return n


# ---------------------------------------------------------------- 特征
def features(m, comp, nb):
    c = comp[m]
    zsum = sum(Z.get(e, 0) * k for e, k in c.items())
    return {
        "n_atoms": sum(c.values()),
        "zsum": zsum,
        "n_bonds": nb.get(m, 0),
        "n_I": c.get("I", 0),
        "n_S": c.get("S", 0),
        "n_P": c.get("P", 0),
        "n_Ti": c.get("Ti", 0),
    }


# ---------------------------------------------------------------- 建模
def design(ms, F, cols):
    return np.array([[F[m][c] for c in cols] for m in ms], float)


def fit_loglin(X, y):
    """log(y) = b0 + Σ b·log(x)。X 已是原始量，这里取 log。"""
    L = np.log(np.maximum(X, 1e-9))
    A = np.hstack([np.ones((len(L), 1)), L])
    coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    return coef


def pred_loglin(coef, X):
    L = np.log(np.maximum(X, 1e-9))
    A = np.hstack([np.ones((len(L), 1)), L])
    return np.exp(A @ coef)


def loo(ms, F, y, cols):
    """留一预测，返回 pred 数组与对数残差。"""
    pred = np.zeros(len(ms))
    for i, m in enumerate(ms):
        idx = [j for j in range(len(ms)) if j != i]
        Xtr = design([ms[j] for j in idx], F, cols)
        c = fit_loglin(Xtr, np.array([y[ms[j]] for j in idx]))
        pred[i] = pred_loglin(c, design([m], F, cols))[0]
    res = np.log(y_arr(ms, y)) - np.log(pred)
    return pred, res


def y_arr(ms, y):
    return np.array([y[m] for m in ms], float)


def pack(score, budget, costsel, costset):
    """按分数降序装篮，买不起跳过（与 budget_lowT 同一规则，便于对照）。"""
    order = sorted(score, key=lambda m: (-score[m], m))
    tot, picked = 0.0, []
    for m in order:
        if tot + costsel[m] <= budget + 1e-9:
            tot += costsel[m]
            picked.append(m)
    return picked, sum(costset[m] for m in picked)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=0)
    args = ap.parse_args(argv[1:])

    core, wall = load_ledger()
    comp = load_comp()
    nat = load_natoms()
    old = load_old_est()
    nb = load_nbonds()
    mols = sorted(core)
    F = {m: features(m, comp, nb) for m in mols}
    # 标签表：只有 n_confirmed>0 的分子才能进装篮/打分。HIXYES、XUYCAV 的确认记录为 0，
    # 按 R01 协议「缺失不填 0」不当作干净分子，它们只参与成本建模，不参与选品。
    labels = {r["mol_id"].upper(): r for r in csv.DictReader(
        open(os.path.join(OUT, "labels_mol.csv"), encoding="utf-8"))}
    pickable = [m for m in mols if m in labels and int(labels[m]["n_confirmed"]) > 0]

    # ---- QTAIM 缺失：用 s/atom 中位填补（不填 0）
    ratio = [core[m]["qtaim"] / nat[m] for m in mols if core[m].get("qtaim")]
    q_med = float(np.median(ratio))
    for m in mols:
        if core[m].get("qtaim") is None:
            core[m]["qtaim"] = q_med * nat[m]

    act = {m: (core[m]["mlip_sp"] or 0) + core[m]["qtaim"] for m in mols}
    full = {m: act[m] + (core[m]["ref_sp"] or 0) for m in mols}

    print(f"分子 {len(mols)}｜A 场景合计 {sum(act.values()):.1f}｜B 场景合计 {sum(full.values()):.1f}"
          f"｜参考侧占 {1 - sum(act.values()) / sum(full.values()):.1%}")
    print(f"QTAIM 缺失 {sum(1 for m in mols if wall[m].get('qtaim') is None)} 个，"
          f"按 {q_med:.4f} 核时/原子 填补\n")

    # ---- §1 环节分解
    print("=" * 96)
    print("§1 成本结构（核时）")
    print("=" * 96)
    print(f"{'分子':8s}{'原子':>5}{'ΣZ':>6}{'键数':>5}{'MLIP':>8}{'QTAIM':>7}{'参考':>8}"
          f"{'A':>8}{'B':>8}{'MLIP占比':>9}")
    for m in sorted(mols, key=lambda x: -act[x]):
        c = core[m]
        ml = c["mlip_sp"] or 0
        print(f"{m:8s}{nat[m]:5d}{F[m]['zsum']:6d}{F[m]['n_bonds']:5d}"
              f"{ml:8.2f}{c['qtaim']:7.2f}{(c['ref_sp'] or 0):8.2f}"
              f"{act[m]:8.2f}{full[m]:8.2f}{ml / act[m]:9.1%}")

    # ---- §2 作业层离群检测
    print(f"\n{'=' * 96}\n§2 MLIP 单点 wall/atom 的稳健离群检测\n{'=' * 96}")
    rate = {m: (wall[m]["mlip_sp"] or 0) / nat[m] for m in mols}
    med = float(np.median(list(rate.values())))
    mad = float(np.median([abs(v - med) for v in rate.values()]))
    print(f"中位 {med:.4f} h/atom｜MAD {mad:.4f}｜稳健 z = (x−中位)/(1.4826·MAD)")
    for m in sorted(mols, key=lambda x: -rate[x])[:4]:
        z = (rate[m] - med) / (1.4826 * mad) if mad else 0
        print(f"  {m:8s} {rate[m]:.4f} h/atom  z={z:6.1f}  MLIP={core[m]['mlip_sp']:6.2f}  "
              f"参考={(core[m]['ref_sp'] or 0):5.2f}")

    # ---- §3 估计量对比
    print(f"\n{'=' * 96}\n§3 估计量对比（留一预测，目标 = A 场景成本）\n{'=' * 96}")
    cols_list = {
        "M0 n_atoms（旧）": ["n_atoms"],
        "M1 n_atoms + ΣZ": ["n_atoms", "zsum"],
        "M2 ΣZ": ["zsum"],
        "M3 n_atoms + 键数": ["n_atoms", "n_bonds"],
        "M4 n_atoms + 键数 + ΣZ": ["n_atoms", "n_bonds", "zsum"],
        "M5 + 碘计数": ["n_atoms", "zsum", "n_I"],
    }
    keep = [m for m in mols if m != "YUPCIV"]       # 拟合时剔除作业异常点
    res_store = {}
    print(f"{'估计量':24s}{'中位误差':>9}{'p90':>8}{'最大':>8}{'YUPCIV 预测':>12}{'倍数':>7}")
    for name, cols in cols_list.items():
        p_sub, r_sub = loo(keep, F, act, cols)
        coef = fit_loglin(design(keep, F, cols), y_arr(keep, act))
        p_yu = pred_loglin(coef, design(["YUPCIV"], F, cols))[0]
        ae = np.abs(np.exp(r_sub) - 1)
        res_store[name] = (coef, cols, p_sub, r_sub)
        print(f"{name:24s}{np.median(ae):9.1%}{np.percentile(ae, 90):8.1%}{ae.max():8.1%}"
              f"{p_yu:12.2f}{act['YUPCIV'] / p_yu:6.1f}×")
    # 旧估计量
    old_err = np.array([abs(old[m] / act[m] - 1) for m in keep])
    print(f"{'旧 cost_estimate.csv':24s}{np.median(old_err):9.1%}"
          f"{np.percentile(old_err, 90):8.1%}{old_err.max():8.1%}"
          f"{old['YUPCIV']:12.2f}{act['YUPCIV'] / old['YUPCIV']:6.1f}×")

    # ---- §4 保守化
    name = "M4 n_atoms + 键数 + ΣZ"
    coef, cols, p_sub, r_sub = res_store[name]
    # 用留一残差的 p90 定 κ（保守 = 宁可估高，避免装篮超支）
    kap = float(np.exp(np.percentile(r_sub, 90)))
    print(f"\n{'=' * 96}\n§4 保守系数（基于 {name}）\n{'=' * 96}")
    print(f"留一对数残差 p90 → κ = exp(q90) = {kap:.3f}"
          f"｜p50 = {np.exp(np.median(r_sub)):.3f}")
    cons = {m: pred_loglin(coef, design([m], F, cols))[0] * kap for m in mols}
    gap = {m: cons[m] / act[m] for m in mols}
    print(f"保守成本/实际成本：中位 {np.median(list(gap.values())):.2f}"
          f"［{min(gap.values()):.2f}–{max(gap.values()):.2f}］")
    over = [m for m in mols if cons[m] < act[m]]
    print(f"保守成本仍低于实际的分子：{len(over)} 个 → {sorted(over)}")

    # ---- §5 装篮：四套成本口径 × 四档预算
    print(f"\n{'=' * 96}\n§5 装篮：成本口径 × 预算（est 选、actual 结算；候选池 = {len(pickable)} 个可评分子）\n{'=' * 96}")
    ns = {m: int(labels[m]["n_severe"]) > 0 for m in pickable}
    na = {m: int(labels[m]["label_any"]) > 0 for m in pickable}
    point = {m: pred_loglin(coef, design([m], F, cols))[0] for m in mols}
    # 排序统一用「至少一条严重」的密度（分子级目标下的正确排序）
    bases = (("旧估计", old), ("新点估计", point), (f"新×κ={kap:.2f}", cons), ("实际（上界）", act))
    for B in (20, 22, 24, 30):
        print(f"\n-- 预算 {B} 核时 --")
        print(f"{'成本口径':16s}{'选中':>4}{'实花':>8}{'超支':>8}{'H':>4}{'A':>4}  名单")
        for tag, csel in bases:
            score = {m: (1.0 if ns[m] else 0.0) / csel[m] for m in pickable}
            pick, sp = pack(score, B, csel, act)
            H = sum(1 for m in pick if ns[m])
            A = sum(1 for m in pick if na[m])
            print(f"{tag:16s}{len(pick):4d}{sp:8.1f}{sp - B:+8.1f}{H:4d}{A:4d}  {' '.join(pick)}")

    # ---- §6 安全边际与可达性
    H4 = ["TISHEI", "MAPHAN", "HUFKOI", "JOBCIM"]
    need = sum(act[m] for m in H4)
    kap_max = 20.0 / need
    print(f"\n{'=' * 96}\n§6 安全边际 vs 20 核时：两者数学互斥\n{'=' * 96}")
    print(f"  达标所需四分子（TISHEI/MAPHAN/HUFKOI/JOBCIM）实际合计 = {need:.2f}")
    print(f"  装进 20 核时所能容忍的最大保守系数 κ_max = 20/{need:.2f} = {kap_max:.3f}")
    print(f"  不超支所需的安全边际 κ（留一残差 p90）      = {kap:.3f}")
    print(f"  → κ = {kap:.3f} > κ_max = {kap_max:.3f}："
          f"{'冲突，20 核时下不可能既保守又不超支' if kap > kap_max else '相容'}")
    print(f"  等价说法：估计量 p90 相对误差必须降到 {(kap_max - 1):.0%} 以内，"
          f"当前是 {np.percentile(np.abs(np.exp(r_sub) - 1), 90):.0%}")

    # ---- §7 bootstrap 超支率
    if args.boot:
        for tag, pool in (("全 26 分子", pickable), ("剔除 YUPCIV", [m for m in pickable if m != "YUPCIV"])):
            rng = np.random.default_rng(0)
            rows = []
            for _ in range(args.boot):
                idx = rng.integers(0, len(pool), len(pool))
                sub = [pool[i] for i in sorted(set(idx))]
                if len(sub) < 8:
                    continue
                score = {m: (1.0 if ns[m] else 0.0) / cons[m] for m in sub}
                pick, sp = pack(score, 20, {m: cons[m] for m in sub}, act)
                rows.append((sp, sum(1 for m in pick if ns[m]), "YUPCIV" in pick))
            sp = np.array([r[0] for r in rows])
            H = np.array([r[1] for r in rows])
            yu = np.mean([r[2] for r in rows])
            print(f"\n§7 bootstrap {tag}（{len(rows)} 次）：实花 中位 {np.median(sp):.1f}"
                  f"｜p90 {np.percentile(sp, 90):.1f}｜超预算 {np.mean(sp > 20):.1%}"
                  f"｜H 中位 {np.median(H):.0f}｜H≥4 {np.mean(H >= 4):.1%}"
                  f"｜YUPCIV 入选 {yu:.1%}")

    # ---- 落盘
    p = os.path.join(OUT, "cost_rebuild.csv")
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mol_id", "n_atoms", "zsum", "n_bonds", "mlip", "qtaim", "ref",
                    "cost_A_actual", "cost_B_actual", "cost_old_est", "cost_new_est",
                    "kappa", "cost_cons"])
        for m in mols:
            pe = pred_loglin(coef, design([m], F, cols))[0]
            w.writerow([m, nat[m], F[m]["zsum"], F[m]["n_bonds"],
                        round(core[m]["mlip_sp"] or 0, 3), round(core[m]["qtaim"], 3),
                        round(core[m]["ref_sp"] or 0, 3), round(act[m], 3), round(full[m], 3),
                        old[m], round(pe, 3), round(kap, 4), round(cons[m], 3)])
    print(f"\n写出 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
