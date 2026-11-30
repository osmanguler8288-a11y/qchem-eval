#!/usr/bin/env python3
"""P0-A：几何变化信息的「有用性」与「可得性」审计。

## 一句话

v0.10 发现 `|dr|` 的 AP 是现用模型的 3–4 倍（0.762 vs 0.209–0.231）。
但 `dr = r_mlip − r_ref` 里的 `r_ref` 是 **DFT 参照几何**。
如果实际预测时拿不到 `r_ref`，那这个 3–4 倍提升就不可部署 —— 必须先查清。

## `dr` 到底是什么（已核实事）

    gauss/TISHEI.xyz        头行 = "TISHEI tmQM+ High geometry"   ← DFT 参照
    run_relax.sh            eqv2_relax.py TISHEI.xyz --outdir geom_eqv2
    geom_eqv2/TISHEI.eqv2.xyz                                     ← MLIP 弛豫后

⇒ `dr` 严格等于「**从 DFT 几何出发**做 MLIP 弛豫，这根键被拉/压了多少」。
  它不是「从任意初始结构出发的变化量」，它是一个**有特定起点的位移**。
  换起点，`dr` 会不会还是同一个数？这是本脚本第 5 节要问的（本地只有 1 个分子能问）。

## 把 `dr` 拆成两半

    dr = dev_mlip − dev_ref
    dev_mlip = r_mlip − typ      ← 预测时**可得**（有键长先验表就行）
    dev_ref  = r_ref  − typ      ← 预测时**不可得**（要 DFT 几何）

于是「|dr| 为什么强」有两种完全不同的解释：

  (A) 信号在 MLIP 一侧 —— MLIP 把某根键拉得离谱，`|dev_mlip|` 就能测到。
      → 没有泄漏问题，`|dev_mlip|` 是可部署的替代品。
  (B) 信号在参照一侧 —— DFT 几何本身就特殊，`dr` 只是把这件事借了过来。
      → 泄漏成立，`|dr|` 不可部署，整条数值轨要重估。

本脚本把 (A)/(B) 的比例算出来，而不是靠猜。

## 一个必须先说清的口径问题

`typ`（元素对的「典型键长」）有两种取法，泄漏程度完全不同：

  · `typ_cov = RCOV_i + RCOV_j`（共价半径和）
    纯周期表常数，零数据。**最保守、绝对无泄漏**。
  · `typ_lib` = 同一元素对在**其它分子**上的 `r_ref` 中位数（留一分子）
    是「键长查表」，不含任何标签信息，但含其它分子的 DFT 几何。
    现实中你确实可以查 CCDC/tmQM+ 得一张表，所以也算可得 —— 但要把这一点写明。

两个都算，看结论是否依赖取法。

用法：
    python feature_leak_audit.py
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_eval as be
import miss_audit as ma
import ml_baseline as mb
import two_track as tt

OUT = os.path.join(HERE, "eval_out_v2")
THR = 0.20

# 与 audit_graph.py 同一张表，不要再抄一份别的数
RCOV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
        "P": 1.07, "S": 1.05, "Cl": 1.02, "Ti": 1.60, "I": 1.39}


def split_bond(bond):
    """'Ti1-Cl2' -> ('Ti', 'Cl')。元素名可能两位（Cl），所以按数字切。"""
    a, b = bond.split("-")
    return "".join(ch for ch in a if ch.isalpha()), "".join(ch for ch in b if ch.isalpha())


def typ_cov(elem_pair):
    ra, rb = elem_pair.split("-")
    if ra in RCOV and rb in RCOV:
        return RCOV[ra] + RCOV[rb]
    return float("nan")


def logo_median(units, vals):
    """留一分子中位数：算分子 m 时，只用其它分子的值。返回与 units 等长的数组。

    为什么不用全量中位数：全量会把这个分子自己的 r_ref 混进去，虽然只是一个
    中位数、泄漏量极小，但既然能避免就别留把柄。
    """
    vals = np.asarray(vals, float)
    tot = defaultdict(list)
    per_mol = defaultdict(lambda: defaultdict(list))
    for u, v in zip(units, vals):
        if not np.isfinite(v):
            continue
        tot[u["elem_pair"]].append(v)
        per_mol[u["mol_id"]][u["elem_pair"]].append(v)

    out = np.full(len(units), np.nan)
    for i, u in enumerate(units):
        ep = u["elem_pair"]
        pool = list(tot[ep])
        mine = per_mol[u["mol_id"]][ep]
        if mine and len(pool) > len(mine):
            # 多重集差：去掉本分子的那几份
            rem = list(pool)
            for v in mine:
                try:
                    rem.remove(v)
                except ValueError:
                    pass
            pool = rem
        if pool:
            out[i] = float(np.median(pool))
    return out


def main(argv):
    up = os.path.join(OUT, "units.csv")
    units, rows, score_model, all_cost, cost_map, _med = ma.prepare(
        up, os.path.join(OUT, "audit_topo.csv"),
        os.path.join(HERE, "eqv2_stats", "atomforce.json"),
        os.path.join(OUT, "core_h.json"),
        verdict_path=os.path.join(OUT, "label_verdict.csv"), quiet=True)

    n = len(units)
    # ma.prepare 只把 r_mlip 放进了 units，dr 与 r_ref 要自己从 csv 补。
    # 按 (run_id, bond) 索引，因为 units 已经剔掉了一部分行，不能按位置对齐。
    drmap, refmap = {}, {}
    with open(up, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["run_id"], r["bond"])
            if r["dr_A"]:
                drmap[key] = float(r["dr_A"])
            if r["r_ref_A"]:
                refmap[key] = float(r["r_ref_A"])
    dr = np.array([drmap.get((u["run_id"], u["bond"]), np.nan) for u in units])

    r_ml = np.array([u["r_mlip"] if u["r_mlip"] == u["r_mlip"] else np.nan for u in units])
    r_rf = np.array([refmap.get((u["run_id"], u["bond"]), np.nan) for u in units])
    groups = np.array([u["mol_id"] for u in units])
    y = np.array([1 if u["bad"] else 0 for u in units])

    # ---------------- 0. 先确认 dr 与 r_mlip − r_ref 一致 ----------------
    chk = r_ml - r_rf
    ok = np.isfinite(chk) & np.isfinite(dr)
    print("=" * 78)
    print("0. 口径核对：units.csv 的 dr_A 是否就是 r_mlip − r_ref")
    print("=" * 78)
    if ok.any():
        print(f"  最大差 {np.max(np.abs(chk[ok] - dr[ok])):.2e} Å（{ok.sum()} 条）")
    else:
        print("  无可用行")

    # ---------------- 1. 起点确认 ----------------
    print()
    print("=" * 78)
    print("1. dr 的起点是什么：MLIP 从哪个几何出发")
    print("=" * 78)
    gz = os.path.join(HERE, "gauss", "TISHEI.xyz")
    if os.path.exists(gz):
        with open(gz, encoding="utf-8") as f:
            print(f"  gauss/TISHEI.xyz 头行：{f.readline().strip()!r}")
    print("  run_relax.sh → eqv2_relax.py TISHEI.xyz --outdir geom_eqv2")
    print("  ⇒ 起点 = tmQM+ 的 DFT 几何，不是模板、不是 SMILES 生成的三维结构。")
    print("  ⇒ dr 是「以 DFT 几何为起点的弛豫位移」，换起点是否同一个数，见第 5 节。")

    # ---------------- 2. 可得性表 ----------------
    print()
    print("=" * 78)
    print("2. 可得性审计：预测一个新供体时，每个量拿不拿得到")
    print("=" * 78)
    avail = [
        ("r_mlip", "MLIP 弛豫后的键长", "可得", "只需跑一次 MLIP 弛豫"),
        ("typ_cov", "共价半径和", "可得", "周期表常数，零数据"),
        ("typ_lib", "同元素对键长中位数", "基本可得",
         "查 CCDC/tmQM+ 得表；不含标签，但含其它分子 DFT 几何"),
        ("dev_mlip", "r_mlip − typ", "可得", "上面两项相减"),
        ("f0shear", "起始几何残余力（剪切）", "可得",
         "MLIP 在你手上那个几何上算一次力即可"),
        ("r_ref", "DFT 参照键长", "不可得", "要 DFT 优化 —— 正是想省掉的那一步"),
        ("dev_ref", "r_ref − typ", "不可得", "同上"),
        ("dr", "r_mlip − r_ref", "不可得", "同上"),
        ("|dr|", "位移绝对值", "不可得", "同上"),
        ("len = dr/r_ref", "相对位移", "不可得", "同上"),
    ]
    print(f"  {'量':<16}{'含义':<26}{'可得性':<9}理由")
    for k, mean, ok_, why in avail:
        mark = {"可得": "✓", "基本可得": "~", "不可得": "×"}[ok_]
        print(f"  {mark} {k:<15}{mean:<26}{ok_:<9}{why}")

    # ---------------- 3. 拆两半 ----------------
    print()
    print("=" * 78)
    print("3. 拆两半：dr = dev_mlip − dev_ref，信号在哪一侧")
    print("=" * 78)
    typ_lib = logo_median(units, r_rf)
    typ_cv = np.array([typ_cov(u["elem_pair"]) for u in units], float)

    dv_ml_lib = r_ml - typ_lib
    dv_rf_lib = r_rf - typ_lib
    dv_ml_cv = r_ml - typ_cv
    dv_rf_cv = r_rf - typ_cv

    m = np.isfinite(dr) & np.isfinite(dv_ml_lib) & np.isfinite(dv_rf_lib)
    print(f"  可用行 {m.sum()}/{n}")
    print(f"\n  幅度（Å，标准差）：")
    print(f"    std(dr)        {np.nanstd(dr[m]):.4f}")
    print(f"    std(dev_mlip)  {np.nanstd(dv_ml_lib[m]):.4f}   （typ=查表）")
    print(f"    std(dev_ref)   {np.nanstd(dv_rf_lib[m]):.4f}   （typ=查表）")
    print(f"    std(dev_mlip)  {np.nanstd(dv_ml_cv[m]):.4f}   （typ=共价半径）")
    print(f"    std(dev_ref)   {np.nanstd(dv_rf_cv[m]):.4f}   （typ=共价半径）")
    print(f"    相关 ρ(dev_mlip, dev_ref) = "
          f"{np.corrcoef(dv_ml_lib[m], dv_rf_lib[m])[0,1]:+.3f}")
    print("\n  读法：若 std(dev_ref) ≪ std(dev_mlip)，说明参照几何基本「正常」，")
    print("        dr 的信号本来就长在 MLIP 一侧 —— 那就没有泄漏问题。")

    # 归因：坏键上，异常偏在 MLIP 侧还是参照侧
    bad = (y == 1) & m
    if bad.any():
        a = np.abs(dv_ml_lib[bad])
        b = np.abs(dv_rf_lib[bad])
        print(f"\n  41 根坏键（{bad.sum()} 条）逐条归因：")
        print(f"    |dev_mlip| > |dev_ref| 的占 {(a > b).mean():.1%}")
        print(f"    |dev_mlip| < |dev_ref| 的占 {(a < b).mean():.1%}")
        ratio = b / np.maximum(a, 1e-6)
        print(f"    |dev_ref|/|dev_mlip| 中位数 {np.median(ratio):.3f}")
        print(f"    两侧同号（MLIP 和 DFT 偏同一方向）{(dv_ml_lib[bad]*dv_rf_lib[bad] > 0).mean():.1%}")
    good = (y == 0) & m
    if good.any():
        a = np.abs(dv_ml_lib[good])
        b = np.abs(dv_rf_lib[good])
        print(f"  正常键（{good.sum()} 条）同一口径：|dev_mlip| > |dev_ref| "
              f"占 {(a > b).mean():.1%}")

    # ---------------- 4. 单变量与可部署模型 ----------------
    print()
    print("=" * 78)
    print("4. AP：不可得的 |dr| 对 可得的替代品")
    print("=" * 78)

    def ap(name, sc, note=""):
        v = np.asarray(sc, float)
        keep = np.isfinite(v)
        a = be.ap_score(v[keep], y[keep])
        base = y[keep].mean()
        print(f"  {name:<34}{a:>7.3f}{a / base:>8.1f}×   {note}")
        return a

    print(f"  （AP 随机基线 = 正例率 {y.mean():.3f}）\n")
    ap("|dr|                不可得", np.abs(dr), "v0.10 的头号数字")
    ap("dr（有符号）          不可得", dr)
    ap("|dev_mlip|  typ=查表  可得", np.abs(dv_ml_lib))
    ap("|dev_mlip|  typ=共价半径 可得", np.abs(dv_ml_cv))
    ap("|dev_ref|           不可得", np.abs(dv_rf_lib), "单独看参照侧能测到什么")
    ap("r_mlip（现用）       可得", r_ml)
    ap("现用模型 r+f0shear   可得?", score_model)

    # ---------------- 4b. 部署阶梯 ----------------
    print()
    print("=" * 78)
    print("4b. 阶梯：从「全免费」到「全泄漏」，每一级的 AP")
    print("=" * 78)
    print("  f0shear 的来源必须点明：eqv2_atomforce.py 把 **DFT 几何**喂给 EqV2，")
    print("  取每个原子受的力。所以它和 dr 一样依赖 r_ref —— 现用模型有一半是这路子。")
    print("  代价：f0 只花一次 MLIP 单点（秒级），dr 要两次弛豫，但两者都缺同一样东西。\n")

    af = mb.load_atomforce(os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    frows, _ = mb._bond_forces(units, af)
    fsh = np.array([f[3] for f in frows], float)
    rel_len = np.array(mb._rel_len(units), float)

    ladder = [
        ("A1 r_mlip", [r_ml], "免费"),
        ("A2 r + rel_len", [r_ml, rel_len], "免费"),
        ("A3 r + rel_len + |dev_mlip|", [r_ml, rel_len, np.abs(dv_ml_lib)], "免费"),
        ("B1 r + f0shear（现用）", [r_ml, fsh], "f0 要 DFT 起点"),
        ("B2 r + f0shear + |dr|", [r_ml, fsh, np.abs(dr)], "要 DFT 起点"),
        ("C1 |dr| 单变量", [np.abs(dr)], "要 DFT 起点"),
        ("C2 dr + |dr|", [dr, np.abs(dr)], "要 DFT 起点"),
    ]
    scores_dep = {}
    print(f"  {'特征集':<28}{'AP':>7}{'×随机':>7}  区间              成本")
    for name, cols, cost in ladder:
        X = np.column_stack(cols)
        good_rows = np.isfinite(X).all(1)
        Xg, yg, gg = X[good_rows], y[good_rows], groups[good_rows]
        s = np.full(n, np.nan)
        s[good_rows] = tt.logo_scores(Xg, yg, gg)
        scores_dep[name] = s
        a = be.ap_score(s[good_rows], yg)
        lo, hi = tt.jackknife(Xg, yg, gg)
        print(f"  {name:<28}{a:>7.3f}{a / yg.mean():>7.1f}×  [{lo:.3f}, {hi:.3f}]  {cost}")

    # 同一批数字在「数值轨」上重算一遍 —— v0.10 的 3–4× 只在这个子集上成立
    print("\n  同一批特征，只在数值轨子集上（paired 且 rel_dev 非空，38 正例）：")
    nsel = np.array([u["status"] == "paired" and u["rel_dev"] is not None
                     for u in units])
    ynum = np.array([1 if (u["rel_dev"] is not None
                           and abs(u["rel_dev"]) >= THR) else 0 for u in units])
    print(f"  {'特征集':<28}{'AP':>7}{'×随机':>7}")
    for name, cols in [("r_mlip", [r_ml]), ("r + f0shear（现用）", [r_ml, fsh]),
                       ("|dr|", [np.abs(dr)]), ("dr + |dr|", [dr, np.abs(dr)])]:
        X = np.column_stack(cols)[nsel]
        s = tt.logo_scores(X, ynum[nsel], groups[nsel])
        a = be.ap_score(s, ynum[nsel])
        print(f"  {name:<28}{a:>7.3f}{a / ynum[nsel].mean():>7.1f}×")
    print("  读法：|dr| 在数值轨上是现用模型的 3 倍多，但在两轨合并的 41 根坏键上")
    print("        只有 1.3 倍 —— **v0.10 的 3–4× 是子集口径，不能当成全局增益报**。")

    # ---------------- 5. 稳定性：换一个弛豫终点，dr 还是同一个数吗 ----------------
    print()
    print("=" * 78)
    print("5. 稳定性：同一出发点、两种 max_neighbors，dr 是否还是同一个数")
    print("=" * 78)
    print("  为什么只能问这个：本地没有「换起点」的第二次弛豫（EqV2 在服务器上）。")
    print("  mn20 与 mn100 至少换了一个弛豫终点（ΔE=2.32 eV），是能拿到的最强对照。")
    by_run = defaultdict(dict)
    for u, d in zip(units, dr):
        by_run[u["run_id"]][u["bond"]] = d
    a20 = by_run.get("TISHEI/mn20", {})
    a100 = by_run.get("TISHEI/mn100", {})
    common = sorted(set(a20) & set(a100))
    if len(common) >= 5:
        v20 = np.array([a20[b] for b in common])
        v100 = np.array([a100[b] for b in common])
        okk = np.isfinite(v20) & np.isfinite(v100)
        v20, v100 = v20[okk], v100[okk]
        print(f"  共同键 {len(v20)} 条")
        print(f"  ρ(dr_mn20, dr_mn100) = {np.corrcoef(v20, v100)[0,1]:+.3f}")
        print(f"  符号一致率 {(np.sign(v20) == np.sign(v100)).mean():.1%}")
        print(f"  |dr| 相关 ρ = {np.corrcoef(np.abs(v20), np.abs(v100))[0,1]:+.3f}")
        k = max(1, len(v20) // 5)
        t20 = set(np.argsort(-np.abs(v20))[:k])
        t100 = set(np.argsort(-np.abs(v100))[:k])
        print(f"  top-{k} 重叠 {len(t20 & t100)}/{k}")
    else:
        print(f"  ⚠ 共同键只有 {len(common)} 条，无法做稳定性对照。")

    # ---------------- 6. 预算口径 ----------------
    print()
    print("=" * 78)
    print("6. 换算到预算：可部署替代品能不能保住 |dr| 的优势")
    print("=" * 78)
    mol_idx = be.mol_index([u["run_id"] for u in units])
    keys = np.where(np.isfinite(r_ml), r_ml, 3.0)
    cand = [("现用 r+f0shear", score_model),
            ("免费 r+rel_len", scores_dep["A2 r + rel_len"]),
            ("免费+dev", scores_dep["A3 r + rel_len + |dev_mlip|"]),
            ("|dr|（不可得）", np.abs(dr))]
    print(f"  {'预算/核时':>10}" + "".join(f"{nm:>22s}" for nm, _ in cand))
    for b in (40.0, 100.0, 200.0):
        line = f"  {b:>10.0f}"
        first = True
        for _nm, s in cand:
            ss = np.where(np.isfinite(s), s, -1e9)
            k, caught, tot, _p, _sp = be.evaluate_coreh(
                y, mol_idx, ss, b, cost_map, keys)
            if first:
                line = f"  {b:>7.0f}({k:>2d}个)"
                first = False
            line += f"{caught / tot * 100:>21.1f}%"
        print(line)
    print("  括号里是这一档实际能复核的分子数（全库 26 个）。40 核时只够 7 个分子，")
    print("  29.3% 与 14.6% 的差是 12 根 vs 6 根坏键 —— 差 2 根就会翻，别当稳定差异。")
    print(f"\n  集合总成本 {all_cost:.1f} 核时")

    # ---------------- 7. 结论 ----------------
    print()
    print("=" * 78)
    print("7. 结论（脚本自动给出，人再判断）")
    print("=" * 78)
    a_dr = be.ap_score(np.abs(dr)[np.isfinite(dr)], y[np.isfinite(dr)])
    a_free = be.ap_score(scores_dep["A2 r + rel_len"], y)
    a_mod = be.ap_score(score_model, y)
    print(f"  |dr|（不可得）{a_dr:.3f} ｜ 免费 r+rel_len {a_free:.3f} ｜ "
          f"现用 r+f0shear {a_mod:.3f}")
    print()
    print("  (a) 有用吗：有用，但没 v0.10 说的那么有用 —— 3–4× 只在数值轨子集上成立，")
    print("      两轨合并的 41 根坏键上只有 1.3×。见 4b。")
    print("  (b) 拿得到吗：拿不到。|dr| 要 DFT 参照几何；现用模型的 f0shear 也用它做起点。")
    print(f"      真正白拿的特征集（r+rel_len）{a_free:.3f}，与现用 {a_mod:.3f} 的")
    print("      折刀区间大幅重叠 —— 「谁更好」目前分不出来。")
    print("  (c) 唯一能定论的办法：换一个起点再弛豫一次，看 |dr_deploy| 还是不是 |dr|。")
    print("      脚本 perturb_start.py / perturb_cmp.py，成本约 1.5 GPU 小时、零 DFT。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
