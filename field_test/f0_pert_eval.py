#!/usr/bin/env python3
"""`f0shear` 能不能部署：把起始几何从 DFT 换成自建起点，AP 掉多少。

## 为什么单独测这一个

v0.14 证明了 `dr` 不可部署 —— 它在分子内做 `r_mlip − r_dft` 的差，
而 `r_dft` 部署时不存在，所以这个差物理上就构造不出来。

`f0_shear_rel` 看着像同一类问题（v0.11 的泄漏审计里把它和 `dr` 并列，
标成「要 DFT 起点」），其实不是：

    dr   = r_mlip − r_dft       需要**两份**几何做差，缺一不可
    f0   = EqV2(你喂进去的那份)  只需要**一份**几何

所以 `f0` 在原理上是可部署的 —— 部署时你把自建起点喂进去就行。
问题换成了：**换成自建起点之后，这个信号的判别力还剩多少？**

这和 v0.14 验 `dr_deploy` 是同一个实验设计，只是换了个量。

## 数据

  eqv2_stats/atomforce.json   起始几何 = DFT 几何   （现用的，条件不成立）
  eqv2_stats/af_pert.json     起始几何 = 扰动起点   （146 个：29 分子 × 5 档 σ）

两者都用 `ml_baseline.load_atomforce` 读，再用同一个 `_bond_forces` 聚合成
bond 级特征。**聚合逻辑一个字没改**，改的只有喂进去的几何。

用法：
    python f0_pert_eval.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_eval as be
import miss_audit as ma
import ml_baseline as mb
import two_track as tt

OUT = os.path.join(HERE, "eval_out_v2")
AF_DIR = os.path.join(HERE, "eqv2_stats")

# `_bond_forces` 的列序：0 f0_max_rel, 1 f0_mean_rel, 2 f0_stretch_rel,
# 3 f0_shear_rel（现用特征）, 4 f1_max_rel（残余力，预期无效）
COL_SHEAR = 3
COL_MAX = 0
COL_STRETCH = 2


def score_col(units, af, col, r):
    """把某一份力数据聚合成 bond 级，取第 col 列，与键长一起过 LOGO 评分。"""
    frows, _ = mb._bond_forces(units, af)
    F = np.asarray(frows, float)          # 返回的是 list of list
    X = np.column_stack([r, F[:, col]])
    return F[:, col], X


def main(argv):
    units, _ = ma.load_all(
        os.path.join(OUT, "units.csv"), os.path.join(OUT, "audit_topo.csv"),
        os.path.join(OUT, "label_verdict.csv"))
    y = np.array([1 if u["bad"] else 0 for u in units])
    gm = np.array([u["mol_id"] for u in units])
    r = np.array([u["r_mlip"] for u in units])
    base = float(y.mean())
    print(f"单元 {len(units)}｜坏键 {int(y.sum())}｜随机基线 {base:.3f}")
    print("评分一律是 LOGO（留一分子），特征 [r, f0_*]，与 budget_tracks 的 B1 同构\n")

    # ---- 基线：DFT 起点（现用，但条件不成立）
    af_dft = mb.load_atomforce(os.path.join(AF_DIR, "atomforce.json"))
    fsh_dft, X_dft = score_col(units, af_dft, COL_SHEAR, r)
    s_dft = tt.logo_scores(X_dft, y, gm)
    ap_dft = be.ap_score(s_dft, y)

    # 纯键长参照（不要力）
    ap_r = be.ap_score(tt.logo_scores(r.reshape(-1, 1), y, gm), y)

    print(f"{'起始几何':<22}{'run':>5}{'单元':>6}{'AP(r+f0shear)':>15}{'×基线':>8}")
    print(f"{'（仅键长 r，参照）':<22}{'':>5}{len(units):>6}{ap_r:>15.3f}{ap_r/base:>7.1f}×")
    print(f"{'DFT（现用，条件不成立）':<22}{len(af_dft):>5}{len(units):>6}"
          f"{ap_dft:>15.3f}{ap_dft/base:>7.1f}×")

    # ---- 扰动起点：按 σ 逐档
    af_pert = mb.load_atomforce(os.path.join(AF_DIR, "af_pert.json"))
    tags = sorted({k.split(".")[-1] for k in af_pert if k.count(".") == 1})
    rows = []
    for tag in tags:
        # 把 af 的键从 `MOL.p020` 换成 units 的 run_id，才喂得进 _bond_forces
        sub = {}
        for u in units:
            k = f"{u['mol_id']}.{tag}"
            if k in af_pert:
                sub[u["run_id"]] = af_pert[k]
        if len(sub) < 5:
            print(f"  σ={tag}: 只匹配到 {len(sub)} 个 run，跳过")
            continue
        fsh, X = score_col(units, sub, COL_SHEAR, r)
        s = tt.logo_scores(X, y, gm)
        ap = be.ap_score(s, y)
        # 同一份力数据下，f0shear 的排序与 DFT 起点那份还一致吗
        m = np.isfinite(fsh) & np.isfinite(fsh_dft)
        rho = float(np.corrcoef(np.argsort(np.argsort(fsh[m])),
                                np.argsort(np.argsort(fsh_dft[m])))[0, 1])
        # 覆盖要报**单元数**（356），sub 的键数只是 run 数（27）。
        # 这两个口径混在一列里，会让人以为每个 σ 只覆盖了 27 根键。
        n_cov = int(np.isfinite(fsh).sum())
        rows.append((tag, len(sub), ap, rho))
        print(f"{'自建起点 ' + tag:<22}{len(sub):>5}{n_cov:>6}{ap:>15.3f}{ap/base:>7.1f}×"
              f"   ρ(f0, f0_DFT) {rho:+.3f}")

    print("\n怎么读：")
    print("  · 自建起点那几行若接近 DFT 那一行 → f0shear 可部署，B1 能留")
    print("  · 若掉到『仅键长』那一行以下 → f0shear 帮倒忙，B1 该删，只走 A2")
    print("  · ρ 一路往下 → 力的值随起点变，但**排序**若还稳，特征仍可用")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
