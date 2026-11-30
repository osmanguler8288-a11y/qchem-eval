#!/usr/bin/env python3
"""验证 tmQM+ 的数组对齐关系与填充值痕迹。

关键问题：
  1. atom 特征数组长度是否等于 n_atoms
  2. bond 特征数组长度是否等于 bond_indices_qtaim 的长度
  3. 有没有 impute 填充的痕迹（常数、-1、全零）
  4. corrected_E 与 tzvp_electronic_energy 是什么关系
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd


def main(argv: list[str]) -> int:
    with open(argv[1], "rb") as f:
        df = pickle.load(f)

    print("=== 1. 数组长度对齐检查（前 8 行）===")
    print(f"{'ids':<10} {'n_atoms':>7} {'len(atom feat)':>15} {'n_bonds':>8} "
          f"{'len(bond feat)':>15} {'shape ok'}")
    for i in range(min(8, len(df))):
        r = df.iloc[i]
        af = np.asarray(r["extra_feat_atom_lap_e_density"])
        bf = r["extra_feat_bond_lap_e_density"]
        bi = r["extra_feat_bond_indices_qtaim"]
        bf_inner = bf[0] if (isinstance(bf, list) and len(bf) == 1) else bf
        bi_inner = bi[0] if (isinstance(bi, list) and len(bi) == 1
                            and isinstance(bi[0], list)) else bi
        ok = (af.shape[-1] == r["n_atoms"] if af.size else False)
        print(f"{r['ids']:<10} {r['n_atoms']:>7} {str(af.shape):>15} "
              f"{len(bi_inner):>8} {str(np.asarray(bf_inner).shape):>15} {ok}")

    print("\n=== 2. 全表统计：atom/bond 长度是否恒等于原子数/键数 ===")
    bad_a = bad_b = 0
    for i in range(len(df)):
        r = df.iloc[i]
        af = np.asarray(r["extra_feat_atom_lap_e_density"]).ravel()
        if af.shape[0] != r["n_atoms"]:
            bad_a += 1
        bf = r["extra_feat_bond_lap_e_density"]
        bf = bf[0] if (isinstance(bf, list) and len(bf) == 1) else bf
        bi = r["extra_feat_bond_indices_qtaim"]
        bi = bi[0] if (isinstance(bi, list) and len(bi) == 1
                       and isinstance(bi[0], list)) else bi
        if np.asarray(bf).ravel().shape[0] != len(bi):
            bad_b += 1
    print(f"  atom 长度不匹配行数: {bad_a} / {len(df)}")
    print(f"  bond 长度不匹配行数: {bad_b} / {len(df)}")

    print("\n=== 3. 填充值痕迹：原子级各列最常见值占比 ===")
    print(f"{'column':<40} {'top value':>14} {'share':>8}  {'n_zero':>8} {'n_neg1':>7}")
    for c in [c for c in df.columns if c.startswith("extra_feat_atom_")]:
        vals = []
        for v in df[c].head(300):
            vals.append(np.asarray(v, dtype=float).ravel())
        flat = np.concatenate(vals)
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            continue
        uniq, cnt = np.unique(np.round(flat, 8), return_counts=True)
        top = uniq[cnt.argmax()]
        share = cnt.max() / flat.size
        nz = int((flat == 0).sum())
        nm1 = int((np.abs(flat + 1.0) < 1e-6).sum())
        flag = "  <-- 可疑" if share > 0.2 else ""
        print(f"{c:<40} {top:>14.6g} {100*share:>7.1f}% {nz:>8} {nm1:>7}{flag}")

    print("\n=== 4. eta 分布（核临界点应无意义，看是否被填成常数）===")
    vals = []
    for v in df["extra_feat_atom_eta"].head(300):
        vals.append(np.asarray(v, dtype=float).ravel())
    flat = np.concatenate(vals)
    u, c = np.unique(np.round(flat, 5), return_counts=True)
    order = np.argsort(-c)[:8]
    for k in order:
        print(f"  value={u[k]:>10.5g}  count={c[k]:>7}  ({100*c[k]/flat.size:.1f}%)")

    print("\n=== 5. corrected_E 与能量列的关系 ===")
    for c in ["corrected_E", "tzvp_electronic_energy", "electronic_energy_delta",
              "enthalpy_energy", "gibbs_energy"]:
        s = df[c]
        print(f"  {c:<28} min={s.min():>14.6g} max={s.max():>14.6g} "
              f"mean={s.mean():>14.6g}")
    print(f"\n  前5行 corrected_E - tzvp_electronic_energy:")
    d = df["corrected_E"] - df["tzvp_electronic_energy"]
    print(f"    min={d.min():.6g} max={d.max():.6g} mean={d.mean():.6g}")

    print("\n=== 6. bonds_original / bonds / bond_indices_qtaim 三者关系（前 3 行）===")
    for i in range(3):
        r = df.iloc[i]
        b = r["bonds"]
        bi = r["extra_feat_bond_indices_qtaim"]
        bi = bi[0] if (isinstance(bi, list) and len(bi) == 1
                       and isinstance(bi[0], list)) else bi
        bo = r["bonds_original"]
        print(f"  {r['ids']}: bonds={len(b)}  qtaim_pairs={len(bi)}  "
              f"bonds_original={len(bo) if hasattr(bo,'__len__') else bo}")
        print(f"    qtaim 前3对: {list(bi[:3])}")
        print(f"    bonds 前3对: {list(b[:3])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
