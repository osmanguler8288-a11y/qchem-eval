#!/usr/bin/env python3
"""从 tmQM+ 里挑基线对比用的分子，并导出 xyz。

挑选原则：
  · 含 Ti（和我们的催化体系相关）
  · 原子数适中（PBE0-D3BJ/def2-TZVP 单点要在 cu04 上跑得动）
  · 电荷 0 或 ±1 都要有覆盖，便于发现电荷相关问题
  · 配位环境尽量单一（纯 O 配位 / 含 Cl），便于事后按配位分组

用法：
    python tmqm_pick.py <pkl> [--n 3] [--outdir dir]
"""

from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd


def sym_of(site) -> str:
    """兼容 pymatgen 新旧 API：旧版 site.specie，新版 site.species。"""
    sp = getattr(site, "species", None)
    if sp is None:
        sp = getattr(site, "specie", None)
    if sp is None:
        return "X"
    if hasattr(sp, "keys"):          # Composition
        el = next(iter(sp.keys()))
        return getattr(el, "symbol", str(el))
    return getattr(sp, "symbol", str(sp))


def elems_of(m) -> list[str]:
    return [sym_of(s) for s in m.sites]


def main(argv: list[str]) -> int:
    pkl = argv[1]
    n_pick = int(argv[argv.index("--n") + 1]) if "--n" in argv else 3
    outdir = argv[argv.index("--outdir") + 1] if "--outdir" in argv else "picked"
    os.makedirs(outdir, exist_ok=True)

    with open(pkl, "rb") as f:
        df = pickle.load(f)
    print(f"总行数 {len(df)}")

    # 元素统计
    rows = []
    for i in range(len(df)):
        r = df.iloc[i]
        el = elems_of(r["molecule"])
        rows.append({
            "idx": i,
            "ids": r["ids"],
            "n_atoms": r["n_atoms"],
            "charge": r["charge"],
            "n_bonds": len(r["bonds"]),
            "has_Ti": "Ti" in el,
            "elems": sorted(set(el)),
        })
    meta = pd.DataFrame(rows)

    print("\n=== 元素出现频次（前 20）===")
    from collections import Counter
    cnt = Counter()
    for e in meta["elems"]:
        cnt.update(e)
    for k, v in cnt.most_common(20):
        print(f"  {k:<4} {v:>6}")

    ti = meta[meta["has_Ti"]]
    print(f"\n=== 含 Ti 的分子：{len(ti)} 个 ===")
    if len(ti):
        print(f"  原子数范围 {ti['n_atoms'].min()} ~ {ti['n_atoms'].max()}")
        print(f"  电荷分布 {ti['charge'].value_counts().to_dict()}")

    # 挑选：含 Ti、原子数在 25~55、按 n_atoms 排序取中间几个
    pool = ti[(ti["n_atoms"] >= 25) & (ti["n_atoms"] <= 55)].copy()
    if len(pool) == 0:
        pool = ti.copy()
    pool = pool.sort_values("n_atoms")
    print(f"\n=== 候选池（含 Ti 且 25<=n_atoms<=55）：{len(pool)} 个 ===")

    # 尽量分散取：小、中、大各一个
    picks = []
    if len(pool) >= n_pick:
        idxs = np.linspace(0, len(pool) - 1, n_pick).astype(int)
        picks = pool.iloc[idxs].to_dict("records")
    else:
        picks = pool.to_dict("records")

    print("\n=== 选中的分子 ===")
    for p in picks:
        print(f"  {p['ids']:<10} n_atoms={p['n_atoms']:>3} charge={p['charge']:>2} "
              f"n_bonds={p['n_bonds']:>3}  elems={'-'.join(p['elems'])}")

    # 导出 xyz
    for p in picks:
        r = df.iloc[int(p["idx"])]
        m = r["molecule"]
        path = os.path.join(outdir, f"{r['ids']}.xyz")
        with open(path, "w") as f:
            f.write(f"{r['n_atoms']}\n")
            f.write(f"{r['ids']} charge={r['charge']} n_atoms={r['n_atoms']}\n")
            for s in m.sites:
                sym = sym_of(s)
                f.write(f"{sym:<3} {s.coords[0]:>14.8f} {s.coords[1]:>14.8f} "
                        f"{s.coords[2]:>14.8f}\n")
        print(f"  写出 {path}")

    # 同时把参照的 QTAIM 值存一份，方便后面比对
    ref_cols = ([f"extra_feat_atom_{k}" for k in
                 ("lap_e_density", "ellip_e_dens", "e_loc_func", "lol", "eta",
                  "Hamiltonian_K", "energy_density", "density_alpha")]
                + ["ids", "charge", "n_atoms"])
    ref = df.iloc[[int(p["idx"]) for p in picks]][ref_cols]
    ref.to_pickle(os.path.join(outdir, "ref_qtaim.pkl"))
    print(f"  参照 QTAIM 值 -> {outdir}/ref_qtaim.pkl")

    meta.to_csv(os.path.join(outdir, "meta_all.csv"), index=False)
    print(f"  全表元信息 -> {outdir}/meta_all.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
