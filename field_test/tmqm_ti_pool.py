#!/usr/bin/env python3
"""从 tmQM+ 的 High/test pkl 里筛出「Ti 配合物」候选池，落地成 XYZ + 键表。

只把 pkl 当**几何 + 组成**的来源，不依赖它自带的 QTAIM 数值。
原因：`extra_feat_bond_*` 的外层是「层级轴」（本文件里长度为 1，说明只有 High），
而 `extra_feat_bond_indices_qtaim` 是两条长度相同、**顺序不同**的键表
（[0] 与 `bonds` 完全一致，[1] 是 QTAIM 临界点顺序）。
哪一条和数值列对齐没有文档，且一条键重排就能让数值错配到另一条键上。
我们的参照侧反正要自算（Ti–C 是 ∇²ρ>0 的闭壳层，发布值不可靠），
所以干脆不从它取数，只取几何。

索引基准：`bonds` 里的原子号是 **0-based**（max = n_atoms-1），
写 XYZ 时按顺序输出即可；转成我们内部的 1-based 标签时统一 +1。

用法：
    python tmqm_ti_pool.py tmqm_high_test.pkl --out pool/ [--max-natoms 55]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import tmqm_io as tio

METALS = set(("Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo "
              "Tc Ru Rh Pd Ag Cd In Sn Cs Ba La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
              "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi").split())


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("--out", default="pool")
    ap.add_argument("--max-natoms", type=int, default=60, help="超过此原子数不导出（算力上限）")
    ap.add_argument("--ti-c-cut", type=float, default=3.00)
    ap.add_argument("--min-tic", type=int, default=1, help="至少几条 Ti–C 接触")
    a = ap.parse_args(argv[1:])

    print(f"loading {a.pkl} ...", flush=True)
    df = tio.load(a.pkl)
    print(f"shape={df.shape}", flush=True)

    rows, skipped = [], 0
    for i in df.index:
        mol = df.at[i, "molecule"]
        try:
            els = tio.symbols_of(mol)
            co = tio.coords_of(mol)
        except Exception as exc:
            skipped += 1
            if skipped <= 3:
                print(f"  [row {i}] 解析失败: {exc}", flush=True)
            continue
        if "Ti" not in els or len(co) != len(els):
            continue

        d = np.linalg.norm(co[:, None, :] - co[None, :, :], axis=-1)
        ti = [k for k, e in enumerate(els) if e == "Ti"]
        cc = [(t, k, float(d[t, k])) for t in ti
              for k, e in enumerate(els) if e == "C" and d[t, k] <= a.ti_c_cut]
        if len(cc) < a.min_tic:
            continue
        # Ti 的第一配位壳层元素组成：Cp 的 C、卤素、O/N 等
        shell = {els[k] for t in ti for k in range(len(els))
                 if k != t and d[t, k] <= a.ti_c_cut}
        rows.append({
            "idx": int(i),
            "mol_id": str(df.at[i, "ids"]),
            "n_atoms": int(len(els)),
            "charge": int(df.at[i, "charge"]),
            "n_Ti": len(ti),
            "n_TiC": len(cc),
            "min_TiC": min(c[2] for c in cc),
            "max_TiC": max(c[2] for c in cc),
            "n_metals": int(len({e for e in els if e in METALS})),
            "n_metal_types": int(len({e for e in els if e in METALS})),
            "shell": ",".join(sorted(shell)),
            "elems": ",".join(sorted(set(els))),
            "_els": els,
            "_co": co,
            "_cc": cc,
        })

    if not rows:
        print("没有 Ti 分子")
        return 0

    full = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    print(f"\nTi 分子（≥{a.min_tic} 条 Ti–C ≤{a.ti_c_cut} Å）：{len(full)} 个")
    print(f"  其中 n_atoms ≤ {a.max_natoms}：{int((full['n_atoms'] <= a.max_natoms).sum())} 个")
    print(f"  单金属中心：{int((full['n_metal_types'] == 1).sum())} 个")
    ok = full[(full["n_atoms"] <= a.max_natoms) & (full["n_metal_types"] == 1)]
    print(f"  算力/解释性都合格的：{len(ok)} 个")
    if len(ok):
        print(f"  Ti–C 条数分布：{ok['n_TiC'].value_counts().sort_index().to_dict()}")
        print(f"  n_atoms 分位：{ok['n_atoms'].describe()[['min', '25%', '50%', '75%', 'max']].to_dict()}")

    os.makedirs(a.out, exist_ok=True)
    full.drop(columns=[c for c in ("elems",) if c in full]).to_csv(
        os.path.join(a.out, "ti_pool.csv"), index=False)
    keep = set(ok["idx"].tolist())
    n_w = 0
    for r in rows:
        if r["idx"] not in keep:
            continue
        mid = r["mol_id"]
        write_xyz(os.path.join(a.out, f"{mid}.xyz"), r["_els"], r["_co"], r["charge"])
        json.dump({"mol_id": mid, "charge": r["charge"], "idx": r["idx"],
                   "ti_c_0based": [[int(t), int(k), round(v, 4)] for t, k, v in r["_cc"]],
                   "n_atoms": r["n_atoms"], "n_TiC": r["n_TiC"]},
                  open(os.path.join(a.out, f"{mid}.meta.json"), "w"), indent=1)
        n_w += 1
    print(f"\n导出 {n_w} 个 -> {a.out}    （附 ti_pool.csv）")
    return 0


def write_xyz(path: str, els: list[str], co: np.ndarray, charge: int) -> None:
    with open(path, "w") as f:
        f.write(f"{len(els)}\n")
        f.write(f"tmQM+ high  charge={charge}\n")
        for e, c in zip(els, co):
            f.write(f"{e:<3s} {c[0]:>16.8f} {c[1]:>16.8f} {c[2]:>16.8f}\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
