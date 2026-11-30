#!/usr/bin/env python3
"""tmQM+ 深挖：剩余列、数组形状、填充值痕迹。

    /localdata/mqh/eqv3-omat24-direct/conda-env/bin/python tmqm_probe2.py <pkl>
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)


def main(argv: list[str]) -> int:
    with open(argv[1], "rb") as f:
        df = pickle.load(f)

    print(f"shape={df.shape}\n")

    print("=== 全部列名 ===")
    for i, c in enumerate(df.columns):
        print(f"{i:>3}  {c}")

    print("\n=== 剩余列（65 之后）的类型与样例 ===")
    for c in list(df.columns)[65:]:
        v = df[c].iloc[0]
        print(f"\n[{c}]  dtype={df[c].dtype}")
        try:
            print(f"  值类型={type(v).__name__}", end="")
            if hasattr(v, "shape"):
                print(f" shape={v.shape}", end="")
            if hasattr(v, "__len__"):
                print(f" len={len(v)}", end="")
            print()
            print(f"  样例={repr(v)[:220]}")
        except Exception as e:
            print(f"  ERR {e}")

    print("\n=== 数组型列的形状一致性 ===")
    for c in [c for c in df.columns if df[c].dtype == object][:40]:
        shapes = {}
        for v in df[c].head(200):
            s = getattr(v, "shape", None)
            if s is None and hasattr(v, "__len__"):
                try:
                    s = (len(v),)
                    if len(v) and hasattr(v[0], "__len__"):
                        s = (len(v), len(v[0]))
                except Exception:
                    s = "?"
            shapes[s] = shapes.get(s, 0) + 1
        top = sorted(shapes.items(), key=lambda x: -x[1])[:3]
        print(f"  {c:<42} {top}")

    print("\n=== 疑似填充值排查 ===")
    n_ok = 0
    for c in df.columns:
        if df[c].dtype != object:
            continue
        try:
            arrs = [np.asarray(v, dtype=float) for v in df[c].head(50)]
            flat = np.concatenate([a.ravel() for a in arrs])
            flat = flat[np.isfinite(flat)]
            if flat.size == 0:
                continue
            uniq, cnt = np.unique(np.round(flat, 6), return_counts=True)
            top1 = cnt.max() / flat.size
            if top1 > 0.25:
                print(f"  {c:<42} 最常见值 {uniq[cnt.argmax()]:>12.5g} 占 {100*top1:5.1f}%"
                      f"  (唯一值 {len(uniq)})")
                n_ok += 1
        except Exception:
            continue
    if n_ok == 0:
        print("  （无）")

    print("\n=== molecule / bonds 结构 ===")
    m = df["molecule"].iloc[0]
    print(f"  molecule[0]: {type(m).__module__}.{type(m).__name__}")
    for attr in ("num_sites", "charge", "spin_multiplicity", "formula"):
        print(f"    {attr} = {getattr(m, attr, 'N/A')}")
    print(f"    sites[0] = {m.sites[0] if hasattr(m, 'sites') else 'N/A'}")
    b = df["bonds"].iloc[0]
    print(f"  bonds[0]: {type(b).__name__} len={len(b)}  前3={list(b[:3])}")
    g = df["molecule_graph"].iloc[0]
    print(f"  molecule_graph[0]: {type(g).__name__}")
    for attr in ("num_nodes", "num_edges"):
        if hasattr(g, attr):
            print(f"    {attr} = {getattr(g, attr)}")

    print("\n=== ids 与 xyz_file 对应关系 ===")
    print(df[["ids", "xyz_file", "charge", "n_atoms", "n_electrons"]].head(5).to_string())
    print(f"\n  ids 唯一值数 = {df['ids'].nunique()} / 行数 {len(df)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
