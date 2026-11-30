#!/usr/bin/env python3
"""tmQM+ pkl 结构探测。在 cu07 的 fairchem 环境里跑（需要 pymatgen）。

    /localdata/mqh/eqv3-omat24-direct/conda-env/bin/python tmqm_probe.py <pkl>
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd


def brief(v, tag: str, indent: str = "  ") -> None:
    t = type(v).__name__
    if isinstance(v, pd.DataFrame):
        print(f"{indent}{tag} DataFrame shape={v.shape}")
        print(f"{indent}  index.name={v.index.name!r} dtype={v.index.dtype}")
        print(f"{indent}  前3个index: {list(v.index[:3])}")
        cols = list(v.columns)
        print(f"{indent}  列({len(cols)}): {cols[:12]}"
              + (" ..." if len(cols) > 12 else ""))
    elif isinstance(v, pd.Series):
        print(f"{indent}{tag} Series len={len(v)} dtype={v.dtype}")
        print(f"{indent}  前3值: {list(v[:3])}")
    elif isinstance(v, np.ndarray):
        print(f"{indent}{tag} ndarray shape={v.shape} dtype={v.dtype}")
        if v.size:
            print(f"{indent}  [0]: {repr(v.flat[0])[:80]}")
    elif isinstance(v, (list, tuple)):
        print(f"{indent}{tag} {t} len={len(v)}")
        if len(v):
            print(f"{indent}  [0] type={type(v[0]).__name__}: {repr(v[0])[:90]}")
    elif isinstance(v, dict):
        print(f"{indent}{tag} dict {len(v)} keys: {list(v)[:10]}")
    else:
        s = repr(v)
        print(f"{indent}{tag} {t}: {s[:90]}")


def profile_df(df: pd.DataFrame) -> None:
    n = len(df)
    print(f"\n{'='*112}")
    print(f"DataFrame  {n} 行 x {len(df.columns)} 列   index.name={df.index.name!r}")
    print("=" * 112)
    print(f"{'#':>4}  {'column':<36} {'dtype':<10} {'miss%':>7}  {'sample / range'}")
    print("-" * 112)
    for i, c in enumerate(df.columns):
        s = df[c]
        try:
            miss = 100.0 * s.isna().sum() / n if n else 0.0
        except Exception:
            miss = float("nan")
        try:
            if s.dtype == object:
                vals = s.dropna()
                if len(vals):
                    sample = repr(vals.iloc[0])[:44]
                else:
                    sample = "<all null>"
            elif s.dtype == bool:
                sample = f"{int(s.sum())} True"
            else:
                sample = f"{s.min():.4g} .. {s.max():.4g}"
        except Exception:
            sample = "?"
        print(f"{i:>4}  {str(c):<36} {str(s.dtype):<10} {miss:>6.1f}%  {sample}")


def main(argv: list[str]) -> int:
    path = argv[1]
    print(f"loading {path} ...", flush=True)
    with open(path, "rb") as f:
        obj = pickle.load(f)
    print(f"顶层类型: {type(obj).__name__}\n")

    if isinstance(obj, dict):
        print(f"dict 共 {len(obj)} 个 key：")
        for k, v in obj.items():
            brief(v, f"[{k!r}]")
            if isinstance(v, pd.DataFrame):
                profile_df(v)
    elif isinstance(obj, pd.DataFrame):
        profile_df(obj)
        print(f"\n前 3 行（每列截断 60 字符）")
        with pd.option_context("display.width", 240, "display.max_columns", 10):
            sub = obj.head(3).copy()
            for c in sub.columns:
                sub[c] = sub[c].astype(str).str.slice(0, 60)
            print(sub.to_string())
    else:
        brief(obj, "root")
        if hasattr(obj, "__len__"):
            print(f"len={len(obj)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
