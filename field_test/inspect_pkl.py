#!/usr/bin/env python3
"""摸清 tmQM+ 的 pkl 内部结构，用于回答三个问题：
   1. 有哪些字段（列名全表）
   2. 覆盖哪些描述符
   3. impute 到底补了什么（缺失率先统计）

用法：
    python inspect_pkl.py <file.pkl> [--csv out.csv] [--rows 5]
"""

from __future__ import annotations

import pickle
import sys

import pandas as pd


def show_series_profile(df: pd.DataFrame, name: str = "") -> None:
    """逐列打印 dtype / 非空数 / 缺失率 / 典型值。"""
    n = len(df)
    print(f"\n列清单（{len(df.columns)} 列，{n} 行）")
    print("-" * 108)
    print(f"{'#':>4}  {'column':<34} {'dtype':<10} {'non-null':>9} {'miss%':>7}  {'sample'}")
    print("-" * 108)
    for i, c in enumerate(df.columns):
        s = df[c]
        miss = 100.0 * s.isna().sum() / n if n else 0.0
        nn = int(s.notna().sum())
        try:
            if s.dtype == object:
                vals = s.dropna()
                sample = repr(vals.iloc[0])[:40] if len(vals) else ""
            else:
                sample = f"min={s.min():.4g} max={s.max():.4g}" if nn else ""
        except Exception:
            sample = "?"
        print(f"{i:>4}  {str(c):<34} {str(s.dtype):<10} {nn:>9} {miss:>6.1f}%  {sample}")


def walk(obj, depth: int = 0, maxdepth: int = 2, name: str = "root") -> None:
    pad = "  " * depth
    t = type(obj).__name__

    if isinstance(obj, pd.DataFrame):
        print(f"{pad}{name}: DataFrame  shape={obj.shape}")
        print(f"{pad}  index: {obj.index.name!r} / dtype={obj.index.dtype}")
        print(f"{pad}  前 5 个 index 值: {list(obj.index[:5])}")
        if depth < maxdepth:
            show_series_profile(obj)
        return

    if isinstance(obj, pd.Series):
        print(f"{pad}{name}: Series  len={len(obj)}  dtype={obj.dtype}")
        print(f"{pad}  前 3 值: {list(obj[:3])}")
        return

    if isinstance(obj, dict):
        print(f"{pad}{name}: dict  ({len(obj)} keys)")
        for i, (k, v) in enumerate(obj.items()):
            if i >= 25 and depth >= maxdepth:
                print(f"{pad}  ... 共 {len(obj)} 个 key")
                break
            if depth < maxdepth:
                walk(v, depth + 1, maxdepth, name=f"[{k!r}]")
            else:
                print(f"{pad}  [{k!r}] -> {type(v).__name__}"
                      + (f" len={len(v)}" if hasattr(v, "__len__") else ""))
        return

    if isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {t}  len={len(obj)}")
        if len(obj) and depth < maxdepth:
            walk(obj[0], depth + 1, maxdepth, name=f"{name}[0]")
        return

    print(f"{pad}{name}: {t}  {repr(obj)[:80]}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = argv[1]
    csv_out = None
    nrows = 5
    if "--csv" in argv:
        csv_out = argv[argv.index("--csv") + 1]
    if "--rows" in argv:
        nrows = int(argv[argv.index("--rows") + 1])

    print(f"loading {path} ...")
    with open(path, "rb") as f:
        obj = pickle.load(f)
    print(f"顶层类型: {type(obj).__name__}\n")

    walk(obj)

    # 若顶层就是 DataFrame，多打几行样本方便肉眼确认
    if isinstance(obj, pd.DataFrame):
        print(f"\n前 {nrows} 行样本（截断到 240 字符/列）")
        with pd.option_context("display.width", 250, "display.max_columns", 12):
            sub = obj.head(nrows)
            for c in sub.columns:
                sub[c] = sub[c].astype(str).str.slice(0, 240)
            print(sub.to_string())
        if csv_out:
            obj.to_csv(csv_out, index=True)
            print(f"\n已导出 -> {csv_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
