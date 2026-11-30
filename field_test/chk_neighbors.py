#!/usr/bin/env python3
"""量清楚 `max_neighbors=20` 的边截断到底造成了多大偏差。

背景：checkpoint 里写的是 max_radius=12.0 Å、max_neighbors=20。但我们的分子
跨度只有 4~12 Å，12 Å 截断下**每个原子都有 25~54 个邻居**，远超 20：

    TISHEI(26) 每原子 25 邻居   BARQIV(45) 44   XUYCAV(55) 中位 54

于是 radius_graph 会把远处的边按距离强行裁到 20 条。几何一变，被裁的那批边
可能换人，PES 就出现分片不连续 —— 这对几何弛豫是致命的，因为我们求的正是
「力为零」的位置，而那里恰好是最容易被不连续污染的地方。

OCPCalculator 的构造器不透传 max_neighbors，但 EquiformerV2 把它存成实例属性
（equiformer_v2.py:208）并在 generate_graph 时才读（:408），所以可以直接改。

判据：
  - 若 mn=20 与 mn=100 的能量/力完全一致 → 截断没生效（或边数本来 ≤20），
    之前的弛豫结果可用。
  - 若明显不同 → 截断生效，弛豫必须重跑。
  - 水的邻居数只有 2，作为对照组，必须完全不变。

用法（在 /localdata/mqh/desc-bench 下）：
    .../python scripts/chk_neighbors.py
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.io import read

sys.path.insert(0, "/localdata/mqh/desc-bench/scripts")
from eqv2_relax import in_box, make_calc   # noqa: E402


def find_model(calc):
    """在 calculator 里找到那个带 max_neighbors 属性的模型对象。

    fairchem 这版的层次是 calc.trainer.model；但不同小版本有过
    calc.trainer.trainer.model 之类的嵌套，所以这里按候选路径逐个试，
    并把命中的那条打印出来，避免下次再猜。
    """
    cands = [
        ("trainer.model", lambda c: c.trainer.model),
        ("trainer.trainer.model", lambda c: c.trainer.trainer.model),
        ("model", lambda c: c.model),
    ]
    for name, get in cands:
        try:
            m = get(calc)
        except Exception:
            continue
        if m is not None and hasattr(m, "max_neighbors"):
            print(f"  模型对象来自 calc.{name}: {type(m).__name__}, "
                  f"max_neighbors={m.max_neighbors}, "
                  f"max_radius={getattr(m, 'max_radius', '?')}")
            return m
    raise SystemExit("找不到带 max_neighbors 的模型对象")


def ef(atoms: Atoms, calc):
    a = atoms.copy()
    a.calc = calc
    e = float(a.get_potential_energy())
    f = np.asarray(a.get_forces(), dtype=float)
    return e, f


def sweep(atoms, calc, model, label: str):
    print(f"\n=== {label}（{len(atoms)} 原子）===")
    base = None
    for mn in (20, 30, 50, 100):
        model.max_neighbors = mn
        e, f = ef(atoms, calc)
        fmax = float(np.linalg.norm(f, axis=1).max())
        sF = float(np.linalg.norm(f.sum(axis=0)))
        if base is None:
            base = (mn, e, f)
            print(f"  mn={mn:>4}  E = {e: .6f} eV  |F|max = {fmax:.4f}"
                  f"  |ΣF| = {sF:.4f}")
        else:
            de = e - base[1]
            df = f - base[2]
            dfmax = float(np.abs(df).max())
            cos = float((f.reshape(-1) @ base[2].reshape(-1))
                        / (np.linalg.norm(f) * np.linalg.norm(base[2]) + 1e-30))
            print(f"  mn={mn:>4}  E = {e: .6f} eV  |F|max = {fmax:.4f}"
                  f"  |ΣF| = {sF:.4f}   ΔE vs mn={base[0]} = {de:+.3e} eV"
                  f"  ΔF_max = {dfmax:.3e}  余弦 = {cos:.6f}")
    # 复原，避免影响调用方
    model.max_neighbors = 20
    return base


def main() -> int:
    calc = make_calc("cpu")
    model = find_model(calc)

    w = Atoms("OH2", positions=[(0.0, 0.0, 0.0), (0.7572, 0.5865, 0.0),
                                (-0.7572, 0.5865, 0.0)])
    sweep(in_box(w, 12.0, box=30.0), calc, model, "WATER 对照组（每原子 2 邻居）")

    t = read("/localdata/mqh/desc-bench/mols/TISHEI.xyz")
    t.pbc = False
    t.cell = np.zeros((3, 3))
    sweep(in_box(t, 12.0, box=30.0), calc, model, "TISHEI（每原子 25 邻居）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
