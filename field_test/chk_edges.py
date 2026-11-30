#!/usr/bin/env python3
"""直接调 model.generate_graph() 数边，确认 12 Å / max_neighbors=20 是否真的截断。

为什么必须查：改 `calc.trainer.model.max_neighbors` 从 20 到 100，能量和力
**逐位不变**（ΔE=0, ΔF=0, 余弦=1.000000）。而源码 `models/base.py:61` 明明写着

    max_neighbors = max_neighbors or self.max_neighbors
    ...
    edge_index, cell_offsets, neighbors = radius_graph_pbc(
        data, cutoff, max_neighbors, enforce_max_neighbors_strictly)

所以要么 radius_graph_pbc 没按这个参数截断，要么 truncation 恰好没触发。
两条路的含义完全不同：
  - 边数 == 真实 12 Å 内有序对数  → 无截断，之前的弛豫几何可用
  - 边数 == 20*natoms 左右         → 截断了，几何必须重算

这里绕开前向，只调 generate_graph，代价可以忽略。

用法（在 /localdata/mqh/desc-bench 下）：
    .../python scripts/chk_edges.py
"""

from __future__ import annotations

import sys

import numpy as np
from ase.io import read

sys.path.insert(0, "/localdata/mqh/desc-bench/scripts")
from eqv2_relax import in_box, make_calc   # noqa: E402


def true_pairs(pos: np.ndarray, cutoff: float) -> int:
    """cutoff 内有序原子对数。盒子 30 Å > cutoff，镜像不贡献，只数本胞。"""
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(d, 1e9)
    return int((d < cutoff).sum())


def main() -> int:
    from fairchem.core.datasets import data_list_collater

    calc = make_calc("cpu")
    model = calc.trainer.model
    model.eval()
    cutoff = float(getattr(model, "max_radius", getattr(model, "cutoff", 12.0)))
    print(f"模型: {type(model).__name__}")
    for k in ("max_radius", "cutoff", "max_neighbors", "use_pbc", "otf_graph",
              "enforce_max_neighbors_strictly"):
        print(f"  {k:32s} = {getattr(model, k, '<不存在>')}")

    for name in ("WATER", "TISHEI", "BARQIV", "XUYCAV"):
        a = read(f"/localdata/mqh/desc-bench/mols/{name}.xyz")
        a.pbc = False
        a.cell = np.zeros((3, 3))
        a = in_box(a, 12.0, box=30.0)
        n = len(a)
        batch = data_list_collater([calc.a2g.convert(a)], otf_graph=True)

        exp = true_pairs(a.get_positions(), cutoff)
        print(f"\n{name}（{n} 原子）  真实 {cutoff:.0f} Å 内有序对数 = {exp}")
        for mn in (20, 100):
            model.max_neighbors = mn
            graph = model.generate_graph(batch)
            e = int(graph.edge_index.shape[1])
            print(f"  max_neighbors={mn:>4} -> 边数 {e:>6}"
                  f"   平均度 {e / n:>6.1f}"
                  f"   {'== 真实值，无截断' if e == exp else '与真实值不符'}")
    model.max_neighbors = 20
    return 0


if __name__ == "__main__":
    sys.exit(main())
