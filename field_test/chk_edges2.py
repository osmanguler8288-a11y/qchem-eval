#!/usr/bin/env python3
"""在同一进程里并排打印「图的边数」和「前向得到的能量/力」，钉死矛盾。

矛盾现象：
  A) `model.generate_graph(batch)`：max_neighbors 20 -> 520 边，100 -> 650 边
     （TISHEI，真实 650），说明截断真实发生、且这个属性确实生效。
  B) 但同一批几何在 max_neighbors 20 与 100 下走 `trainer.predict`，
     能量与力**逐位相同**（ΔE=0, ΔF=0, 余弦=1.000000）。

A 与 B 不可能同时成立，除非 predict 的前向不经过我改的那个模块。三种可能：
  1) trainer.predict 用的是另一个模型实例（deepcopy / DDP / EMA 包装）
  2) predict 有缓存，第二次直接返回上一次的结果
  3) 图被算出来了，但前向里用的不是这张图

这里把三条都测掉：
  - 打印 `calc.trainer.model is model`
  - 直接调 `model(batch)`（绕过 trainer）与 `trainer.predict(batch)` 对比
  - 每次前向后打印结果张量的指针/数值，判断是否被缓存

用法（在 /localdata/mqh/desc-bench 下）：
    .../python scripts/chk_edges2.py
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from ase.io import read

sys.path.insert(0, "/localdata/mqh/desc-bench/scripts")
from eqv2_relax import in_box, make_calc   # noqa: E402


def main() -> int:
    from fairchem.core.datasets import data_list_collater

    calc = make_calc("cpu")
    model = calc.trainer.model
    model.eval()
    print(f"calc.trainer.model is model -> {calc.trainer.model is model}")
    print(f"type(calc.trainer) = {type(calc.trainer).__name__}")
    print(f"type(model)        = {type(model).__name__}")
    # trainer 上到底挂了几份模型
    for attr in ("model", "model_ema", "module", "model_module"):
        v = getattr(calc.trainer, attr, "<不存在>")
        print(f"  trainer.{attr:14s} -> "
              f"{type(v).__name__ if not isinstance(v, str) else v}"
              f"{'' if isinstance(v, str) else f'  id={id(v)}'}")
    print(f"  id(model) = {id(model)}")

    a = read("/localdata/mqh/desc-bench/mols/TISHEI.xyz")
    a.pbc = False
    a.cell = np.zeros((3, 3))
    a = in_box(a, 12.0, box=30.0)
    batch = data_list_collater([calc.a2g.convert(a)], otf_graph=True)
    batch.pos.requires_grad_(True)

    for mn in (20, 100):
        model.max_neighbors = mn
        graph = model.generate_graph(batch, enforce_max_neighbors_strictly=True)
        nedge = int(graph.edge_index.shape[1])

        # 路线 1：直接调模型（等价于 forward，但绕开 trainer 的封装）
        with torch.enable_grad():
            out = model(batch)
        e_direct = float(out["energy"].reshape(-1)[0])
        f_direct = out["forces"].detach().numpy().reshape(-1)
        del out

        # 路线 2：走 trainer.predict（calculate() 用的就是这条）
        pred = calc.trainer.predict(batch, per_image=False, disable_tqdm=True)
        e_pred = float(np.asarray(pred["energy"]).reshape(-1)[0])
        f_pred = np.asarray(pred["forces"]).reshape(-1)

        print(f"\nmax_neighbors = {mn}: 边数 = {nedge}")
        print(f"  model(batch)      E = {e_direct: .8f}"
              f"  |F| = {np.linalg.norm(f_direct):.6f}")
        print(f"  trainer.predict   E = {e_pred: .8f}"
              f"  |F| = {np.linalg.norm(f_pred):.6f}")
        print(f"  两条路线差: ΔE = {e_direct - e_pred:+.3e}"
              f"  ΔF_max = {np.abs(f_direct - f_pred).max():.3e}")
        globals().setdefault("store", {})[mn] = (nedge, e_direct, f_direct, e_pred, f_pred)

    st = globals()["store"]
    if 20 in st and 100 in st:
        n20, ed20, fd20, ep20, fp20 = st[20]
        n100, ed100, fd100, ep100, fp100 = st[100]
        print("\n=== 20 vs 100 的差异 ===")
        print(f"  边数 {n20} -> {n100}")
        print(f"  model()    : ΔE = {ed100 - ed20:+.3e}"
              f"   ΔF_max = {np.abs(fd100 - fd20).max():.3e}")
        print(f"  predict()  : ΔE = {ep100 - ep20:+.3e}"
              f"   ΔF_max = {np.abs(fp100 - fp20).max():.3e}")
    model.max_neighbors = 20
    return 0


if __name__ == "__main__":
    sys.exit(main())
