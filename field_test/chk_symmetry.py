#!/usr/bin/env python3
"""检验 EqV2 在我们这套输入下是否满足基本对称性。

只有三个检验，但每一个都足以否决整条流水线：

  1) 平移不变：整体挪动分子，能量必须不变。
     不变性被破坏通常意味着 cell / pbc 喂法不对（例如模型期望
     pbc=[True,True,False] 的 slab 约定，而我们给了全周期立方盒）。

  2) 旋转不变：整体旋转分子，能量必须不变。等变模型必须过这一关。

  3) 平滑性：沿某个方向按 0.001~0.05 Å 连续移动，能量应平滑变化，
     相邻台阶的差不应跳变。

如果 1 或 2 不通过，说明输入约定有问题，先修约定；如果 1、2 通过而 3 不通过，
说明模型在这个分布外体系上的输出本身不可用。
"""

import sys

import numpy as np
from ase.io import read

sys.path.insert(0, "/localdata/mqh/desc-bench/scripts")
from eqv2_relax import in_box, make_calc   # noqa: E402


def E(atoms, calc) -> float:
    a = atoms.copy()
    a.calc = calc
    return float(a.get_potential_energy())


def rand_rot(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q *= np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def main(names):
    calc = make_calc("cpu")
    for name in names:
        src = read(f"mols/{name}.xyz")
        src.pbc = False
        src.cell = np.zeros((3, 3))
        base = in_box(src, 12.0, box=30.0)
        e0 = E(base, calc)

        print(f"\n=== {name} ({len(base)} 原子) ===")
        print(f"  E(基准)            = {e0: .6f} eV")

        # 1) 平移
        for shift in ((0.1, 0.2, 0.3), (1.0, 0.0, 0.0)):
            t = base.copy()
            t.set_positions(base.get_positions() + np.asarray(shift))
            et = E(t, calc)
            print(f"  平移 {str(shift):<18}  E = {et: .6f}  Δ = {et - e0:+.6f}"
                  f"   {'OK' if abs(et - e0) < 1e-3 else '**不变性被破坏**'}")

        # 2) 旋转
        R = rand_rot(7)
        r = base.copy()
        c = base.get_positions().mean(axis=0)
        r.set_positions((base.get_positions() - c) @ R.T + c)
        er = E(r, calc)
        print(f"  旋转 45° 左右的随机正交阵   E = {er: .6f}  Δ = {er - e0:+.6f}"
              f"   {'OK' if abs(er - e0) < 1e-3 else '**不变性被破坏**'}")

        # 3) 平滑性：沿随机方向按台阶移动
        rng = np.random.default_rng(3)
        d = rng.normal(size=base.get_positions().shape)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        print("  平滑性（沿随机方向逐步移动）:")
        prev = e0
        for h in (0.001, 0.002, 0.005, 0.010, 0.020, 0.050):
            t = base.copy()
            t.set_positions(base.get_positions() + h * d)
            eh = E(t, calc)
            print(f"    h={h:<6.3f}  E = {eh: .6f}  Δ = {eh - e0:+.6f}"
                  f"  (相邻台阶变化 {eh - prev:+.6f})")
            prev = eh
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["TISHEI"]))
