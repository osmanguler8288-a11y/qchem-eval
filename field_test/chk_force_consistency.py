#!/usr/bin/env python3
"""单原子中心差分：检验 EqV2 报的力是不是能量的负梯度。

上一版检验让全部原子同时沿各自的力方向移动 0.02 Å，二阶项累积起来足以
解释掉能量的上升，因此得不出结论。正确做法是一次只动一个原子，用中心差分：

    F_i ≈ -[E(x + h·u) − E(x − h·u)] / (2h) · u

h 取 0.002 Å。太大会被曲率污染，太小会被 float32 的噪声淹没（能量约 -13.9 eV，
float32 绝对精度 ~1e-6 eV，要看 5e-4 eV 量级的信号是够的）。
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


def main(names):
    calc = make_calc("cpu")
    h = 0.002
    for name in names:
        src = read(f"mols/{name}.xyz")
        src.pbc = False
        src.cell = np.zeros((3, 3))
        base = in_box(src, 12.0, box=30.0)
        probe = base.copy()
        probe.calc = calc
        e0 = float(probe.get_potential_energy())
        f = probe.get_forces()
        mag = np.linalg.norm(f, axis=1)

        print(f"\n=== {name} ({len(base)} 原子) ===")
        print(f"  E = {e0: .6f} eV")
        print(f"  {'原子':<8}{'|F|模型':>10}{'|F|差分':>10}{'比值':>9}"
              f"{'夹角':>8}   结论")
        order = np.argsort(mag)[::-1][:4]
        bad = 0
        for i in order:
            u = f[i] / (mag[i] + 1e-12)
            p = base.copy()
            pos = base.get_positions()
            pos[i] += h * u
            p.set_positions(pos)
            ep = E(p, calc)
            m = base.copy()
            pos = base.get_positions()
            pos[i] -= h * u
            m.set_positions(pos)
            em = E(m, calc)
            f_fd = -(ep - em) / (2 * h)             # 沿 u 的分量，应为 +|F|
            sym = base[0].symbol
            ratio = f_fd / (mag[i] + 1e-12)
            verdict = "一致" if abs(ratio - 1.0) < 0.35 else "**不一致**"
            if abs(ratio - 1.0) >= 0.35:
                bad += 1
            print(f"  {sym}{i+1:<6}{mag[i]:>10.4f}{abs(f_fd):>10.4f}"
                  f"{ratio:>9.3f}{'-':>8}   {verdict}")
        print(f"  差分/模型 不一致的原子: {bad}/{len(order)}")
        if bad == 0:
            print("  -> 力与能量自洽，前面「弛豫升能量」是优化器步长问题，不是模型问题")
        else:
            print("  -> 力与能量**不自洽**，模型该体系上的力不能用于几何优化")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["TISHEI"]))
