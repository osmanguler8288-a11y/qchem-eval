#!/usr/bin/env python3
"""用多个步长扫中心差分，判断「力与能量不自洽」是真的还是 float32 噪声。

关键点：能量是 float32，量级 -13.9 eV，绝对精度约 1e-6~1e-3 eV 取决于实现。
中心差分 F ≈ ΔE/(2h)，如果能量有噪声 δE，则梯度噪声 ≈ δE/(2h)。
h=0.002 时，δE=1e-3 就足以造出 0.25 eV/Å 的假偏差——和模型力同一量级。

所以判据是**收敛性**：
  - 若 |F_fd| 随 h 增大收敛到 |F_model| → 力是自洽的，之前是噪声。
  - 若 |F_fd| 稳定停在与 |F_model| 差几倍的位置 → 真的不自洽。
同时先测一遍同一结构重复算能量的噪声下限。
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
        syms = base.get_chemical_symbols()

        print(f"\n=== {name} ({len(base)} 原子) ===")
        # 噪声下限：同一结构重复算
        reps = [E(base, calc) for _ in range(3)]
        print(f"  E = {e0: .6f} eV   重复计算极差 = {max(reps) - min(reps):.2e} eV")

        i = int(np.argmax(mag))
        u = f[i] / mag[i]
        print(f"  取力最大的原子 {syms[i]}{i+1}:  |F_model| = {mag[i]:.4f} eV/Å")
        print(f"  {'h (Å)':>8}{'ΔE (eV)':>12}{'|F_fd|':>10}{'比值':>8}")
        for h in (0.001, 0.002, 0.005, 0.010, 0.020, 0.050):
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
            f_fd = -(ep - em) / (2 * h)
            print(f"  {h:>8.3f}{ep - em:>12.3e}{abs(f_fd):>10.4f}"
                  f"{f_fd / mag[i]:>8.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["TISHEI"]))
