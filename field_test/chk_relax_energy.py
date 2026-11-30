#!/usr/bin/env python3
"""核对弛豫前后的能量：确认 MLIP 的「最小化」是否真的降低了能量。

背景：TISHEI 的 EqV2 弛豫报告 dE=+0.067 eV（能量升高）而 max force 从
0.47 降到 0.049 eV/Å。正常最小化不该升能量，所以这里用同一个模型、
同一套装盒逻辑，直接对两个结构各算一次单点，排除是脚本统计错了。
"""

import sys

import numpy as np
from ase.io import read

sys.path.insert(0, "/localdata/mqh/desc-bench/scripts")
from eqv2_relax import in_box, make_calc   # noqa: E402


def main(names):
    calc = make_calc("cpu")
    for name in names:
        rows = []
        for tag, path in (("初始 DFT 几何", f"mols/{name}.xyz"),
                          ("EqV2 弛豫后", f"geom_eqv2/{name}.eqv2.xyz")):
            a = read(path)
            a.pbc = False
            a.cell = np.zeros((3, 3))
            b = in_box(a, 12.0, box=30.0)
            b.calc = calc
            e = float(b.get_potential_energy())
            f = b.get_forces()
            rows.append((tag, e, float(np.linalg.norm(f, axis=1).max())))
        print(f"\n=== {name} ===")
        for tag, e, fm in rows:
            print(f"  {tag:<16} E = {e: .6f} eV    fmax = {fm:.4f} eV/A")
        print(f"  ΔE = {rows[1][1] - rows[0][1]:+.6f} eV   "
              f"({'能量下降，正常' if rows[1][1] < rows[0][1] else '能量升高，异常'})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["TISHEI"]))
