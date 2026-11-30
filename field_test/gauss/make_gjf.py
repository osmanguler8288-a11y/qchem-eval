#!/usr/bin/env python3
"""从参照 xyz 生成 Gaussian 单点输入（PBE0-D3BJ/def2-TZVP，与 tmQM+ High 层级对齐）。

关键坑位（都是踩过的）：
  1) 分子坐标段后面必须留空行，否则 Gaussian 报 `End of file in ZSymb`，
     而且它 0.3 秒就崩、SCF 一圈都没跑，看着像别的问题。
  2) 函数式必须写 PBE1PBE，不能写 PBE0。这台机器的 G16 A.03 会把 `PBE0`
     误解析成双杂化 PBE0DH，然后 D3BJ 参数表里找不到 S8，l301 直接报
     `R6DS8: Unable to choose the S8 parameter`。PBE1PBE 才是 PBE0 的规范名。

用法：
    python make_gjf.py TISHEI.xyz tishei_orig [charge] [label]
"""

from __future__ import annotations

import os
import sys

ROUTE = ("#p PBE1PBE/def2TZVP EmpiricalDispersion=GD3BJ 5D 7F "
         "int(ultrafine) scf=(tight,xqc) nosymm")


def read_xyz(path: str) -> tuple[list[str], list[tuple[str, float, float, float]]]:
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]
    n = int(lines[0].split()[0])
    comment = lines[1]
    atoms = []
    for ln in lines[2:2 + n]:
        p = ln.split()
        atoms.append((p[0], float(p[1]), float(p[2]), float(p[3])))
    if len(atoms) != n:
        raise SystemExit(f"{path}: 头部写 {n} 个原子，实际读到 {len(atoms)} 个")
    return [comment], atoms


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        raise SystemExit(__doc__)
    xyz, name = argv[1], argv[2]
    charge = int(argv[3]) if len(argv) > 3 else 0
    # 注释行只是标注几何来源，不影响计算。但要写对，否则两个层级的日志
    # 混在一起以后分不清哪个是 DFT 几何、哪个是 MLIP 几何。
    label = argv[4] if len(argv) > 4 else "tmQM+ High geometry"

    comment, atoms = read_xyz(xyz)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.gjf")

    lines = [
        "%mem=30GB",
        "%nprocshared=16",
        f"%chk={name}.chk",
        ROUTE,
        "",
        f"{name}: {label}, single point PBE0-D3BJ/def2-TZVP",
        f"source: {os.path.basename(xyz)}  {comment[0]}",
        "",
        f"{charge} 1",
    ]
    for sym, x, y, z in atoms:
        lines.append(f" {sym:<3}{x:>14.8f}{y:>14.8f}{z:>14.8f}")
    lines += ["", ""]          # 坐标段终止空行 + 文件尾空行

    # newline="\n" 是必须的：Windows 下默认会把 \n 翻成 \r\n，
    # Gaussian 的 l1 读坐标段时对 \r 处理不稳，宁可全程 LF。
    with open(out, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print(f"-> {out}  ({len(atoms)} atoms, charge={charge}, "
          f"{os.path.getsize(out)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
