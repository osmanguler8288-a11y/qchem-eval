#!/usr/bin/env python3
"""从样本清单批量生成 Gaussian 单点输入（两侧各一份）。

命名固定为 `{ID}_orig`（tmQM+ High 几何）与 `{ID}_mlip`（EqV2 弛豫几何），
因为 `qtaim_batch.sh`、`eval_config.json` 都按这个约定拼文件名。

电荷从样本表读，自旋多重度按**总电子数奇偶**定：偶数→1，奇数→2。
这只是一个可复现的默认规则，不是化学判断：d¹ Ti(III) 体系完全可能是
偶数电子的三重态。这条假定必须写进交付物，并在结果里用 <S**2> 复核。

不用 pandas：本机环境只有 numpy，样本表是十几行的 CSV，csv 模块足够。

用法：
    python build_gjf_batch.py sample/sample_A.csv sample/sample_B.csv \
        --xyzdir sample/xyz --outdir sample/gjf
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "gauss"))

from make_gjf import ROUTE, read_xyz      # noqa: E402

_ZTAB = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
         "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
         "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
         "Os Ir Pt Au Hg Tl Pb Bi").split()
Z = {s: i + 1 for i, s in enumerate(_ZTAB)}


def sum_z(els: list[str]) -> int:
    return sum(Z.get(e, 0) for e in els)


def gjf(name: str, xyz: str, charge: int, mult: int, label: str,
        outdir: str, nproc: int = 16, mem: str = "30GB") -> None:
    comment, atoms = read_xyz(xyz)
    out = os.path.join(outdir, f"{name}.gjf")
    lines = [
        f"%mem={mem}",
        f"%nprocshared={nproc}",
        f"%chk={name}.chk",
        ROUTE,
        "",
        f"{name}: {label}, single point PBE0-D3BJ/def2-TZVP",
        f"source: {os.path.basename(xyz)}  {comment[0]}",
        "",
        f"{charge} {mult}",
    ]
    for sym, x, y, z in atoms:
        lines.append(f" {sym:<3}{x:>14.8f}{y:>14.8f}{z:>14.8f}")
    lines += ["", ""]
    with open(out, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def load_rows(paths: list[str]) -> list[dict]:
    seen, rows = set(), []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                mid = (r.get("mol_id") or "").strip()
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                rows.append({"mol_id": mid, "charge": int(r.get("charge") or 0),
                             "set": (r.get("set") or "?").strip(),
                             "stratum": (r.get("stratum") or "").strip()})
    return rows


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--xyzdir", default="sample/xyz")
    ap.add_argument("--outdir", default="sample/gjf")
    ap.add_argument("--nproc", type=int, default=8,
                    help="每个作业的线程数。cu04 是 48 核，8 线程×6 作业\n                         的墙钟比 16×3 快约 2 倍：Gaussian 网格任务在\n                         16 线程上的并行效率只有 ~78%，8 线程 ~87%")
    ap.add_argument("--mem", default="16GB")
    a = ap.parse_args(argv[1:])

    os.makedirs(a.outdir, exist_ok=True)
    names, n_mult2 = [], 0
    print(f"{'mol':<8}{'set':>4}{'n':>5}{'chg':>5}{'ne':>6}{'mult':>6}")
    for r in load_rows(a.csv):
        mid, chg = r["mol_id"], r["charge"]
        ref = os.path.join(a.xyzdir, f"{mid}.xyz")
        mlp = os.path.join(a.xyzdir, f"{mid}.eqv2.xyz")
        miss = [p for p in (ref, mlp) if not os.path.exists(p)]
        if miss:
            print(f"{mid:<8}  SKIP 缺 {[os.path.basename(m) for m in miss]}")
            continue
        # 注意 make_gjf.read_xyz 返回的是 (注释行列表, 原子列表)，不是 (元素, 坐标)
        _, atoms = read_xyz(ref)
        els = [s for s, _, _, _ in atoms]
        ne = sum_z(els) - chg
        mult = 1 if ne % 2 == 0 else 2
        n_mult2 += (mult == 2)
        gjf(f"{mid}_orig", ref, chg, mult, "tmQM+ High geometry", a.outdir,
            a.nproc, a.mem)
        gjf(f"{mid}_mlip", mlp, chg, mult, "EqV2 relaxed geometry", a.outdir,
            a.nproc, a.mem)
        names += [f"{mid}_orig", f"{mid}_mlip"]
        print(f"{mid:<8}{r['set']:>4}{len(els):>5}{chg:>+5d}{ne:>6}{mult:>6}")

    lst = os.path.join(a.outdir, "joblist.txt")
    with open(lst, "w", newline="\n") as f:
        f.write("\n".join(names) + "\n")
    print(f"\n{len(names)} 个 gjf（{len(names) // 2} 个分子）-> {a.outdir}")
    print(f"作业清单 {lst}；其中 {n_mult2} 个定为二重态（电子数奇数）")
    print("多重度按总电子数奇偶定，这不是化学判断，结果里要用 <S**2> 复核")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
