#!/usr/bin/env python3
"""用 EqV2(OC20 31M) 对孤立分子做几何弛豫，输出弛豫后结构与位移统计。

这一步是整个项目里「变几何」的唯一来源：后面同一套 Gaussian + Multiwfn
流水线会分别跑 tmQM+ 的 DFT 几何和这里的 MLIP 几何，两者相减才是我们要的
「几何误差导致的描述符偏移」。

几个必须注意的点：

1) 孤立分子要放进带真空的周期盒子。OC20 是在「表面 + 吸附物」上训练的，
   没有 cell 会直接报错；真空给够（默认 12 Å 每侧）才不会跟周期镜像相互作用。

2) 这是明显的分布外使用——OC20 没见过裸的 Ti 配合物。这不是 bug，这正是
   要评估的问题。所以脚本会把最大残余力、位移 RMSD 都打出来，方便判断它是
   真的收敛到了一个合理结构，还是勉强停在了某个鞍点。

3) 力收敛判据默认 fmax=0.05 eV/Å。经验上这个量级足以让 QTAIM 描述符稳定，
   再严下去收益很小。

用法：
    python eqv2_relax.py TISHEI.xyz -o out/TISHEI.eqv2.xyz
    python eqv2_relax.py TISHEI.xyz BARQIV.xyz XUYCAV.xyz --outdir out
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.optimize import BFGS, FIRE

WEIGHTS = Path("/localdata/mqh/eqv2-oc20-31m/weights/eq2_31M_ec4_allmd.pt")


def set_max_neighbors(calc, n: int | None) -> int | None:
    """改模型的边截断上限，返回原值。

    OCPCalculator 的构造器**不透传** max_neighbors（这版签名里没这个参数），
    但 EquiformerV2 把它存成实例属性、在 generate_graph 时才读，所以直接改
    模型对象有效。层次是 calc.trainer.model。

    **默认不覆盖（None）**，理由见下：checkpoint 里 max_neighbors=20 是训练
    时的设定，改成别的值等于换了一个输入分布，弛豫出来的几何不再代表「该模型
    的几何」。这个参数只用于敏感性对照。

    顺带记一个量化结果（TISHEI，同一几何）：
        max_neighbors=20  -> 图上 520 条边，E = -13.86722183 eV, |F| = 1.298
        max_neighbors=100 -> 图上 650 条边，E = -11.54422379 eV, |F| = 2.590
    即 ΔE = 2.32 eV。说明这个旋钮不是无关紧要的细节，报告里必须写明取值。
    """
    if n is None:
        return None
    model = getattr(getattr(calc, "trainer", None), "model", None)
    if model is None or not hasattr(model, "max_neighbors"):
        raise SystemExit("找不到带 max_neighbors 的模型对象，"
                         "模型层次可能变了（期望 calc.trainer.model）")
    old = int(model.max_neighbors)
    model.max_neighbors = int(n)
    return old


def make_calc(device: str = "auto",
              max_neighbors: int | None = None):
    """max_neighbors=None 表示沿用 checkpoint 的设定（20），这是默认也是最该用的。"""
    from fairchem.core import OCPCalculator
    if device == "auto":
        try:
            import torch
            device = "gpu" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    calc = OCPCalculator(
        checkpoint_path=str(WEIGHTS),
        cpu=(device == "cpu"),
        seed=0,
        only_output=["energy", "forces"],
    )
    old = set_max_neighbors(calc, max_neighbors)
    if old is not None:
        print(f"[make_calc] max_neighbors: {old} -> {max_neighbors}"
              f"（注意：默认 20 是训练设定，改动即离开训练分布）", flush=True)
    return calc


def in_box(atoms: Atoms, vacuum: float, box: float | None = None) -> Atoms:
    """把分子塞进一个带真空的周期盒子。

    `box` 给定时用固定立方盒——**这是推荐的用法**。原因：如果盒子按分子跨度
    自适应，弛豫过程中分子一收缩盒子就跟着缩，周期边界那部分的数值项随之改变。
    实测 TISHEI 就因为这一点出现「BFGS 收敛了但能量反而升高 0.067 eV」的假象。
    固定盒子之后几何变化不会污染能量，弛豫路径才是干净的。
    """
    out = atoms.copy()
    pos = out.get_positions()
    lo = pos.min(axis=0)
    if box is not None:
        cell = np.full(3, float(box))
    else:
        span = pos.max(axis=0) - lo
        cell = np.maximum(span + 2.0 * vacuum, 8.0)
    out.set_cell(cell)
    out.set_pbc(True)
    out.translate(-lo)                    # 先把最小角挪到原点
    out.translate(cell / 2.0 - out.get_positions().mean(axis=0))
    return out


def kabsch_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """把 b 去旋转去平移对齐到 a，返回对齐后的坐标。"""
    a0 = a - a.mean(axis=0)
    b0 = b - b.mean(axis=0)
    h = a0.T @ b0
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return (rot @ b0.T).T + a.mean(axis=0)


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """去旋转去平移后的 RMSD（Å）。"""
    b2 = kabsch_align(a, b)
    return float(np.sqrt(((a - b2) ** 2).sum(axis=1).mean()))


def relax_one(path: str, outdir: str, fmax: float, steps: int,
              vacuum: float, opt_name: str, calc, device: str,
              box: float | None = None, tag: str = "") -> dict:
    src = read(path)
    src.pbc = False
    src.cell = np.zeros((3, 3))
    start = src.get_positions().copy()

    atoms = in_box(src, vacuum, box)
    atoms.calc = calc

    e0 = float(atoms.get_potential_energy())
    f0 = atoms.get_forces()
    fmax0 = float(np.linalg.norm(f0, axis=1).max())

    opt_cls = {"bfgs": BFGS, "fire": FIRE}[opt_name]
    opt = opt_cls(atoms, logfile=None, maxstep=0.1)
    t0 = time.time()
    opt.run(fmax=fmax, steps=steps)
    dt = time.time() - t0

    e1 = float(atoms.get_potential_energy())
    f1 = atoms.get_forces()
    fmax1 = float(np.linalg.norm(f1, axis=1).max())
    end = atoms.get_positions()

    name = Path(path).stem + tag
    out_xyz = os.path.join(outdir, f"{name}.eqv2.xyz")
    mol = atoms.copy()
    mol.pbc = False
    mol.cell = np.zeros((3, 3))
    write(out_xyz, mol, format="xyz")

    rec = {
        "name": name,
        "source": path,
        "output": out_xyz,
        "n_atoms": len(atoms),
        "n_steps": int(opt.get_number_of_steps()),
        "converged": bool(fmax1 <= fmax),
        "fmax_start_eV_per_A": fmax0,
        "fmax_end_eV_per_A": fmax1,
        "energy_start_eV": e0,
        "energy_end_eV": e1,
        "dE_eV": e1 - e0,
        # 注意：end 是居中后的坐标，start 是原始坐标，直接相减会把整体平移
        # 算成「某个原子位移了 26 Å」。必须先用 Kabsch 对齐再比。
        "displacement_rmsd_A": kabsch_rmsd(start, end),
        "max_atom_displacement_A": float(
            np.linalg.norm(kabsch_align(start, end) - start, axis=1).max()),
        "wall_seconds": round(dt, 1),
        "fmax_target": fmax,
        "opt": opt_name,
        "vacuum_A": vacuum,
        "box_A": box,
        "weights": str(WEIGHTS),
        "device": device,
        # 这个值直接改变能量（20 vs 100 差 2.3 eV），必须落在记录里
        "max_neighbors": int(getattr(
            getattr(getattr(calc, "trainer", None), "model", None),
            "max_neighbors", -1)),
    }
    return rec


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz", nargs="+")
    ap.add_argument("-o", "--output", default=None,
                    help="单文件输出路径（只允许传一个输入）")
    ap.add_argument("--outdir", default="geom_eqv2")
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--vacuum", type=float, default=12.0,
                    help="不给 --box 时按跨度自适应加真空（不推荐）")
    ap.add_argument("--box", type=float, default=30.0,
                    help="固定立方盒边长(Å)。固定盒子才能保证弛豫过程中能量可比")
    ap.add_argument("--opt", default="bfgs", choices=["bfgs", "fire"])
    ap.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"],
                    help="GPU 被别人占满时用 cpu 兜底")
    ap.add_argument("--max-neighbors", type=int, default=None,
                    help="覆盖模型的边截断上限。默认 None = 沿用 checkpoint 的 20"
                         "（训练设定）。只用于敏感性对照，改动即离开训练分布")
    ap.add_argument("--tag", default="",
                    help="输出文件名后缀，用于区分敏感性对照的多次运行")
    args = ap.parse_args(argv[1:])

    if args.output and len(args.xyz) > 1:
        raise SystemExit("-o 只能配一个输入文件；多输入请用 --outdir")

    outdir = args.outdir
    if args.output:
        outdir = os.path.dirname(os.path.abspath(args.output)) or "."
    os.makedirs(outdir, exist_ok=True)

    calc = make_calc(args.device, args.max_neighbors)
    recs = []
    for p in args.xyz:
        rec = relax_one(p, outdir, args.fmax, args.steps,
                        args.vacuum, args.opt, calc, args.device, args.box,
                        args.tag)
        if args.output:
            # 用户点名了路径就搬过去
            os.replace(rec["output"], args.output)
            rec["output"] = os.path.abspath(args.output)
        recs.append(rec)
        print(json.dumps(rec, indent=2, ensure_ascii=False), flush=True)

    summary = os.path.join(outdir, "relax_summary.json")
    old: list = []
    if os.path.exists(summary):
        try:
            old = json.load(open(summary))
        except Exception:
            old = []
    by_name = {r["name"]: r for r in old}
    for r in recs:
        by_name[r["name"]] = r
    with open(summary, "w") as f:
        json.dump(list(by_name.values()), f, indent=1, ensure_ascii=False)
    print(f"\n-> {summary}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
