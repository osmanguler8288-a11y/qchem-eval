#!/usr/bin/env python3
"""构建 Ziegler-Natta 内给电子体 / TiCl4 加合物的初始几何（本地运行，需 rdkit + numpy）。

设计原则
--------
参考组和待测组必须从**同一个初始几何**出发：
  - 参考组：Gaussian DFT 优化
  - 待测组：EqV2 + BFGS 优化
否则两条路径落到不同的局部极小，差异里就混进了"起点不同"这个无关变量。

配位几何怎么搭
--------------
第一版是"先把给电子体摆好，再按 Ti-O 键长找 Ti 的位置"，结果全错：
柔性给电子体（己二酸二甲酯、1,3-二甲氧基丙烷）在自由构象下两个氧相距
4.5~10 A，根本没有螯合，硬放 Ti 就得到 4.4 A 的假 Ti-O 距离。

改成反过来做：**先钉死 Ti 和配位氧的坐标，再让给电子体绕过去**。
RDKit 的 EmbedMolecule(coordMap=...) 支持指定若干原子的绝对坐标，正好用。
这样 Ti-O 键长和 O-Ti-O 键角在起点就是精确的，剩下的是让分子自己找合理构象。

Cl 的摆位
---------
  - 单齿（单酯）：三角双锥，Cl 反位 + 三个赤道，赤道面与 Ti-O 轴垂直。
  - 双齿（二酯/二醚）：八面体，O 顺式占两位（O-Ti-O ~78 度），
    两个 Cl 反位，另两个在 O-Ti-O 平面法向上。
摆完之后做一次排斥势松弛，把 Cl 从给电子体身上推开——第一版就有个
Cl 距离给电子体碳只有 1.45 A，这种起点送进 BFGS 会直接炸。

用法
----
    python build_mols.py outdir
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

# ---------------------------------------------------------------- 体系定义

SYSTEMS = [
    # name, SMILES, 配位模式, 说明
    ("01_TiCl4",  None,                             "none", "裸 TiCl4，基线自检"),
    ("02_EtOAc",  "CCOC(C)=O",                      "mono", "乙酸乙酯，单酯基准"),
    ("03_DMP",    "COC(=O)c1ccccc1C(=O)OC",         "bi",   "邻苯二甲酸二甲酯，芳香二酯（ZN 内给电子体主家族）"),
    ("04_DMA",    "COC(=O)CCCCC(=O)OC",             "bi",   "己二酸二甲酯，脂肪二酯"),
    ("05_DMPROP", "COCCCOC",                        "bi",   "1,3-二甲氧基丙烷，脂肪二醚"),
    ("06_BMMF",   "COCC1(COC)c2ccccc2-c2ccccc12",   "bi",   "9,9-双(甲氧基甲基)芴，芳香二醚（经典 ZN 给电子体）"),
]

TICL = 2.25        # Ti-Cl, A
TIO = 2.15         # Ti-O 配位键, A
OTO = 78.0         # 双齿 O-Ti-O 角, deg
CLASH_R0 = 2.95    # 排斥势参考距离, A
CLASH_ITERS = 2500

SMARTS_CARBONYL = "[OX1]=[CX3]"
SMARTS_ETHER = "[OX2]([#6])[#6]"


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError("zero vector")
    return v / n


def pick_oxygens(mol: Chem.Mol, mode: str) -> list[int]:
    """按配位模式挑真正去配位的氧。酯类走羰基氧，醚类走醚氧。"""
    order = (SMARTS_CARBONYL, SMARTS_ETHER) if mode == "bi" else (SMARTS_CARBONYL, SMARTS_ETHER)
    need = 2 if mode == "bi" else 1
    for smarts in order:
        hits = mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))
        if len(hits) >= need:
            return [h[0] for h in hits[:need]]
    raise RuntimeError("找不到足够的配位氧")


def target_o_positions(mode: str) -> list[np.ndarray]:
    """Ti 放在原点时，配位氧应该在哪儿（给电子体一侧取 +z）。"""
    if mode == "mono":
        return [np.array([0.0, 0.0, TIO])]
    half = math.radians(OTO) / 2.0
    r, z = TIO * math.sin(half), TIO * math.cos(half)
    return [np.array([r, 0.0, z]), np.array([-r, 0.0, z])]


def embed_with_pinned_oxygens(mol: Chem.Mol, o_idx: list[int], targets: list[np.ndarray],
                              seed: int = 42) -> np.ndarray:
    """把配位氧钉在目标坐标上，让分子自己找构象。"""
    coord_map = {i: Point3D(*map(float, t)) for i, t in zip(o_idx, targets)}

    last_err = None
    for attempt in range(12):
        params = AllChem.ETKDGv3()
        params.randomSeed = seed + attempt * 17
        params.useRandomCoords = attempt >= 4   # 多次失败后退到随机坐标
        params.SetCoordMap(coord_map)           # RDKit 2024+ 起改走 EmbedParameters
        work = Chem.Mol(mol)
        rc = AllChem.EmbedMolecule(work, params)
        if rc != 0:
            last_err = f"embed rc={rc}"
            continue

        # 有 MMFF 参数就带位置约束轻优化，避免钉住的氧被拉走
        if AllChem.MMFFHasAllMoleculeParams(work):
            try:
                props = AllChem.MMFFGetMoleculeProperties(work)
                ff = AllChem.MMFFGetMoleculeForceField(work, props)
                for i in o_idx:
                    ff.MMFFAddPositionConstraint(i, 0.0, 1000.0)
                ff.Minimize(maxIts=800)
            except Exception:  # 约束接口在旧版本上不一定有
                pass

        conf = work.GetConformer()
        crd = np.array([list(conf.GetAtomPosition(i)) for i in range(work.GetNumAtoms())])
        dev = max(np.linalg.norm(crd[i] - t) for i, t in zip(o_idx, targets))
        if dev < 0.35:
            return crd
        last_err = f"氧偏离约束 {dev:.2f} A"
    raise RuntimeError(f"带约束的构象生成失败：{last_err}")


def cl_directions(mode: str, targets: list[np.ndarray]) -> list[np.ndarray]:
    """从 Ti（原点）指向 4 个 Cl 的单位向量。"""
    if mode == "none":
        return [unit(np.array(d, dtype=float)) for d in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])]
    u = [unit(t) for t in targets]
    if mode == "mono":
        u1 = u[0]
        helper = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(helper, u1)) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        e1 = unit(np.cross(u1, helper))
        e2 = np.cross(u1, e1)
        dirs = [-u1]
        for k in range(3):
            a = 2.0 * math.pi * k / 3.0
            dirs.append(unit(math.cos(a) * e1 + math.sin(a) * e2))
        return dirs
    w = unit(np.cross(u[0], u[1]))
    return [-u[0], -u[1], w, -w]


def relieve_clash(dirs: list[np.ndarray], donor: np.ndarray) -> list[np.ndarray]:
    """在半径固定的球面上推开 Cl，只保留排斥项。"""
    X = np.array(dirs, dtype=float)
    r0 = CLASH_R0
    for _ in range(CLASH_ITERS):
        P = TICL * X
        g = np.zeros_like(X)
        # Cl - 给电子体原子
        for a in range(len(X)):
            d = P[a] - donor
            r = np.linalg.norm(d, axis=1)
            r = np.maximum(r, 1e-3)
            coef = -12.0 * r0 ** 12 / r ** 14
            g[a] += (coef[:, None] * d).sum(axis=0)
        # Cl - Cl
        for a in range(len(X)):
            for b in range(len(X)):
                if a == b:
                    continue
                d = P[a] - P[b]
                r = max(float(np.linalg.norm(d)), 1e-3)
                g[a] += -12.0 * r0 ** 12 / r ** 14 * d
        # 投影到球面切向，按方向归一化后走固定步长
        g = g - (g * X).sum(axis=1, keepdims=True) * X
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        gn[gn < 1e-12] = 1.0
        X = X - 0.05 * (g / gn)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return [x for x in X]


def write_xyz(path: Path, symbols: list[str], coords: np.ndarray, comment: str) -> None:
    lines = [str(len(symbols)), comment]
    for s, c in zip(symbols, coords):
        lines.append(f"{s:2s} {c[0]:14.8f} {c[1]:14.8f} {c[2]:14.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_system(smiles: str | None, mode: str):
    if smiles is None:
        syms = ["Ti"] + ["Cl"] * 4
        crd = np.array([np.zeros(3)] + [TICL * d for d in cl_directions("none", [])])
        return syms, crd

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    o_idx = pick_oxygens(mol, mode)
    targets = target_o_positions(mode)
    donor = embed_with_pinned_oxygens(mol, o_idx, targets)

    dirs = cl_directions(mode, targets)
    dirs = relieve_clash(dirs, donor)

    syms = [a.GetSymbol() for a in mol.GetAtoms()] + ["Ti"] + ["Cl"] * 4
    crd = np.vstack([donor, np.zeros((1, 3)), np.array([TICL * d for d in dirs])])
    return syms, crd


def report(syms: list[str], crd: np.ndarray) -> str:
    at = np.array(syms)
    ti = np.where(at == "Ti")[0][0]
    cl = np.where(at == "Cl")[0]
    ox = np.where(at == "O")[0]
    d = np.linalg.norm(crd[:, None, :] - crd[None, :, :], axis=-1)
    np.fill_diagonal(d, 99.0)
    parts = [f"min={d.min():.3f}"]
    tio = [np.linalg.norm(crd[o] - crd[ti]) for o in ox]
    parts.append("Ti-O=" + ("/".join(f"{x:.2f}" for x in sorted(tio)[:2]) if tio else "-"))
    parts.append("Ti-Cl=" + "/".join(f"{np.linalg.norm(crd[c]-crd[ti]):.2f}" for c in cl))
    rest = [j for j in range(len(syms)) if at[j] not in ("Ti", "Cl")]
    if rest:
        parts.append(f"Cl..donor={min(np.linalg.norm(crd[c]-crd[j]) for c in cl for j in rest):.2f}")
    ang = []
    for i in range(4):
        for j in range(i + 1, 4):
            v1, v2 = crd[cl[i]] - crd[ti], crd[cl[j]] - crd[ti]
            ang.append(math.degrees(math.acos(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2))))
    parts.append(f"Cl-Ti-Cl={min(ang):.1f}~{max(ang):.1f}")
    if len(ox) >= 2:
        cand = sorted(ox, key=lambda o: np.linalg.norm(crd[o] - crd[ti]))[:2]
        v1, v2 = crd[cand[0]] - crd[ti], crd[cand[1]] - crd[ti]
        parts.append(f"O-Ti-O={math.degrees(math.acos(np.dot(v1,v2)/np.linalg.norm(v1)/np.linalg.norm(v2))):.1f}")
    return "  ".join(parts)


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else Path("../mols")
    out.mkdir(parents=True, exist_ok=True)
    for name, smiles, mode, note in SYSTEMS:
        syms, crd = build_system(smiles, mode)
        write_xyz(out / f"{name}.xyz", syms, crd, f"{name} | {mode} | {note}")
        print(f"{name:12s} {len(syms):3d} atoms  {report(syms, crd)}")
    print(f"\n写入 {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
