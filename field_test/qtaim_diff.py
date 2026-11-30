#!/usr/bin/env python3
"""同一套程序、同一套参数，只换几何 —— 比较两次 QTAIM 结果的差异。

这是整个项目的核心对比。与 `qtaim_cmp.py` 的区别：

  qtaim_cmp.py   我们(tmQM+ 几何)  vs  tmQM+ 发布值   → 验证流水线，含程序版本差
  qtaim_diff.py  我们(DFT 几何)    vs  我们(MLIP 几何) → 量「只有几何变了」的效应

为什么要这么分：基线对比已经测出程序之间存在系统差（键临界点 ∇²ρ 偏 0.35%，
金属键偏 4%）。如果直接拿「我们算的 MLIP 几何值」减「tmQM+ 发布值」，这个
0.35~4% 会整块混进差值里，而它跟几何毫无关系。所以参照量必须换成
`我们(DFT 几何)`，两次运行同程序同参数，系统差自动抵消，剩下的才是几何效应。

配对方式：
  - (3,-3) 核临界点：按 `Corresponding nucleus` 的核编号配，两边同原子顺序
  - (3,-1) 键临界点：按 Multiwfn 路径摘要给出的两个核编号配
    注意 (3,-3) 的 CP 编号 ≠ 核编号，中间必须过翻译表
  - 只在一边出现的键要单独列出来 —— 几何变化把某个键临界点抹掉/造出来，
    本身就是结果，不能悄悄跳过

用法：
    python qtaim_diff.py qtaim/tishei_dft.CPprop.txt qtaim/tishei_mlip.CPprop.txt \\
        --geom-ref gauss/TISHEI.xyz --geom-mlip geom_eqv2/TISHEI.eqv2.xyz
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from qtaim_cmp import parse_cp, parse_paths, read_xyz   # noqa: E402

# 这些量跨数量级，用相对变化；其余用绝对变化
RELATIVE = {"density_alpha", "density_beta", "lap_e_density", "e_loc_func",
            "lol", "Lagrangian_K", "Hamiltonian_K", "energy_density",
            "esp_nuc", "esp_e", "esp_total", "det_hessian", "ave_loc_ion_E"}

# 报告里按这个顺序展示，读者最关心 ∇²ρ 和 ρ 的变化
ORDER = ["density_alpha", "lap_e_density", "e_loc_func", "lol", "ave_loc_ion_E",
         "Hamiltonian_K", "Lagrangian_K", "esp_nuc", "esp_e", "det_hessian",
         "ellip_e_dens", "eta", "spin_density", "delta_g_hirsh"]


def kabsch_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """把 b 去旋转、去平移对齐到 a，返回对齐后的坐标。

    为什么必须有这一步：MLIP 几何存在 30 Å 周期盒里（质心被挪到盒心 15,15,15），
    DFT 几何在原点附近。直接相减会把整体平移算成「每个原子都位移了 26 Å」，
    这正是 eqv2_relax.py 里踩过的同一个坑，这里不要再犯。
    """
    a0 = a - a.mean(axis=0)
    b0 = b - b.mean(axis=0)
    h = a0.T @ b0
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return (rot @ b0.T).T + a.mean(axis=0)


def log_path(cpprop: str) -> str:
    """由 CPprop 文件名推 Multiwfn 日志名：xxx.CPprop.txt -> xxx.mwf.clean.txt"""
    base = cpprop[:-len(".CPprop.txt")] if cpprop.endswith(".CPprop.txt") else cpprop
    for cand in (f"{base}.mwf.clean.txt", f"{base}.mwf.log"):
        if os.path.exists(cand):
            return cand
    raise SystemExit(f"找不到 {base}.mwf.clean.txt，键配对需要里面的路径摘要")


def atom_table(cpprop: str) -> dict[int, dict]:
    """核序号 -> 该核临界点的属性。"""
    with open(cpprop) as f:
        cps = parse_cp(f.read())
    return {c["nucleus"]: c for c in cps
            if c["type"] == "(3,-3)" and c["nucleus"]}


def bond_table(cpprop: str, logfile: str) -> tuple[dict[tuple[int, int], dict], list]:
    """(核i,核j) 排序对 -> 键临界点。i/j 是 1-based 核编号。"""
    with open(cpprop) as f:
        cps = parse_cp(f.read())
    with open(logfile, errors="replace") as f:
        paths = parse_paths(f.read())

    # (3,-3) 的 CP 编号不是核编号，必须先建翻译表
    cp2nuc = {c["index"]: c["nucleus"] for c in cps
              if c["type"] == "(3,-3)" and c["nucleus"]}
    out: dict[tuple[int, int], dict] = {}
    unpaired: list[dict] = []
    for c in cps:
        if c["type"] != "(3,-1)":
            continue
        pair = paths.get(c["index"])
        if pair is None:
            unpaired.append(c)
            continue
        a, b = cp2nuc.get(pair[0]), cp2nuc.get(pair[1])
        if a is None or b is None:
            unpaired.append(c)
            continue
        out[(min(a, b), max(a, b))] = c
    return out, unpaired


def bond_len(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(p - q))


def label(syms: list[str], pair: tuple[int, int]) -> str:
    return f"{syms[pair[0]-1]}{pair[0]}-{syms[pair[1]-1]}{pair[1]}"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cpprop_ref", help="DFT 几何算出来的 CPprop")
    ap.add_argument("cpprop_mlip", help="MLIP 几何算出来的 CPprop")
    ap.add_argument("--geom-ref", required=True)
    ap.add_argument("--geom-mlip", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--code", default=None, help="只用于打印标题")
    args = ap.parse_args(argv[1:])

    syms_r, xyz_r = read_xyz(args.geom_ref)
    syms_m, xyz_m = read_xyz(args.geom_mlip)
    if syms_r != syms_m:
        raise SystemExit("两个几何的元素顺序不同，无法逐原子配对")

    a_ref = atom_table(args.cpprop_ref)
    a_mlip = atom_table(args.cpprop_mlip)
    b_ref, un_ref = bond_table(args.cpprop_ref, log_path(args.cpprop_ref))
    b_mlip, un_mlip = bond_table(args.cpprop_mlip, log_path(args.cpprop_mlip))

    code = args.code or os.path.basename(args.geom_ref).split(".")[0]
    print(f"=== {code}：DFT 几何 vs MLIP 几何（同程序同参数，只换坐标）===")
    print(f"  参考几何: {args.geom_ref}")
    print(f"  对比几何: {args.geom_mlip}")
    print(f"  核临界点: 参考 {len(a_ref)} / MLIP {len(a_mlip)}"
          f"（共 {len(syms_r)} 原子）")
    print(f"  键临界点: 参考 {len(b_ref)} / MLIP {len(b_mlip)}"
          f"（未配对上 {len(un_ref)} / {len(un_mlip)}）")

    # ------------------------------------------------ 1. 几何本身变了多少
    xyz_m = kabsch_align(xyz_r, xyz_m)
    d = np.linalg.norm(xyz_m - xyz_r, axis=1)
    print("\n--- 几何变化 ---")
    print(f"  逐原子位移: 中位 {np.median(d):.4f} Å, 最大 {d.max():.4f} Å"
          f"（原子 {int(d.argmax())+1} {syms_r[int(d.argmax())]}）")
    print(f"  RMSD = {np.sqrt((d ** 2).mean()):.4f} Å（已 Kabsch 对齐，不含整体平移/旋转）")
    print(f"  位移 > 0.10 Å 的原子: {int((d > 0.10).sum())} / {len(d)}")

    # ------------------------------------------------ 2. 拓扑是否改变
    only_ref = sorted(set(b_ref) - set(b_mlip))
    only_mlip = sorted(set(b_mlip) - set(b_ref))
    print("\n--- 键临界点拓扑 ---")
    print(f"  两侧都有: {len(set(b_ref) & set(b_mlip))}")
    if only_ref:
        print(f"  只在 DFT 几何出现（MLIP 下消失）{len(only_ref)} 个:")
        for p in only_ref:
            print(f"    {label(syms_r, p):<14} r_DFT = {bond_len(xyz_r[p[0]-1], xyz_r[p[1]-1]):.3f} Å"
                  f"   ρ = {b_ref[p]['props'].get('density_alpha', float('nan')):.4f}")
    if only_mlip:
        print(f"  只在 MLIP 几何出现（DFT 下没有）{len(only_mlip)} 个:")
        for p in only_mlip:
            print(f"    {label(syms_m, p):<14} r_MLIP = {bond_len(xyz_m[p[0]-1], xyz_m[p[1]-1]):.3f} Å"
                  f"   ρ = {b_mlip[p]['props'].get('density_alpha', float('nan')):.4f}")
    if not only_ref and not only_mlip:
        print("  拓扑完全一致，没有键生成/断裂")

    # ------------------------------------------------ 3. 核临界点
    print("\n--- 核临界点（(3,-3)）逐元素 ---")
    common_atoms = sorted(set(a_ref) & set(a_mlip))
    print(f"  {'元素':<6}{'n':>4}  {'量':<20}{'中位相对变化':>13}{'最大相对变化':>13}")
    by_elem: dict[str, list[int]] = defaultdict(list)
    for i in common_atoms:
        by_elem[syms_r[i - 1]].append(i)
    for elem in sorted(by_elem):
        idxs = by_elem[elem]
        for key in ("lap_e_density", "density_alpha", "e_loc_func"):
            vals = []
            for i in idxs:
                vr = a_ref[i]["props"].get(key)
                vm = a_mlip[i]["props"].get(key)
                if vr is None or vm is None or abs(vr) < 1e-12:
                    continue
                vals.append((vm - vr) / vr)
            if vals:
                v = np.array(vals)
                print(f"  {elem:<6}{len(idxs):>4}  {key:<20}"
                      f"{np.median(v)*100:>12.3f}%{np.abs(v).max()*100:>12.3f}%")

    # ------------------------------------------------ 4. 键临界点
    common_bonds = sorted(set(b_ref) & set(b_mlip))
    print(f"\n--- 键临界点（(3,-1)）配对 {len(common_bonds)} 个 ---")
    stats: dict[str, dict] = {}
    for key in ORDER:
        rows = []
        for p in common_bonds:
            vr = b_ref[p]["props"].get(key)
            vm = b_mlip[p]["props"].get(key)
            if vr is None or vm is None:
                continue
            denom = abs(vr) if abs(vr) > 1e-12 else None
            relb = (vm - vr) / denom if denom else None
            rows.append((p, vr, vm, relb))
        if not rows:
            continue
        rels = np.array([r[3] for r in rows if r[3] is not None])
        absd = np.array([abs(r[2] - r[1]) for r in rows])
        if len(rels) == 0:
            # 参照值全为 0（如 spin_density 在闭壳层里恒为 0），相对变化无意义
            stats[key] = {"n": len(rows), "med_rel": float("nan"),
                          "max_rel": float("nan"), "worst": None,
                          "med_abs": float(np.median(absd)),
                          "max_abs": float(absd.max())}
            continue
        stats[key] = {"n": len(rows),
                      "med_rel": float(np.median(rels)),
                      "max_rel": float(rels[np.argmax(np.abs(rels))]),
                      "worst": rows[int(np.argmax(np.abs(rels)))],
                      "med_abs": float(np.median(absd)),
                      "max_abs": float(absd.max())}

    print(f"  {'量':<20}{'n':>4}{'中位相对':>11}{'最大相对':>11}   最大变化所在键")
    for key in ORDER:
        if key not in stats:
            continue
        s = stats[key]
        worst = s["worst"]
        wl = label(syms_r, worst[0]) if worst else "-"
        if s["worst"] is None:
            print(f"  {key:<20}{s['n']:>4}{'-':>11}{'-':>11}"
                  f"   中位|差|={s['med_abs']:.3e}（参照值恒为 0，相对变化无意义）")
            continue
        print(f"  {key:<20}{s['n']:>4}{s['med_rel']*100:>10.3f}%"
              f"{s['max_rel']*100:>10.3f}%   {wl}")

    # ------------------------------------------------ 5. 位移最大的键
    print(f"\n--- 变化最大的 {args.top} 个键（按 |Δ∇²ρ/∇²ρ| 排序）---")
    key = "lap_e_density"
    rows = []
    for p in common_bonds:
        vr = b_ref[p]["props"].get(key)
        vm = b_mlip[p]["props"].get(key)
        if vr is None or vm is None or abs(vr) < 1e-12:
            continue
        rr = (vm - vr) / vr
        dr = (bond_len(xyz_m[p[0]-1], xyz_m[p[1]-1])
              - bond_len(xyz_r[p[0]-1], xyz_r[p[1]-1]))
        rho_r = b_ref[p]["props"].get("density_alpha", float("nan"))
        rho_m = b_mlip[p]["props"].get("density_alpha", float("nan"))
        rows.append((abs(rr), p, dr, vr, vm, rho_r, rho_m, rr))
    rows.sort(reverse=True, key=lambda t: t[0])
    print(f"  {'键':<14}{'Δr (Å)':>9}{'∇²ρ_DFT':>11}{'∇²ρ_MLIP':>11}"
          f"{'Δ∇²ρ':>10}{'Δρ/ρ':>9}")
    for _, p, dr, vr, vm, rho_r, rho_m, rr in rows[:args.top]:
        drho = (rho_m - rho_r) / rho_r * 100 if abs(rho_r) > 1e-12 else float("nan")
        print(f"  {label(syms_r, p):<14}{dr:>+9.3f}{vr:>11.4f}{vm:>11.4f}"
              f"{rr*100:>+9.2f}%{drho:>+8.2f}%")

    # ------------------------------------------------ 6. 按元素对归类
    print("\n--- 按元素对归类：|Δ∇²ρ/∇²ρ| 中位数 ---")
    grp: dict[str, list[float]] = defaultdict(list)
    for p in common_bonds:
        vr = b_ref[p]["props"].get(key)
        vm = b_mlip[p]["props"].get(key)
        if vr is None or vm is None or abs(vr) < 1e-12:
            continue
        e1, e2 = sorted((syms_r[p[0]-1], syms_r[p[1]-1]))
        grp[f"{e1}-{e2}"].append(abs((vm - vr) / vr) * 100)
    for k in sorted(grp, key=lambda x: -len(grp[x])):
        v = np.array(grp[k])
        print(f"  {k:<10} n={len(v):>3}  中位 {np.median(v):>6.2f}%"
              f"  最大 {v.max():>6.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
