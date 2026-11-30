#!/usr/bin/env python3
"""把 Multiwfn 的 CPprop.txt 和 tmQM+ 的参照值配对相减。

为什么必须配对而不是各算各的统计量：我们想知道的是「同一个临界点上，
描述符偏了多少」。一旦错配到别的键上，差值就变成化学差异，不是数值误差。

配对键用「临界点最近的 2 个核」确定 (i,j) 对，和 tmQM+ 的
`extra_feat_bond_indices_qtaim` 直接比。这一步同时是自检：如果键对集合
对不上，说明拓扑分析本身就不一致，后面的数别看。

用法：
    python qtaim_cmp.py CPprop_tishei_orig.txt TISHEI
    python qtaim_cmp.py CPprop_xuycav_orig.txt XUYCAV --geom gauss/XUYCAV.xyz
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF_JSON = os.path.join(HERE, "ref", "ref_full.json")
GEOM_DIR = os.path.join(HERE, "gauss")

# CPprop.txt 的标签 -> tmQM+ 的列名后缀
FIELD_MAP = {
    "Density of Alpha electrons": "density_alpha",
    "Density of Beta electrons": "density_beta",
    "Spin density of electrons": "spin_density",
    "Lagrangian kinetic energy G(r)": "Lagrangian_K",
    "Hamiltonian kinetic energy K(r)": "Hamiltonian_K",
    "Energy density E(r) or H(r)": "energy_density",
    "Laplacian of electron density": "lap_e_density",
    "Electron localization function (ELF)": "e_loc_func",
    "Localized orbital locator (LOL)": "lol",
    "Average local ionization energy (ALIE)": "ave_loc_ion_E",
    "Delta-g (under promolecular approximation)": "delta_g_promolecular",
    "Delta-g (under Hirshfeld partition)": "delta_g_hirsh",
    "ESP from nuclear charges": "esp_nuc",
    "ESP from electrons": "esp_e",
    "Total ESP": "esp_total",
    "Norm of gradient": "grad_norm",
    "Determinant of Hessian": "det_hessian",
    "Ellipticity of electron density": "ellip_e_dens",
    "eta index": "eta",
}

# 这些量跨数量级，看相对误差才有意义；其余看绝对误差
RELATIVE = {"density_alpha", "density_beta", "lap_e_density", "e_loc_func",
            "lol", "Lagrangian_K", "Hamiltonian_K", "energy_density",
            "esp_nuc", "esp_e", "esp_total", "det_hessian", "ave_loc_ion_E"}


def parse_number(tok: str) -> float | None:
    try:
        return float(tok)
    except ValueError:
        return None


def parse_cp(text: str) -> list[dict]:
    """按 `----------------   CP  N,  Type (3,-3)   ----------------` 切块。"""
    cps: list[dict] = []
    cur: dict | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        # 表头行前面有一个前导空格，必须先 strip 再判 startswith
        if line.strip().startswith("----------------") and "CP" in line and "Type" in line:
            if cur is not None:
                cps.append(cur)
            # 形如: ----------------   CP     1,     Type (3,-3)   ----------------
            # 注意不能用 replace("-", " ").split() 再取词：(3,-3) 里的负号会被
            # 一起替换掉，导致 type 变成 "(3,"。老老实实用正则。
            m = re.search(r"CP\s+(\d+)\s*,\s*Type\s+\((3,[+-]?\d+)\)", line)
            idx = int(m.group(1)) if m else None
            type_ = f"({m.group(2)})" if m else None
            cur = {"index": idx, "type": type_, "props": {}, "eig": None,
                   "nucleus": None, "pos_ang": None, "trace": None}
            continue
        if cur is None:
            continue

        if line.startswith(" Corresponding nucleus:"):
            # " Corresponding nucleus:    23(H )"
            body = line.split(":", 1)[1].strip()
            num = body.split("(")[0].strip()
            cur["nucleus"] = int(num) if num.isdigit() else None
            continue

        if line.startswith(" Position (Angstrom):"):
            vals = [parse_number(t) for t in line.split(":")[1].split()]
            if len(vals) == 3 and all(v is not None for v in vals):
                cur["pos_ang"] = np.array(vals, dtype=float)
            continue

        if line.startswith(" Eigenvalues of Hessian:"):
            vals = [parse_number(t) for t in line.split(":")[1].split()]
            vals = [v for v in vals if v is not None]
            if len(vals) == 3:
                cur["eig"] = vals
            continue

        if line.startswith(" Total:") and cur.get("trace") is None:
            v = parse_number(line.split(":")[1].split()[0])
            if v is not None:
                cur["trace"] = v
            continue

        for label, key in FIELD_MAP.items():
            if line.startswith(f" {label}:"):
                tok = line.split(":", 1)[1].split()
                v = parse_number(tok[0]) if tok else None
                if v is not None:
                    cur["props"][key] = v
                break

    if cur is not None:
        cps.append(cur)
    return cps


def parse_paths(text: str) -> dict[int, tuple[int, int]]:
    """从 Multiwfn 日志的路径摘要里读「键临界点连的是哪两个核」。

    摘要长这样（选项 8 生成路径、选项 0 打印）：
        Path    1,    CP:   27 (3,-1) --> CP:    1 (3,-3)
        Path    2,    CP:   27 (3,-1) --> CP:    3 (3,-3)
    每个 (3,-1) 正好两条路径，指向两个 (3,-3)。这里 (3,-3) 的编号就是核编号。
    这是 Multiwfn 自己算出来的拓扑连通性，比任何几何启发式都可靠。
    """
    pat = re.compile(r"CP:\s*(\d+)\s+\(3,-1\)\s*-->\s*CP:\s*(\d+)\s+\(3,-3\)")
    acc: dict[int, list[int]] = defaultdict(list)
    for line in text.splitlines():
        m = pat.search(line)
        if m:
            acc[int(m.group(1))].append(int(m.group(2)))
    out: dict[int, tuple[int, int]] = {}
    for cp, nucs in acc.items():
        uniq = sorted(set(nucs))
        if len(uniq) == 2:
            out[cp] = (uniq[0], uniq[1])
    return out


def read_xyz(path: str) -> tuple[list[str], np.ndarray]:
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]
    n = int(lines[0].split()[0])
    syms, xyz = [], []
    for ln in lines[2:2 + n]:
        p = ln.split()
        syms.append(p[0])
        xyz.append([float(p[1]), float(p[2]), float(p[3])])
    return syms, np.asarray(xyz, dtype=float)


def assign_pair(pos: np.ndarray, xyz: np.ndarray,
                max_perp: float = 0.8) -> tuple[int, int]:
    """判断键临界点落在哪两个核之间的键径上（1-based，索引排序）。

    试过三种判据，前两种都会错，记在这里免得重走：

    1) 「最近的 2 个核」——错。TISHEI 的 Cl3-H22 临界点（3.163 Å 的 Cl···H
       弱接触）离 H21 只有 1.661 Å，比离 Cl3 的 1.880 Å 还近，会被误判成
       H21-H22（那是个 1.789 Å 的完全不同的接触）。

    2) 「∠(A-BCP-B) 最接近 180°」——也错。远处的原子对可以偶然共线，
       实测会配出 Cl4-H25 (7.794 Å)、C10-H16 (4.820 Å) 这种荒谬的键。

    3) 现在这个：临界点必须**贴在** A-B 线段上——投影参数 t 在段内，
       且到线段的垂直距离足够小。取垂直距离最小的那一对。
       同一个临界点：H21-H22 的垂直距离 1.20 Å，Cl3-H22 只有 0.345 Å。
    """
    n = len(xyz)
    best = None            # (perp, i, j)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = xyz[i], xyz[j]
            ab = b - a
            nab = float(np.linalg.norm(ab))
            if nab < 1e-6:
                continue
            t = float(np.dot(pos - a, ab) / (nab * nab))
            if not (0.05 < t < 0.95):      # 必须落在两点之间
                continue
            foot = a + t * ab
            perp = float(np.linalg.norm(pos - foot))
            if perp > max_perp:
                continue
            if best is None or perp < best[0]:
                best = (perp, i + 1, j + 1)

    if best is None:
        # 弱接触的键径常常弯得厉害，垂直距离超阈值。退回共线性 + 距离和最小。
        best2 = None
        for i in range(n):
            for j in range(i + 1, n):
                a = xyz[i] - pos
                b = xyz[j] - pos
                na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
                if na < 1e-9 or nb < 1e-9:
                    continue
                cosv = float(np.dot(a, b) / (na * nb))
                ang = float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))
                if ang < 120.0:
                    continue
                score = na + nb
                if best2 is None or score < best2[0]:
                    best2 = (score, i + 1, j + 1)
        if best2 is not None:
            return (min(best2[1], best2[2]), max(best2[1], best2[2]))
        d = np.linalg.norm(xyz - pos[None, :], axis=1)
        two = np.argsort(d)[:2]
        return tuple(sorted(int(i) + 1 for i in two))  # type: ignore[return-value]
    return (min(best[1], best[2]), max(best[1], best[2]))


def fmt(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) < 1e-3 or abs(v) >= 1e5:
        return f"{v:+.3e}"
    return f"{v:+.5f}"


def compare(mine: dict, ref: dict, tag: str, kind: str, rel: bool) -> None:
    print(f"  {tag:<26}", end="")
    print(f" {fmt(mine):>13} {fmt(ref):>13} {fmt(mine - ref):>13}", end="")
    if rel and ref != 0:
        print(f" {(mine - ref) / ref * 100:>9.3f}%")
    else:
        print(f" {'-':>10}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cpprop")
    ap.add_argument("code")
    ap.add_argument("--geom", default=None)
    ap.add_argument("--top", type=int, default=8, help="每类量打印前 N 行明细")
    ap.add_argument("--paths", default=None,
                    help="Multiwfn 日志（含路径摘要）。默认由 cpprop 文件名推导")
    args = ap.parse_args(argv[1:])

    code = args.code
    with open(REF_JSON) as f:
        ref_all = json.load(f)
    if code not in ref_all:
        raise SystemExit(f"{code} 不在 {REF_JSON}")
    ref = ref_all[code]

    geom = args.geom or os.path.join(GEOM_DIR, f"{code}.xyz")
    syms, xyz = read_xyz(geom)

    with open(args.cpprop) as f:
        cps = parse_cp(f.read())

    print(f"=== {code} ===")
    print(f"几何: {geom}  ({len(syms)} 原子)")
    print(f"Multiwfn 临界点: {len(cps)} 个"
          f"  (3,-3)={sum(1 for c in cps if c['type'] == '(3,-3)')}"
          f"  (3,-1)={sum(1 for c in cps if c['type'] == '(3,-1)')}"
          f"  (3,+1)={sum(1 for c in cps if c['type'] == '(3,+1)')}")

    # ---------------- 原子临界点 ----------------
    ref_atom = ref["atom"]
    n_atoms = len(ref_atom["lap_e_density"])
    # tmQM+ 的 bond_indices 是 0-based（实测 TISHEI 26 原子取值 0..25），
    # 而 Multiwfn / 我们的 assign_pair 是 1-based，这里统一抬到 1-based。
    ref_pairs = {tuple(sorted(int(x) + 1 for x in p)) for p in ref["bond_indices"]}
    # 1-based 键对 -> 参照列里的位置，避免每次 list.index 走 O(n)
    pair_to_k = {tuple(sorted(int(x) + 1 for x in p)): k
                 for k, p in enumerate(ref["bond_indices"])}

    ncp = {}
    for c in cps:
        if c["type"] == "(3,-3)" and c["nucleus"]:
            ncp[c["nucleus"]] = c
    # (3,-3) 的 CP 编号不等于核编号！实测 TISHEI 的 CP 1 对应核 23。
    # 路径摘要里给的是 CP 编号，必须过这张翻译表才能回到原子序号。
    cp_idx_to_nucleus = {c["index"]: c["nucleus"] for c in cps
                         if c["type"] == "(3,-3)" and c["nucleus"]}
    print(f"核临界点覆盖: 我们 {len(ncp)} / 参照 {n_atoms}")

    print("\n--- 原子核临界点（(3,-3)）---")
    rows = defaultdict(list)
    for i in range(1, n_atoms + 1):
        c = ncp.get(i)
        if c is None:
            continue
        for key, series in ref_atom.items():
            rv = series[i - 1]
            mv = c["props"].get(key)
            if mv is None:
                continue
            rows[key].append((i, mv, rv))
    print(f"  {'量':<26} {'我们':>13} {'参照':>13} {'差':>13} {'相对':>10}")
    ordered = sorted(rows, key=lambda k: -len(rows[k]))
    for key in ordered:
        rec = rows[key]
        diffs = np.array([m - r for _, m, r in rec])
        scale = np.array([abs(r) for _, _, r in rec])
        med_abs = np.median(scale)
        if key in RELATIVE and med_abs > 0:
            rel = np.median(np.abs(diffs) / np.maximum(scale, 1e-300)) * 100
            print(f"  {key:<26} {'':>13} {'':>13} "
                  f"中位|差|={np.median(np.abs(diffs)):.3e}  中位相对={rel:.3f}%  n={len(rec)}")
        else:
            print(f"  {key:<26} {'':>13} {'':>13} "
                  f"中位|差|={np.median(np.abs(diffs)):.3e}  最大|差|={np.max(np.abs(diffs)):.3e}  n={len(rec)}")
    # 抽第一个原子看明细
    if ncp:
        i0 = sorted(ncp)[0]
        c = ncp[i0]
        print(f"\n  明细（原子 {i0} {syms[i0-1]}）:")
        for key in ordered:
            if i0 - 1 < len(ref_atom.get(key, [])):
                mv = c["props"].get(key)
                if mv is not None:
                    compare(mv, ref_atom[key][i0 - 1], key, "atom", key in RELATIVE)

    # ---------------- 键临界点 ----------------
    print("\n--- 键临界点（(3,-1)）---")
    # 优先用 Multiwfn 的路径摘要做配对；拿不到才退回几何启发式
    paths_file = args.paths
    if paths_file is None:
        guess = args.cpprop.replace(".CPprop.txt", ".mwf.clean.txt")
        paths_file = guess if os.path.exists(guess) else None
    cp_to_nuclei: dict[int, tuple[int, int]] = {}
    if paths_file and os.path.exists(paths_file):
        with open(paths_file, errors="replace") as f:
            cp_to_nuclei = parse_paths(f.read())
        print(f"配对依据: {os.path.basename(paths_file)} 的路径摘要"
              f"（{len(cp_to_nuclei)} 个键临界点有明确端点）")
    else:
        print("配对依据: 几何启发式（未找到路径摘要，结果可能有个别错配）")

    bcp = {}
    unmatched_mine = []
    for c in cps:
        if c["type"] != "(3,-1)" or c["pos_ang"] is None:
            continue
        pair = cp_to_nuclei.get(c["index"])
        if pair is not None:
            # 路径摘要给的是 (3,-3) 的 CP 编号，翻译成原子序号
            a, b = (cp_idx_to_nucleus.get(pair[0]), cp_idx_to_nucleus.get(pair[1]))
            pair = (min(a, b), max(a, b)) if a and b else None
        if pair is None:
            pair = assign_pair(np.asarray(c["pos_ang"]), xyz)
        if pair in ref_pairs:
            bcp[pair] = c
        else:
            unmatched_mine.append((pair, c["pos_ang"]))
    missing = sorted(ref_pairs - set(bcp))
    print(f"配对成功: {len(bcp)} / 参照 {len(ref_pairs)}")
    if unmatched_mine:
        print(f"我们多出来的临界点（参照里无此键）: {len(unmatched_mine)}")
        for pair, pos in unmatched_mine[:5]:
            a, b = pair
            d = np.linalg.norm(xyz[a - 1] - xyz[b - 1])
            print(f"   {syms[a-1]}{a}-{syms[b-1]}{b}  键长 {d:.3f} Å")
    if missing:
        print(f"参照有但我们没找到的键: {len(missing)}")
        for a, b in missing[:5]:
            d = np.linalg.norm(xyz[a - 1] - xyz[b - 1])
            print(f"   {syms[a-1]}{a}-{syms[b-1]}{b}  键长 {d:.3f} Å")

    ref_bond = ref["bond"]
    print(f"\n  {'量':<26} {'我们':>13} {'参照':>13} {'差':>13} {'相对':>10}")
    bond_rows = defaultdict(list)
    for pair, c in bcp.items():
        k = pair_to_k[pair]
        for key, series in ref_bond.items():
            if k >= len(series):
                continue
            mv = c["props"].get(key)
            if mv is None:
                continue
            bond_rows[key].append((pair, mv, series[k]))

    summary = {}
    for key in sorted(bond_rows, key=lambda k: -len(bond_rows[k])):
        rec = bond_rows[key]
        diffs = np.array([m - r for _, m, r in rec])
        scale = np.array([abs(r) for _, _, r in rec])
        med_abs = np.median(scale)
        if key in RELATIVE and med_abs > 0:
            rel = np.median(np.abs(diffs) / np.maximum(scale, 1e-300)) * 100
            summary[key] = (float(np.median(np.abs(diffs))), float(rel))
            print(f"  {key:<26} {'':>13} {'':>13} "
                  f"中位|差|={np.median(np.abs(diffs)):.3e}  中位相对={rel:.4f}%  n={len(rec)}")
        else:
            summary[key] = (float(np.median(np.abs(diffs))), None)
            print(f"  {key:<26} {'':>13} {'':>13} "
                  f"中位|差|={np.median(np.abs(diffs)):.3e}  最大|差|={np.max(np.abs(diffs)):.3e}  n={len(rec)}")

    # 只打印绝对偏差最大的几个键，便于肉眼验证
    if bcp:
        print(f"\n  逐键明细（按 |Δ∇²ρ| 排序，前 {args.top} 个）:")
        ranked = sorted(bcp.items(),
                        key=lambda kv: -abs(ref_bond["lap_e_density"][pair_to_k[kv[0]]]
                                            - kv[1]["props"].get("lap_e_density", 0.0)))
        for pair, c in ranked[:args.top]:
            k = pair_to_k[pair]
            a, b = pair
            d = np.linalg.norm(xyz[a - 1] - xyz[b - 1])
            print(f"   {syms[a-1]}{a}-{syms[b-1]}{b} (d={d:.3f} Å)")
            for key in ("lap_e_density", "ellip_e_dens", "e_loc_func",
                        "lol", "eta", "density_alpha", "Hamiltonian_K"):
                if key in c["props"] and key in ref_bond:
                    compare(c["props"][key], ref_bond[key][k], key, "bond", key in RELATIVE)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
