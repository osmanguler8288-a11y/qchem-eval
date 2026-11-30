#!/usr/bin/env python3
"""把散落的 QTAIM 产物压成一张可重复生成的评测表。

为什么要有这一层：到 2026-11-27 为止，结论散在 qtaim_diff 的 stdout、sens.py
的打印、relax_summary.json 里，没法做统计、没法给模型、也没法回答"这批样本里
有几个是不可靠的"。评测的第一步不是加样本，是先把已有样本变成表。

设计约束：
  - **唯一入口**：所有输出都由 eval_config.json + 本脚本生成，禁止手改 CSV。
  - **一条记录一个描述符**（长表），因为下游要按描述符分组统计，宽表做不到。
  - **拓扑变化单独成类**（status=lost/new），不当作"偏差很大"——它没有数值，
    是定义域问题，混进回归会污染标签。
  - 严重度阈值放在 config 里，因为现在这套是拍的，等 tmQM+ Low/Mid 的分布
    标定完要换掉。

用法：
    python eval_table.py                  # 读 eval_config.json，写 eval_out/
    python eval_table.py --config x.json --outdir y/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np

import qtaim_diff as qd
from qtaim_cmp import read_xyz

HERE = os.path.dirname(os.path.abspath(__file__))

# 键级要输出的描述符：核心 7 个 + 椭圆度（已知极敏感，留着当反例）
BOND_DESCRIPTORS = [
    "density_alpha", "lap_e_density", "e_loc_func", "lol",
    "ave_loc_ion_E", "Hamiltonian_K", "Lagrangian_K",
    "esp_nuc", "esp_e", "det_hessian", "ellip_e_dens", "eta", "delta_g_hirsh",
]
ATOM_DESCRIPTORS = ["density_alpha", "lap_e_density", "e_loc_func", "lol",
                    "ave_loc_ion_E"]

# labels.csv 只放这三类：决策层真正会用到的
LABEL_DESCRIPTORS = ["density_alpha", "lap_e_density", "e_loc_func"]

WIDE_BONDS = ["density_alpha", "lap_e_density", "e_loc_func", "lol",
              "ave_loc_ion_E", "Hamiltonian_K", "ellip_e_dens"]

HA2KCAL = 627.5094740631


def elem_pair(syms, pair):
    return "-".join(sorted([syms[pair[0] - 1], syms[pair[1] - 1]]))


def rel_dev(v_ref, v_mlip, min_abs):
    """相对偏差。分母太小时返回 None —— 否则会得到 -99999% 这种假信号。"""
    if v_ref is None or v_mlip is None:
        return None
    if abs(v_ref) < min_abs:
        return None
    return (v_mlip - v_ref) / v_ref


def severity(rd, min_abs, thr):
    """ok / border / bad；rd 为 None（分母太小）时只看绝对变化，这里退回 border。"""
    if rd is None:
        return "border"
    a = abs(rd)
    if a < thr["rel_ok_below"]:
        return "ok"
    if a < thr["rel_bad_from"]:
        return "border"
    return "bad"


def fnum(x, nd=6):
    if x is None:
        return ""
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return ""
    return f"{x:.{nd}f}"


def build_run(run, protocol, thr):
    ref, mlip = run["ref"], run["mlip"]
    syms_r, xyz_r = read_xyz(ref["xyz"])
    syms_m, xyz_m = read_xyz(mlip["xyz"])
    if syms_r != syms_m:
        raise SystemExit(f"{run['run_id']}: 两个几何元素顺序不同")

    xyz_m = qd.kabsch_align(xyz_r, xyz_m)
    disp = np.linalg.norm(xyz_m - xyz_r, axis=1)

    a_ref = qd.atom_table(ref["cpprop"])
    a_mlip = qd.atom_table(mlip["cpprop"])
    b_ref, _ = qd.bond_table(ref["cpprop"], qd.log_path(ref["cpprop"]))
    b_mlip, _ = qd.bond_table(mlip["cpprop"], qd.log_path(mlip["cpprop"]))

    paired = sorted(set(b_ref) & set(b_mlip))
    lost = sorted(set(b_ref) - set(b_mlip))
    new = sorted(set(b_mlip) - set(b_ref))

    base = {
        "run_id": run["run_id"], "mol_id": run["mol_id"],
        "n_atoms": len(syms_r), "max_neighbors": run["max_neighbors"],
        "geom_tag": run.get("geom_tag", ""),
    }

    mol = dict(base)
    mol.update({
        "geom_rmsd_A": fnum(float(np.sqrt((disp ** 2).mean())), 4),
        "geom_med_disp_A": fnum(float(np.median(disp)), 4),
        "geom_max_disp_A": fnum(float(disp.max()), 4),
        "n_disp_gt_0p1A": int((disp > 0.1).sum()),
        "e_ref_ha": fnum(ref.get("energy_ha"), 8),
        "e_mlip_ha": fnum(mlip.get("energy_ha"), 8),
        "de_ha": fnum((mlip["energy_ha"] - ref["energy_ha"])
                      if ref.get("energy_ha") is not None and mlip.get("energy_ha") is not None
                      else None, 8),
        "de_kcal": fnum((mlip["energy_ha"] - ref["energy_ha"]) * HA2KCAL
                        if ref.get("energy_ha") is not None and mlip.get("energy_ha") is not None
                        else None, 4),
        "n_bcp_ref": len(b_ref), "n_bcp_mlip": len(b_mlip),
        "n_bcp_paired": len(paired), "n_bcp_lost": len(lost), "n_bcp_new": len(new),
        "topology_changed": int(bool(lost or new)),
        "n_atom_cp_ref": len(a_ref), "n_atom_cp_mlip": len(a_mlip),
    })

    # ---------------- 键级长表
    bond_rows = []
    for status, pairs, src_a, src_b, which in (
        ("paired", paired, b_ref, b_mlip, None),
        ("lost", lost, b_ref, None, "ref"),
        ("new", new, None, b_mlip, "mlip"),
    ):
        for p in pairs:
            c_ref = b_ref.get(p) if status != "new" else None
            c_mlip = b_mlip.get(p) if status != "lost" else None
            ra = qd.bond_len(xyz_r[p[0] - 1], xyz_r[p[1] - 1])
            rb = qd.bond_len(xyz_m[p[0] - 1], xyz_m[p[1] - 1])
            row_base = dict(base)
            row_base.update({
                "bond": qd.label(syms_r, p), "elem_pair": elem_pair(syms_r, p),
                "status": status, "r_ref_A": fnum(ra, 4), "r_mlip_A": fnum(rb, 4),
                "dr_A": fnum(rb - ra, 4),
            })
            for desc in BOND_DESCRIPTORS:
                vr = c_ref["props"].get(desc) if c_ref else None
                vm = c_mlip["props"].get(desc) if c_mlip else None
                rd = rel_dev(vr, vm, thr["min_abs_value_for_rel"])
                rec = dict(row_base)
                rec.update({
                    "descriptor": desc,
                    "value_ref": fnum(vr), "value_mlip": fnum(vm),
                    "abs_dev": fnum((vm - vr) if vr is not None and vm is not None else None),
                    "rel_dev": fnum(rd),
                    "severity": severity(rd, thr["min_abs_value_for_rel"], thr)
                    if status == "paired" else f"{status}_bond",
                })
                bond_rows.append(rec)

    # ---------------- 原子级长表
    atom_rows = []
    for i in sorted(set(a_ref) & set(a_mlip)):
        for desc in ATOM_DESCRIPTORS:
            vr = a_ref[i]["props"].get(desc)
            vm = a_mlip[i]["props"].get(desc)
            rd = rel_dev(vr, vm, thr["min_abs_value_for_rel"])
            atom_rows.append({
                **base, "atom_idx": i, "element": syms_r[i - 1],
                "descriptor": desc,
                "value_ref": fnum(vr), "value_mlip": fnum(vm),
                "abs_dev": fnum((vm - vr) if vr is not None and vm is not None else None),
                "rel_dev": fnum(rd),
                "severity": severity(rd, thr["min_abs_value_for_rel"], thr),
            })

    return mol, bond_rows, atom_rows


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "eval_config.json"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "eval_out"))
    args = ap.parse_args(argv[1:])

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    thr = cfg["severity_thresholds"]
    os.makedirs(args.outdir, exist_ok=True)

    mols, bonds, atoms = [], [], []
    for run in cfg["runs"]:
        m, b, a = build_run(run, cfg["protocol"], thr)
        mols.append(m)
        bonds.extend(b)
        atoms.extend(a)
        print(f"  {run['run_id']:<14} bonds={len(b):>4} atoms={len(a):>4} "
              f"rmsd={m['geom_rmsd_A']} lost={m['n_bcp_lost']}")

    mol_fields = ["run_id", "mol_id", "n_atoms", "max_neighbors", "geom_tag",
                  "geom_rmsd_A", "geom_med_disp_A", "geom_max_disp_A", "n_disp_gt_0p1A",
                  "e_ref_ha", "e_mlip_ha", "de_ha", "de_kcal",
                  "n_bcp_ref", "n_bcp_mlip", "n_bcp_paired", "n_bcp_lost", "n_bcp_new",
                  "topology_changed", "n_atom_cp_ref", "n_atom_cp_mlip"]
    bond_fields = ["run_id", "mol_id", "max_neighbors", "bond", "elem_pair", "status",
                   "r_ref_A", "r_mlip_A", "dr_A", "descriptor",
                   "value_ref", "value_mlip", "abs_dev", "rel_dev", "severity"]
    atom_fields = ["run_id", "mol_id", "max_neighbors", "atom_idx", "element",
                   "descriptor", "value_ref", "value_mlip", "abs_dev", "rel_dev",
                   "severity"]

    n1 = write_csv(os.path.join(args.outdir, "molecules.csv"), mols, mol_fields)
    n2 = write_csv(os.path.join(args.outdir, "bonds_long.csv"), bonds, bond_fields)
    n3 = write_csv(os.path.join(args.outdir, "atoms_long.csv"), atoms, atom_fields)

    # 宽表：只看配对键的关键描述符，给人看
    wide_rows = []
    by_bond = {}
    for r in bonds:
        if r["status"] != "paired":
            continue
        key = (r["run_id"], r["bond"])
        by_bond.setdefault(key, {"run_id": r["run_id"], "mol_id": r["mol_id"],
                                 "bond": r["bond"], "elem_pair": r["elem_pair"],
                                 "dr_A": r["dr_A"]})[r["descriptor"]] = r["rel_dev"]
    for key in sorted(by_bond):
        wide_rows.append(by_bond[key])
    wide_fields = ["run_id", "mol_id", "bond", "elem_pair", "dr_A"] + WIDE_BONDS
    n4 = write_csv(os.path.join(args.outdir, "bonds_wide.csv"), wide_rows, wide_fields)

    # 决策层标签：只保留三个描述符，含 lost/new 标记
    label_rows = [r for r in bonds if r["descriptor"] in LABEL_DESCRIPTORS]
    n5 = write_csv(os.path.join(args.outdir, "labels_bonds.csv"), label_rows, bond_fields)

    # 偏置分解：同一元素对上，偏差是「系统偏置 + 离散」还是「纯随机」？
    # 这一步决定了校准能不能做 —— 系统偏置能用一个因子消掉，离散不能。
    # dln = ln(v_mlip / v_ref) = ln(1 + rel_dev)，只在同号时成立。
    acc = {}
    for r in bonds:
        if r["status"] != "paired" or r["descriptor"] not in LABEL_DESCRIPTORS:
            continue
        if r["rel_dev"] == "" or r["value_ref"] == "" or r["value_mlip"] == "":
            continue
        v0, v1 = float(r["value_ref"]), float(r["value_mlip"])
        if v0 * v1 <= 0 or abs(v0) < thr["min_abs_value_for_rel"]:
            continue
        key = (r["run_id"], r["elem_pair"], r["descriptor"])
        acc.setdefault(key, {"dr": [], "dln": [], "mol": r["mol_id"],
                             "mn": r["max_neighbors"]})
        acc[key]["dr"].append(float(r["dr_A"]))
        acc[key]["dln"].append(float(np.log(v1 / v0)))

    bias_rows = []
    for (run_id, ep, desc), v in sorted(acc.items()):
        if len(v["dln"]) < 3:      # 少于 3 条不给统计，免得把噪声当偏置
            continue
        dl = np.array(v["dln"])
        dr = np.array(v["dr"])
        bias_rows.append({
            "run_id": run_id, "mol_id": v["mol"], "max_neighbors": v["mn"],
            "elem_pair": ep, "descriptor": desc, "n": len(dl),
            "mean_dr_A": fnum(float(dr.mean()), 4),
            "sd_dr_A": fnum(float(dr.std(ddof=1)), 4),
            "mean_dln": fnum(float(dl.mean()), 4),
            "sd_dln": fnum(float(dl.std(ddof=1)), 4),
            "rel_bias_pct": fnum(float((np.exp(dl.mean()) - 1) * 100), 2),
            "resid_pct": fnum(float((np.exp(dl.mean() + dl.std(ddof=1)) - 1) * 100
                                    - (np.exp(dl.mean()) - 1) * 100), 2),
            "calib_factor": fnum(float(np.exp(-dl.mean())), 4),
            "bias_share": fnum(float(abs(dl.mean()) /
                                     (abs(dl.mean()) + dl.std(ddof=1))), 3),
        })
    n6 = write_csv(os.path.join(args.outdir, "pair_bias.csv"), bias_rows,
                   ["run_id", "mol_id", "max_neighbors", "elem_pair", "descriptor",
                    "n", "mean_dr_A", "sd_dr_A", "mean_dln", "sd_dln",
                    "rel_bias_pct", "resid_pct", "calib_factor", "bias_share"])

    # 分布摘要：这一步是第 3 步定阈值的输入
    summary = []
    for run in cfg["runs"]:
        for desc in LABEL_DESCRIPTORS:
            vals = [float(r["rel_dev"]) for r in bonds
                    if r["run_id"] == run["run_id"] and r["descriptor"] == desc
                    and r["status"] == "paired" and r["rel_dev"] != ""]
            if not vals:
                continue
            arr = np.abs(np.array(vals))
            summary.append({
                "run_id": run["run_id"], "mol_id": run["mol_id"],
                "max_neighbors": run["max_neighbors"], "descriptor": desc,
                "n": len(arr),
                "p50_rel": fnum(float(np.median(arr)), 4),
                "p90_rel": fnum(float(np.percentile(arr, 90)), 4),
                "max_rel": fnum(float(arr.max()), 4),
                "n_bad": int((arr >= thr["rel_bad_from"]).sum()),
                "n_border": int(((arr >= thr["rel_ok_below"]) &
                                 (arr < thr["rel_bad_from"])).sum()),
                "n_ok": int((arr < thr["rel_ok_below"]).sum()),
                "n_lost": sum(1 for r in bonds if r["run_id"] == run["run_id"]
                              and r["descriptor"] == desc and r["status"] == "lost"),
            })
    n7 = len(bias_rows)
    n6 = write_csv(os.path.join(args.outdir, "dist_summary.csv"), summary,
                   ["run_id", "mol_id", "max_neighbors", "descriptor", "n",
                    "p50_rel", "p90_rel", "max_rel", "n_bad", "n_border", "n_ok", "n_lost"])

    manifest = {
        "schema_version": cfg["schema_version"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "generator": "eval_table.py",
        "config": os.path.relpath(args.config, HERE),
        "protocol": cfg["protocol"],
        "severity_thresholds": thr,
        "rows": {"molecules": n1, "bonds_long": n2, "atoms_long": n3,
                 "bonds_wide": n4, "labels_bonds": n5, "dist_summary": n6,
                 "pair_bias": n7},
        "runs": [r["run_id"] for r in cfg["runs"]],
    }
    with open(os.path.join(args.outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n写出 {args.outdir}/: molecules={n1} bonds_long={n2} atoms_long={n3} "
          f"bonds_wide={n4} labels={n5} dist_summary={n6}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
