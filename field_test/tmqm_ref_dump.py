#!/usr/bin/env python3
"""从 tmQM+ High test 表里导出指定分子的「全部标量参照量 + 键级/QTAIM 数组」。

用途：基线对比时先校验「几何 + 方法 + 基组 + 层级」是否完全一致。
最省事的判据是总能量——如果我们的 PBE1PBE/def2TZVP 单点电子能和
tzvp_electronic_energy 对不上 1e-4 Ha 量级，后面所有 QTAIM 差值都不可信。

在 cu07 上跑（需要 pymatgen + pandas）：
    /localdata/mqh/eqv3-omat24-direct/conda-env/bin/python tmqm_ref_dump.py TISHEI BARQIV XUYCAV
"""

from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

TMP = "/localdata/mqh/tmqm_plus/tmqm_high_test.pkl"
OUTDIR = "/localdata/mqh/tmqm_plus/picked"

# 键临界点特征的短名 -> 列全名后缀
BOND_KEYS = (
    "lap_e_density", "ellip_e_dens", "eta", "e_loc_func", "lol",
    "Lagrangian_K", "Hamiltonian_K", "energy_density", "eig_hess",
    "det_hessian", "esp_nuc", "esp_e", "esp_total", "grad_norm",
    "lap_norm", "density_alpha", "density_beta", "spin_density",
    "ave_loc_ion_E", "delta_g_promolecular", "delta_g_hirsh",
)
ATOM_KEYS = BOND_KEYS


def scalar_of(v):
    """把 numpy / 0 维数组统一成 python 标量；不能转就返回 None。"""
    try:
        a = np.asarray(v)
    except Exception:
        return None
    if a.ndim == 0:
        try:
            return float(a)
        except Exception:
            return None
    return None


def as_flat(v):
    """取 [0] 再 ravel，处理 tmQM+ 那层多余的固定长度 1 嵌套。"""
    a = np.asarray(v)
    while a.ndim > 1 and a.shape[0] == 1:
        a = a[0]
    return a.ravel()


def main(argv: list[str]) -> int:
    want = argv[1:] or ["TISHEI", "BARQIV", "XUYCAV"]
    with open(TMP, "rb") as f:
        df = pickle.load(f)

    out: dict[str, dict] = {}
    cols = list(df.columns)

    for code in want:
        # 注意：df 的 index 是标签，不一定是 0..n-1，所以必须取「位置」而不是「标签」
        pos = np.flatnonzero((df["ids"].to_numpy() == code))
        if pos.size == 0:
            print(f"[skip] {code} 不在表里", file=sys.stderr)
            continue
        i = int(pos[0])
        r = df.iloc[i]
        rec: dict = {"ids": code, "row_index": i, "globals": {}, "meta": {}}

        # ---- 标量：全局量 + 元信息 ----
        for c in cols:
            if c.startswith("extra_feat_atom_") or c.startswith("extra_feat_bond_"):
                continue
            if c in ("molecule", "molecule_graph", "bonds", "bond_indices_qtaim"):
                continue
            s = scalar_of(r[c])
            if s is not None:
                if c in ("n_atoms", "n_electrons", "charge"):
                    rec["meta"][c] = s
                else:
                    rec["globals"][c] = s

        # ---- 原子级 QTAIM ----
        atom_ok = True
        for k in ATOM_KEYS:
            col = f"extra_feat_atom_{k}"
            if col not in cols:
                continue
            arr = as_flat(r[col])
            if arr.shape[0] != int(r["n_atoms"]):
                atom_ok = False
            rec.setdefault("atom", {})[k] = [round(float(x), 8) for x in arr]
        rec["meta"]["atom_len_ok"] = atom_ok

        # ---- 键临界点 ----
        bi = r["extra_feat_bond_indices_qtaim"]
        bi = np.asarray(bi)
        while bi.ndim > 2:
            bi = bi[0]
        if bi.ndim == 2 and bi.shape[0] % 2 == 0 and bi.shape[0] > 0:
            half = bi.shape[0] // 2      # 存了两份完全重复的键对，取第一份
            bi = bi[:half]
        rec["bond_indices"] = [[int(x) for x in pair] for pair in bi]

        for k in BOND_KEYS:
            col = f"extra_feat_bond_{k}"
            if col not in cols:
                continue
            arr = as_flat(r[col])
            rec.setdefault("bond", {})[k] = [round(float(x), 8) for x in arr]

        # ---- 几何：直接落一份 xyz，省得再读 pkl ----
        m = r["molecule"]
        xyz = os.path.join(OUTDIR, f"{code}.ref.xyz")
        with open(xyz, "w") as f:
            f.write(f"{int(r['n_atoms'])}\n{code} tmQM+ High geometry\n")
            for s in m.sites:
                sp = getattr(s, "species", None) or getattr(s, "specie", None)
                if hasattr(sp, "keys"):
                    el = next(iter(sp.keys()))
                    sym = getattr(el, "symbol", str(el))
                else:
                    sym = getattr(sp, "symbol", str(sp))
                f.write(f"{sym:<3}{s.coords[0]:>16.8f}{s.coords[1]:>16.8f}{s.coords[2]:>16.8f}\n")
        rec["meta"]["ref_xyz"] = xyz

        out[code] = rec
        n_b = len(rec["bond_indices"])
        print(f"[ok] {code}  row={i}  n_atoms={int(r['n_atoms'])}  "
              f"bonds={n_b}  globals={len(rec['globals'])}")

    path = os.path.join(OUTDIR, "ref_full.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"\n-> {path}  ({os.path.getsize(path)/1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
