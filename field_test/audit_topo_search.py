#!/usr/bin/env python
"""核实拓扑标签的「搜索 / 配对」两项（用户第 2 步的后半）。

`audit_topo.py` 已查过解析与归属：25 真 / 6 剔。但它默认了一个没被检验的前提：

    **CPprop 里列出的全部 (3,-1)，就是这个体系里的全部 (3,-1)。**

`chk_cpsearch.py` 查了这个前提，结果是 57 个 run 里 34 个的 Poincare-Hopf
残差 ≠ 1，Multiwfn 自己打了 `some CPs may be missing`。但残差是全局加减和，
missing 的可能是 (3,-1)，也可能是 (3,+1) 环点，两者符号相反会互相抵消，所以
残差只能说明「这份清单不可靠」，**没法定位是哪根键的 BCP 没了**。

这个脚本做局部定位：对每条 lost/new，在「应该有点却没有」的那一侧，算键中点
到所有 (3,-1) 的距离，看最近的那个到底属于哪两根核。

## 一个踩过的坑：不能靠「放宽轴向判据」来救标签

第一版这么写的：把 t∈(0.15,0.85)、dperp<0.55 放宽到 t∈(0.05,0.95)、
dperp<1.2，结果 **31 条全部「配上」了**，看起来像是判据过严。但那些垂距
全都挤在 0.55~0.70 Å 这个窄带里，太整齐了，不像物理。

查归属才发现：配到的是**邻位配体的 BCP**。Ti 是六配位，相邻两根 Ti–C 夹角
约 90°、键长 2.4 Å，邻键 BCP 到本键轴线的垂距天然就是 2.4·sin45°·½ ≈ 0.6 Å
—— 正好是这个窄带。放开判据等于把邻键的 BCP 认成本键的 BCP。

对照数据：参照侧（严格判据配上、肯定正确的）同键 BCP 垂距只有 0.02~0.25 Å。
所以 0.55 Å 这个界限本来是对的，问题是**放宽**而不是**收紧**。

结论：判据不放宽，改为判断「就近 BCP 属于谁」。

## 输出三类

  ★ 同键     就近 BCP 真的属于本键 → 是配对判据挡住真 BCP，标签要改
  ✗ 别键     就近 BCP 属于别的键   → 这份 CP 列表里确实没有本键 BCP
  ?          两侧几何都重建失败，无法判断

对 ✗ 这一类，再看该侧 Poincare-Hopf 是否自洽：
  · 自洽   → 可以认为是真消失
  · 不自洽 → **搜索不可信，标签待定**，需要定向重搜（Multiwfn 选项 1，从键
             中点起搜）才能定论

    python audit_topo_search.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

from audit_topo import cp_file, geometry_from_cp, parse_cp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")

NEAR_OK = 0.60      # 就近 BCP 中距在此内才可能属于本键（更远的连候选都不是）

# 来自 audit_numeric.py 口径四（已剔 HIXYES/XUYCAV 后拟合）：
#   abs_dev = 斜率 × dr，C-Ti 的 R²=0.92、残差 0.0027
SLOPE = {"C-Ti": -0.255, "Cl-Ti": -0.580, "O-Ti": -0.466,
         "N-Ti": -0.445, "S-Ti": -0.484, "C-C": +3.052, "I-Ti": -0.400}


def owner(cp, xyz, sym):
    """这个 CP 最像属于哪两根核。返回 (pair_str, d1)。"""
    d = sorted((float(np.linalg.norm(cp["pos"] - xyz[k])), k) for k in range(len(sym)))
    (d1, k1), (d2, k2) = d[0], d[1]
    a, b = sorted((k1, k2))
    return f"{sym[a]}{a + 1}-{sym[b]}{b + 1}", d1


def main(argv):
    af = {}
    for k, v in json.load(open(os.path.join(HERE, "eqv2_stats", "atomforce.json"),
                               encoding="utf-8")).items():
        if "error" not in v:
            af[k] = v

    ph = {}
    p = os.path.join(OUT, "cpsearch_audit.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            ph[(r["mol_id"].upper(), r["side"])] = r

    units = [r for r in csv.DictReader(open(os.path.join(OUT, "units.csv"), encoding="utf-8"))
             if r["status"] in ("lost", "new")]
    units.sort(key=lambda r: (r["status"], r["run_id"]))

    def idx(bond):
        a, b = bond.split("-")
        return (int("".join(c for c in a if c.isdigit())) - 1,
                int("".join(c for c in b if c.isdigit())) - 1)

    def bname(sym, i, j):
        a, b = min(i, j), max(i, j)
        return f"{sym[a]}{a + 1}-{sym[b]}{b + 1}"

    hdr = (f"{'run':<16}{'bond':<10}{'st':<5}{'缺侧':<5}"
           f"{'就近BCP归属':<16}{'中距':>6}{'PH残差':>7}{'预测v':>9}  判定")
    print(hdr)
    print("-" * (len(hdr) + 14))

    rows, tally = [], {}
    for r in units:
        run, mol, st = r["run_id"], r["mol_id"], r["status"]
        if run not in af:
            continue
        i, j = idx(r["bond"])
        sym = af[run]["symbols"]
        me = bname(sym, i, j)
        side = "mlip" if st == "lost" else "orig"

        cps = parse_cp(cp_file(mol, side, run))
        bcs = [c for c in cps if c["type"] == "3,-1"]
        g, err = geometry_from_cp(cps, sym)
        if g is None or not bcs:
            print(f"{run:<16}{r['bond']:<10}{st:<5}{side:<5} 不可用：{err}")
            tally["na"] = tally.get("na", 0) + 1
            continue

        mid = 0.5 * (g[i] + g[j])
        d_near, cp_near = min(((float(np.linalg.norm(c["pos"] - mid)), c) for c in bcs),
                              key=lambda q: q[0])
        who, _ = owner(cp_near, g, sym)

        phrow = ph.get((mol.upper(), side)) or ph.get((mol, side))
        resid = phrow["ph_residual"] if phrow else "?"
        ph_ok = str(resid) == "1"

        ep = r["elem_pair"]
        v_ref = float(r["value_ref"]) if r["value_ref"] else None
        dr = float(r["dr_A"]) if r["dr_A"] else None
        pred = (v_ref + SLOPE[ep] * dr
                if (v_ref is not None and dr is not None and ep in SLOPE) else None)

        if who == me and d_near <= NEAR_OK:
            code, verdict = "same", "★ 就近BCP就是本键 → 配对判据挡住了真BCP"
        elif d_near > NEAR_OK:
            code = "far"
            verdict = f"附近 {NEAR_OK}Å 内没有 BCP"
            if not ph_ok:
                verdict += f"，且该侧PH不自洽({resid}) → 待定"
            else:
                verdict += "，该侧PH自洽 → 真消失"
        else:
            code = "other" if ph_ok else "other_ph"
            verdict = f"✗ 属于{who}，本键BCP确实不在列表"
            verdict += "，该侧PH自洽 → 真消失" if ph_ok else f"，但PH不自洽({resid}) → 搜索不可信"

        tally[code] = tally.get(code, 0) + 1
        print(f"{run:<16}{r['bond']:<10}{st:<5}{side:<5}{who:<16}"
              f"{d_near:6.2f}{str(resid):>7}"
              f"{(f'{pred:+.4f}' if pred is not None else '-'):>9}  {verdict}")

        rows.append({
            "run_id": run, "mol_id": mol, "bond": r["bond"], "bond_std": me,
            "status": st, "missing_side": side, "nearest_cp_belongs_to": who,
            "d_mid_A": f"{d_near:.3f}", "same_bond": "1" if who == me else "0",
            "ph_residual": resid, "ph_ok": "1" if ph_ok else "0",
            "value_ref": f"{v_ref:+.5f}" if v_ref is not None else "",
            "pred_value_mlip": f"{pred:+.5f}" if pred is not None else "",
            "code": code, "verdict": verdict,
        })

    dst = os.path.join(OUT, "topo_search_audit.csv")
    if rows:
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\n→ {dst}")

    print(f"\n共 {len(rows)} 条：")
    print(f"  ✗ 就近 BCP 属于别的键，本键 BCP 确实不在列表 : "
          f"{tally.get('other', 0) + tally.get('other_ph', 0)} 条")
    print(f"      其中该侧 PH 自洽（可当真消失）          : {tally.get('other', 0)} 条")
    print(f"      其中该侧 PH 不自洽（搜索不可信，待定）  : {tally.get('other_ph', 0)} 条")
    print(f"  ★ 就近 BCP 就是本键（标签要改）              : {tally.get('same', 0)} 条")
    print(f"  附近 0.6Å 内没有 BCP                        : {tally.get('far', 0)} 条")

    surv = [r for r in rows if r["pred_value_mlip"] and r["value_ref"]]
    if surv:
        keep = sum(1 for r in surv
                   if float(r["pred_value_mlip"]) * float(r["value_ref"]) > 0
                   and abs(float(r["pred_value_mlip"])) > 0.3 * abs(float(r["value_ref"])))
        print(f"\n线性外推（辅助，非判决）：{keep}/{len(surv)} 条的 ∇²ρ 预测仍保留同号且剩 30% 以上。")
        print("  拓扑湮灭是分岔过程，线性外推不能当判决，只说明「能量上还没到消失的地步」。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
