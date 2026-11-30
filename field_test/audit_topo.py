#!/usr/bin/env python3
"""复核 31 个「临界点变化」标签：回原始 CPprop 文件逐条验，不吃中间 CSV。

## 为什么必须复核

`lost` / `new` 是从 `bonds_long.csv` 里读出来的，而那张表是 `qtaim_cmp.py` 解析
Multiwfn 的 CPprop 文本得到的。中间只要有一处理解偏差 —— 原子对匹配、临界点
类型筛选、坐标单位 —— 标签就是错的，而**后面所有关于「力能识别拓扑变化」的
结论全都建立在它上面**。这类错误不会自己暴露，只会让模型看起来「学到了一点东西」。

所以要检查的不是「标签好不好用」，而是「标签是不是真的」：

  1. **是不是越界假失效**：R3a 的几何截断是 Ti–X ≤ 3.00 Å。若某根键 r_ref=2.98、
     r_mlip=3.02，它只是掉出了 scope，不是临界点消失。这种最容易混进来。
  2. **原始文件里到底有没有那个 (3,-1) 临界点**：直接数 CP，不经过任何转写。
  3. **临界点的归属是否唯一**：把 (3,-1) CP 判给某根键，靠的是几何而非拓扑，
     判据必须写死、可复现。
  4. **到底是「消失」还是「搬家」**：lost 的键，如果它的 BCP 位置几乎没动，
     只是被判给了别的原子对，那叫迁移不叫消失 —— 对模型来说是更难的任务，
     标签得另算一类。

用法：
    python audit_topo.py            # 逐条打印 + 汇总
    python audit_topo.py -v         # 额外打印每根键的 CP 归属几何量
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
QDIR = os.path.join(HERE, "qtaim50")
R3A_CUT = 3.00          # 与 scope.py 的 R3a 一致

# ---- BCP 归属判据（写死，全流程唯一口径）----------------------------------
# QTAIM 的 (3,-1) 临界点**不保证落在两核连线的中垂面上**。金属–配体弱键尤其
# 容易偏，它的「第二近原子」经常是配体上的邻位 C 或 H，而不是配位原子。
# 所以不能用「最近两个原子 == 本键两端」判归属（第一版就这么写，结果 18 个
# lost 全被标成「参照侧对不上」，因为真 BCP 全被这条规则过滤掉了）。
# 改用纯几何判据：把 CP 投到 i→j 轴上
#     t     = (p - p_i)·û / L      沿轴位置，真 BCP 必须落在 (TMIN, TMAX)
#     dperp = |(p-p_i) - t·L·û|    到轴线的垂距，必须小于 PERP_MAX
AXIS_TMIN, AXIS_TMAX = 0.15, 0.85
PERP_MAX = 0.55
MIGRATE_A = 0.45        # lost 的键：若 ref 的 BCP 在 mlip 侧 0.45 Å 内还有同伴，算「搬家」
GEOM_TOL = 0.06         # CPprop 反推键长与 units.csv 键长允许的差（核CP有 ~0.02 Å 数值偏移）


def cp_file(mol, side, run_id):
    """run_id -> CPprop 文件名。mn100 的 MLIP 侧是单独一份。"""
    low = mol.lower()
    if side == "mlip" and run_id.endswith("/mn100"):
        return os.path.join(QDIR, f"{low}_mlip_mn100.CPprop.txt")
    return os.path.join(QDIR, f"{low}_{side}.CPprop.txt")


def parse_cp(path):
    """解析 Multiwfn CPprop：返回 [{type, pos, rho, lap, nuc, elem}, ...]。

    只按块解析，不依赖行号：每个临界点以
    `----------------   CP     1,     Type (3,-3)   ----------------`
    开头，后面跟 `Corresponding nucleus: k(E)`（仅核临界点有）/
    Position (Angstrom) / Density / Laplacian。

    两个坑，都踩过：

    (1) `type` 必须用正则抠 `(a,b)`，不能 `strip("()")`。那一行末尾还有一串
        分隔横线，strip 只去两端的括号字符，结果会变成 `3,-3)  ------`，
        于是 `type == "3,-1"` 永远为假、一个 BCP 都匹配不到 —— 而程序不会报错，
        只会安静地得出「两侧都没有临界点」。

    (2) **核临界点自带原子序号**，而 CP 的排列顺序不是原子顺序（CP 1 可能是
        `Corresponding nucleus: 30(H)`）。所以「第 k 个核 CP 就是第 k 个原子」
        是错的。必须读 `Corresponding nucleus`，用它重建几何。
        第一版直接拿 `atomforce.json` 的坐标去匹配 CP 位置，导致 `orig` 侧
        全部错位（最大偏 25 Å），18 个 lost 全被冤枉成「参照侧对不上」。
    """
    pat = re.compile(r"Type\s*\(\s*([0-9-]+)\s*,\s*([0-9+-]+)\s*\)")
    npat = re.compile(r"Corresponding nucleus:\s*(\d+)\(\s*([A-Za-z]+)\s*\)")
    out, cur = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            s = ln.strip()
            m = pat.search(s)
            if m and s.startswith("-"):
                if cur is not None:
                    out.append(cur)
                cur = {"type": f"{m.group(1)},{m.group(2)}",
                       "pos": None, "rho": None, "lap": None,
                       "nuc": None, "elem": None}
                continue
            if cur is None:
                continue
            if s.startswith("Position (Angstrom)"):
                v = s.split(":", 1)[1].split()
                cur["pos"] = np.array([float(x) for x in v[:3]])
            elif s.startswith("Density of all electrons"):
                cur["rho"] = float(s.split(":", 1)[1])
            elif s.startswith("Laplacian of electron density"):
                cur["lap"] = float(s.split(":", 1)[1])
            elif s.startswith("Corresponding nucleus"):
                mm = npat.search(s)
                if mm:
                    cur["nuc"] = int(mm.group(1))
                    cur["elem"] = mm.group(2)
    if cur is not None:
        out.append(cur)
    return [c for c in out if c["pos"] is not None]


def geometry_from_cp(cps, symbols):
    """从核临界点重建原子坐标，按文件自带的原子序号排序。

    返回 (xyz, err)。xyz[k] = 第 k+1 号原子的位置。
    核 CP 的位置与原子核有约 0.01–0.02 Å 的数值偏移（Multiwfn 搜索精度），
    所以这里重建出的键长会比精确坐标略短千分之几埃 —— 用来判归属完全够，
    但**不要**拿它当键长真值。
    """
    nuc = [c for c in cps if c["type"] == "3,-3" and c["nuc"] is not None]
    if len(nuc) != len(symbols):
        return None, f"核CP数 {len(nuc)} != 原子数 {len(symbols)}"
    nuc.sort(key=lambda c: c["nuc"])
    if [c["nuc"] for c in nuc] != list(range(1, len(symbols) + 1)):
        return None, "核序号不连续"
    bad = [(c["nuc"], c["elem"], symbols[c["nuc"] - 1])
           for c in nuc if c["elem"] != symbols[c["nuc"] - 1]]
    if bad:
        return None, f"元素与 xyz 不符 {bad[:3]}"
    return np.array([c["pos"] for c in nuc]), ""


def axis_match(cps, xyz, i, j):
    """在 cps 里找属于原子对 (i,j) 的那个 (3,-1)。

    返回 (best_cp, t, dperp) 或 (None, None, None)。多个候选时取垂距最小的。
    """
    pi, pj = xyz[i], xyz[j]
    d = pj - pi
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return None, None, None
    u = d / L
    best, bt, bd = None, None, None
    for c in cps:
        w = c["pos"] - pi
        t = float(w @ u) / L
        if not (AXIS_TMIN <= t <= AXIS_TMAX):
            continue
        dperp = float(np.linalg.norm(w - t * L * u))
        if dperp > PERP_MAX:
            continue
        if bd is None or dperp < bd:
            best, bt, bd = c, t, dperp
    return best, bt, bd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    af = {}
    for k, v in json.load(open("eqv2_stats/atomforce.json", encoding="utf-8")).items():
        if "error" not in v:
            af[k] = v

    units = {}
    for r in csv.DictReader(open("eval_out_v2/units.csv", encoding="utf-8")):
        units[(r["run_id"], r["bond"])] = r

    topo = [r for r in units.values() if r["status"] in ("lost", "new")]
    topo.sort(key=lambda r: (r["status"], r["run_id"]))
    print(f"复核 {len(topo)} 条拓扑变化标签（lost 与 new），来源 qtaim50/ 原始 CPprop")
    print(f"归属判据：沿轴 t∈({AXIS_TMIN},{AXIS_TMAX}) 且垂距<{PERP_MAX} Å\n")

    def idx(bond):
        a, b = bond.split("-")
        return (int("".join(c for c in a if c.isdigit())) - 1,
                int("".join(c for c in b if c.isdigit())) - 1)

    hdr = (f"{'run':14s}{'bond':11s}{'st':5s}{'r_ref':>7}{'r_mlip':>7}{'dr':>7}"
           f"{'CP_ref':>7}{'CP_mlip':>8}{'n_ref':>6}{'n_mlip':>7}"
           f"{'ρ_mlip':>8}{'迁距':>7}  判定")
    print(hdr)
    print("-" * (len(hdr) + 6))

    stats = {"real": 0, "migrate": 0, "suspect": 0, "out_of_scope": 0}
    rows = []
    for r in topo:
        run, mol = r["run_id"], r["mol_id"]
        if run not in af:
            print(f"{run:14s} 缺力/坐标数据，跳过")
            continue
        i, j = idx(r["bond"])
        sym = af[run]["symbols"]
        p_ref = np.array(af[run]["pos_start"])
        p_ml = np.array(af[run]["pos_end"])
        rr = float(np.linalg.norm(p_ref[j] - p_ref[i]))
        rm = float(np.linalg.norm(p_ml[j] - p_ml[i]))

        f_ref = cp_file(mol, "orig", run)
        f_ml = cp_file(mol, "mlip", run)
        all_ref = parse_cp(f_ref)
        all_ml = parse_cp(f_ml)
        bc_ref = [c for c in all_ref if c["type"] == "3,-1"]
        bc_ml = [c for c in all_ml if c["type"] == "3,-1"]

        # 每侧用自己文件里的核 CP 重建几何，避免把 xyz 坐标系套到另一套编号上
        g_ref, e_ref = geometry_from_cp(all_ref, sym)
        g_ml, e_ml = geometry_from_cp(all_ml, sym)
        x_ref = g_ref if g_ref is not None else p_ref
        x_ml = g_ml if g_ml is not None else p_ml

        c_ref, t_ref, dp_ref = axis_match(bc_ref, x_ref, i, j)
        c_ml, t_ml, dp_ml = axis_match(bc_ml, x_ml, i, j)

        # 每份 CPprop 自带的几何反推这根键的键长，与 units.csv 的键长对照。
        # 差得多 = 这份 QTAIM 根本不是在对应几何上算的。HIXYES 就是这样：
        # 两侧 CPprop 只差 1e-14 的数值噪声，密度逐位相同 —— 同一份波函数算了两遍。
        rr_cp = float(np.linalg.norm(x_ref[j] - x_ref[i])) if g_ref is not None else None
        rm_cp = float(np.linalg.norm(x_ml[j] - x_ml[i])) if g_ml is not None else None

        # lost 的键：ref 那个 BCP 在 mlip 侧有没有「几乎没动」的同伴？
        # 两个 CPprop 的坐标系不一定同源（orig 常是 tmQM 原始帧，mlip 是居中标定后的帧），
        # 必须先按全部核临界点的质心平移到同一帧，否则「迁距」里混着整分子平移量。
        mig = None
        if c_ref is not None and bc_ml and g_ref is not None and g_ml is not None:
            shift = g_ml.mean(0) - g_ref.mean(0)
            dd = [(float(np.linalg.norm(c["pos"] - (c_ref["pos"] + shift))), c)
                  for c in bc_ml]
            dd.sort(key=lambda q: q[0])
            mig = dd[0][0]

        verdict = []
        if rr > R3A_CUT or rm > R3A_CUT:
            verdict.append(f"越界R3a({R3A_CUT})")
            stats["out_of_scope"] += 1
        for e in (e_ref, e_ml):
            if e:
                verdict.append(f"几何重建失败:{e}")
        if rr_cp is not None and abs(rr_cp - rr) > GEOM_TOL:
            verdict.append(f"orig几何对不上({rr_cp - rr:+.2f})")
        if rm_cp is not None and abs(rm_cp - rm) > GEOM_TOL:
            verdict.append(f"mlip几何对不上({rm_cp - rm:+.2f})")
        # 整分子层面：这份 CPprop 到底是哪个几何算的？
        which = {"orig": "?", "mlip": "?"}
        for side, x, e in (("orig", g_ref, e_ref), ("mlip", g_ml, e_ml)):
            if x is not None:
                d0 = float(np.linalg.norm(x - p_ref, axis=1).max())
                d1 = float(np.linalg.norm(x - p_ml, axis=1).max())
                which[side] = "start" if d0 < d1 else "end"
                if side == "orig" and which[side] == "end":
                    verdict.append("orig文件其实是弛豫后几何")
                if side == "mlip" and which[side] == "start":
                    verdict.append("mlip文件其实是起始几何")

        expect_ref = (r["status"] == "lost")
        if (c_ref is not None) != expect_ref:
            verdict.append("参照侧对不上")

        if r["status"] == "lost":
            if c_ml is not None:
                verdict.append("MLIP侧仍有CP")
            elif mig is not None and mig <= MIGRATE_A:
                verdict.append(f"疑搬家({mig:.2f}Å)")
        else:  # new
            if c_ref is not None:
                verdict.append("参照侧其实有CP")
            if c_ml is None:
                verdict.append("MLIP侧没匹配到")

        rho_ml = c_ml["rho"] if c_ml is not None else None
        rho_ref = c_ref["rho"] if c_ref is not None else None
        if rho_ml is not None and rho_ml < 0:
            verdict.append("ρ为负")
        if rho_ml is not None and rho_ml < 0.005:
            verdict.append("ρ过小")

        # 通过 / 搬家 / 可疑 三分类
        hard = [v for v in verdict if not v.startswith("疑搬家")]
        if not hard and not verdict:
            tag, key = "通过", "real"
        elif not hard:
            tag, key = "/".join(verdict), "migrate"
        else:
            tag, key = "/".join(verdict), "suspect"
        stats[key] += 1
        rows.append((r, tag, key, rho_ref, rho_ml, mig, t_ref, t_ml, dp_ref, dp_ml))

        print(f"{run:14s}{r['bond']:11s}{r['status']:5s}{rr:7.3f}{rm:7.3f}"
              f"{float(r['dr_A']):+7.3f}"
              f"{'有' if c_ref is not None else '无':>7}"
              f"{'有' if c_ml is not None else '无':>8}"
              f"{len(bc_ref):>6}{len(bc_ml):>7}"
              f"{(f'{rho_ml:.3f}' if rho_ml is not None else '-'):>8}"
              f"{(f'{mig:.2f}' if mig is not None else '-'):>7}  {tag}")
        if args.verbose:
            print(f"{'':14s}└ ref t={t_ref if t_ref is None else round(t_ref,2)} "
                  f"dperp={dp_ref if dp_ref is None else round(dp_ref,2)}  "
                  f"mlip t={t_ml if t_ml is None else round(t_ml,2)} "
                  f"dperp={dp_ml if dp_ml is None else round(dp_ml,2)}  "
                  f"ρ_ref={rho_ref}")

    print(f"\n汇总：通过 {stats['real']}｜疑搬家 {stats['migrate']}｜"
          f"可疑 {stats['suspect']}｜越界 {stats['out_of_scope']}")

    out = os.path.join(HERE, "eval_out_v2", "audit_topo.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "mol_id", "bond", "status", "r_ref_A", "r_mlip_A",
                    "dr_A", "verdict", "class", "rho_ref", "rho_mlip",
                    "migrate_A", "t_ref", "t_mlip", "dperp_ref", "dperp_mlip"])
        for r, tag, key, rho_r, rho_m, mig, t_r, t_m, dp_r, dp_m in rows:
            w.writerow([r["run_id"], r["mol_id"], r["bond"], r["status"],
                        r["r_ref_A"], r["r_mlip_A"], r["dr_A"], tag, key,
                        "" if rho_r is None else f"{rho_r:.6f}",
                        "" if rho_m is None else f"{rho_m:.6f}",
                        "" if mig is None else f"{mig:.3f}",
                        "" if t_r is None else f"{t_r:.3f}",
                        "" if t_m is None else f"{t_m:.3f}",
                        "" if dp_r is None else f"{dp_r:.3f}",
                        "" if dp_m is None else f"{dp_m:.3f}"])
    print(f"逐条结论已写入 {os.path.relpath(out, HERE)}")

    for key, title in (("suspect", "可疑条目（需要人工看原始文件）"),
                       ("migrate", "疑搬家（BCP 位置没动，只是归属变了）")):
        sub = [t for t in rows if t[2] == key]
        if not sub:
            continue
        print(f"\n{title}：")
        for r, tag, _, rho_r, rho_m, mig, t_r, t_m, dp_r, dp_m in sub:
            print(f"  {r['run_id']:14s}{r['bond']:11s}{r['status']:5s} "
                  f"dr={r['dr_A']:>8} ρ_ref={rho_r} ρ_mlip={rho_m} "
                  f"迁距={mig if mig is None else round(mig, 3)} → {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
