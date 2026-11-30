#!/usr/bin/env python3
"""本地对比：`dr`（DFT 起点，泄漏）对 `dr_deploy`（自己的起点，免费）。

前置：先在服务器上跑 `perturb_start.py`，把 `geom_pert/` 拉回本地。

三个量，逐根键：

    r_dft           tmQM+ 的 DFT 几何      （部署时没有）
    r_mlip          从 DFT 起点弛豫的末态   （部署时的 final，有）
    r_pert_start    加噪后的起点            （部署时你手上那份，有）
    r_pert_end      从加噪起点弛豫的末态     （部署时的 final，有）

    dr        = r_mlip      − r_dft          ← v0.10 用的，泄漏
    dr_deploy = r_pert_end  − r_pert_start   ← 部署真能算的

比三件事：
  1. 排序相关性：ρ(|dr|, |dr_deploy|)。高说明「哪根键被拉得多」是内在性质。
  2. 逐键符号：起点一变，MLIP 是拉还是压会不会反。会反说明符号不可用，
     但 v0.10 用的是 |dr|，符号反不影响。
  3. AP：|dr| vs |dr_deploy| vs r_mlip，外加「r + |dr_deploy|」。

一个必须做的自检：`bond` 里的原子序号（1-based）要对得上 xyz 的元素。
对不上就直接报错退出 —— 序号错了会把所有键长算成别的键，而且不会报错。

用法：
    python perturb_cmp.py                       # 默认找 geom_pert/ 下所有 sigma
    python perturb_cmp.py --sigma 0.03
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_eval as be
import miss_audit as ma
import two_track as tt

OUT = os.path.join(HERE, "eval_out_v2")
THR = 0.20


def read_xyz(path):
    """返回 (symbols, Nx3 坐标)。只认标准 xyz，不做额外容错 —— 文件是我们自己写的。"""
    with open(path, encoding="utf-8") as f:
        n = int(f.readline().split()[0])
        f.readline()
        sym, pos = [], []
        for _ in range(n):
            p = f.readline().split()
            if len(p) < 4:
                raise ValueError(f"{path}: 坐标行不完整 {p}")
            sym.append(p[0])
            pos.append([float(p[1]), float(p[2]), float(p[3])])
    return sym, np.array(pos, float)


def bond_len(pos, i, j):
    """i, j 是 1-based 原子序号（Multiwfn/xyz 顺序）。"""
    return float(np.linalg.norm(pos[i - 1] - pos[j - 1]))


def parse_bond(bond):
    """'Ti1-Cl2' -> (1, 2)。元素部分只用于自检，不参与计算。"""
    a, b = bond.split("-")
    ia = int("".join(c for c in a if c.isdigit()))
    ib = int("".join(c for c in b if c.isdigit()))
    ea = "".join(c for c in a if c.isalpha())
    eb = "".join(c for c in b if c.isalpha())
    return ia, ib, ea, eb


def find(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def build_selftest(dst):
    """造一个 σ=0 的假扰动目录：起点 = DFT 几何，末态 = 已算好的 MLIP 几何。

    这条路径必须存在，因为它是唯一能在没有服务器的情况下验证整条比对链路的地方：
    此时 `dr_deploy` 与 `dr` 定义上完全相等，任何 ρ<1.000 都说明脚本有 bug。
    已经有真实 geom_pert/ 时不要用它 —— 假数据只能验算，不能出结论。
    """
    os.makedirs(dst, exist_ok=True)
    n = 0
    for gz in sorted(glob.glob(os.path.join(HERE, "gauss", "*.xyz"))):
        mol = os.path.basename(gz)[:-4]
        eq = os.path.join(HERE, "geom_eqv2", f"{mol}.eqv2.xyz")
        if not os.path.exists(eq):
            continue
        shutil.copyfile(eq, os.path.join(dst, f"{mol}.p000.eqv2.xyz"))
        shutil.copyfile(gz, os.path.join(dst, f"{mol}.p000.start.xyz"))
        n += 1
    print(f"自检目录 {dst}：{n} 个分子（σ=0，起点=DFT 几何）")
    return n


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--pert", default=os.path.join(HERE, "geom_pert"))
    ap.add_argument("--run-suffix", default="/mn20",
                    help="只比这一档弛豫（默认 mn20 = checkpoint 原生设定）。"
                         "TISHEI 的 mn100 是敏感性对照，几何不同，不能混。")
    ap.add_argument("--dft-dir", default=None,
                    help="DFT 几何所在目录。默认先找 gauss/、再找 sample/xyz/ —— "
                         "gauss/ 只放了试跑的 3 个，全量 25 个在 sample/xyz/。"
                         "两个都试，是因为早期文件按试跑批次落在 gauss/ 里。")
    ap.add_argument("--selftest", metavar="DIR", nargs="?", const="_selftest",
                    default=None,
                    help="先用本地已有的 3 个分子造 σ=0 的假结果，验证比对链路。"
                         "期望 ρ=1.000、符号一致 100%。")
    args = ap.parse_args(argv[1:])

    if args.dft_dir:
        dft_dirs = [args.dft_dir]
    else:
        dft_dirs = [os.path.join(HERE, "gauss"), os.path.join(HERE, "sample", "xyz")]

    if args.selftest:
        args.pert = os.path.join(HERE, args.selftest)
        if build_selftest(args.pert) == 0:
            print("本地没有 gauss/*.xyz 与 geom_eqv2/*.eqv2.xyz 配对，无法自检")
            return 1

    pat = (f"*.p{int(round(args.sigma*1000)):03d}.eqv2.xyz" if args.sigma
           else "*.p*.eqv2.xyz")
    perts = sorted(glob.glob(os.path.join(args.pert, pat)))
    if not perts:
        print(f"⚠ {args.pert}/{pat} 一个都没有。")
        print("  先在服务器上跑 perturb_start.py，再把 geom_pert/ 整个拉回来。")
        print("  期望文件形如 geom_pert/TISHEI.p030.eqv2.xyz 与 ...p030.start.xyz")
        return 1
    sigmas = sorted({os.path.basename(p).split(".")[-3] for p in perts})
    print(f"找到 {len(perts)} 个扰动弛豫结果，sigma 档：{sigmas}")

    up = os.path.join(OUT, "units.csv")
    units, rows, score_model, all_cost, cost_map, _med = ma.prepare(
        up, os.path.join(OUT, "audit_topo.csv"),
        os.path.join(HERE, "eqv2_stats", "atomforce.json"),
        os.path.join(OUT, "core_h.json"),
        verdict_path=os.path.join(OUT, "label_verdict.csv"), quiet=True)

    # 需要的分子：units 里出现过的 mol_id
    mols = sorted({u["mol_id"] for u in units})
    drmap = {}
    with open(up, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dr_A"]:
                drmap[(r["run_id"], r["bond"])] = float(r["dr_A"])

    # **只比默认那一档**。TISHEI 有两套（mn20 / mn100），两套的 r_mlip 完全不同，
    # 而 geom_pert/ 里只有一套弛豫。混着比会把 mn100 的 r_mlip 配上 mn20 的几何，
    # 键长全对不上而且不会报错 —— 这个坑在自检里被逮到过一次。
    runs = sorted({u["run_id"] for u in units})
    keep_runs = {r for r in runs if r.endswith(args.run_suffix)}
    units = [u for u in units if u["run_id"] in keep_runs]
    print(f"只比 {len(keep_runs)}/{len(runs)} 个 run（后缀 {args.run_suffix}）")

    # 按 mol 归组单元
    by_mol = defaultdict(list)
    for u in units:
        by_mol[u["mol_id"]].append(u)

    print(f"数据集里 {len(mols)} 个分子；本地 DFT 几何 "
          f"{sum(len(glob.glob(os.path.join(d, '*.xyz'))) for d in dft_dirs)} 份、"
          f"MLIP 几何 {len(glob.glob(os.path.join(HERE, 'geom_eqv2', '*.eqv2.xyz')))} 份")

    for tag in sigmas:
        print()
        print("=" * 78)
        print(f"σ = 0.{tag[1:]} Å（起点扰动幅度），seed 固定")
        print("=" * 78)
        rows_out = []
        for p in perts:
            # 必须按当前档过滤。这个循环外面套了 `for tag in sigmas`，
            # 但 perts 是所有档的并集 —— 少了这一行，四档 σ 的输出会逐位相同，
            # 而且看起来完全正常（只有一档数据时根本发现不了）。
            if f".{tag}." not in os.path.basename(p):
                continue
            stem = os.path.basename(p).replace(".eqv2.xyz", "")
            mol = stem.split(".")[0]
            start = os.path.join(args.pert, stem + ".start.xyz")
            if not os.path.exists(start):
                print(f"  {mol}: 缺起点 {os.path.basename(start)}，跳过")
                continue
            # DFT 起点：文件名可能大写也可能小写，且分散在两个目录里
            gz = find([os.path.join(d, f"{nm}.xyz")
                       for d in dft_dirs for nm in (mol, mol.lower())])
            if gz is None:
                print(f"  {mol}: 本地缺 DFT 几何 {mol}.xyz（找过 {'/'.join(os.path.basename(d) for d in dft_dirs)}），"
                      f"无法算泄漏口径的 dr")
                continue

            s_sym, s_pos = read_xyz(start)
            e_sym, e_pos = read_xyz(p)
            d_sym, d_pos = read_xyz(gz)
            if not (s_sym == e_sym == d_sym):
                print(f"  {mol}: ⚠ 原子顺序/元素与 DFT 几何不一致，跳过（不能猜）")
                continue

            for u in by_mol.get(mol, []):
                ia, ib, ea, eb = parse_bond(u["bond"])
                if d_sym[ia - 1] != ea or d_sym[ib - 1] != eb:
                    raise SystemExit(
                        f"{u['run_id']} {u['bond']}: xyz 第 {ia} 位是 "
                        f"{d_sym[ia-1]}、第 {ib} 位是 {d_sym[ib-1]}，与键名不符。"
                        f"序号口径不一致，先查清楚再算。")
                dr = drmap.get((u["run_id"], u["bond"]), np.nan)
                if not np.isfinite(dr):
                    continue
                r_dft = bond_len(d_pos, ia, ib)
                r_pl = bond_len(s_pos, ia, ib)
                r_pe = bond_len(e_pos, ia, ib)
                rows_out.append({
                    "mol": mol, "bond": u["bond"], "bad": u["bad"],
                    "dr": dr, "dr_deploy": r_pe - r_pl,
                    "r_mlip": u["r_mlip"], "r_pert_end": r_pe,
                    "moved": r_pe - r_pl, "start_shift": r_pl - r_dft,
                })

        if len(rows_out) < 10:
            print(f"  只拼出 {len(rows_out)} 条键，样本太少，跳过统计")
            continue

        d = np.array([x["dr"] for x in rows_out])
        dd = np.array([x["dr_deploy"] for x in rows_out])
        rm = np.array([x["r_mlip"] for x in rows_out])
        # 部署时真正拿得到的键长：从**自己的**起点弛豫出来的末态。
        # 单看 `r_mlip` 不够 —— 那份末态是以 DFT 几何为起点弛豫的，
        # 部署时没有 DFT 几何，所以 r_mlip 本身也是「有条件」的量。
        # 两者之差就是「键长这个特征对起点的稳健性」，这是可部署性的直接证据。
        rpe = np.array([x["r_pert_end"] for x in rows_out])
        yb = np.array([1 if x["bad"] else 0 for x in rows_out])
        gm = np.array([x["mol"] for x in rows_out])
        shift = np.array([x["start_shift"] for x in rows_out])

        def sp(a, b):
            ra = np.argsort(np.argsort(a))
            rb = np.argsort(np.argsort(b))
            return float(np.corrcoef(ra, rb)[0, 1])

        print(f"  覆盖 {len(rows_out)} 条键 / {len(set(gm))} 分子 / 坏键 {yb.sum()}")
        print(f"  起点被推开的量 |Δr_start| 中位 {np.median(np.abs(shift)):.3f} Å")
        print(f"  |dr| 中位 {np.median(np.abs(d)):.3f} Å｜"
              f"|dr_deploy| 中位 {np.median(np.abs(dd)):.3f} Å")
        # 键长特征本身对起点的稳健性：部署拿到的 r_pert_end 与理想 r_mlip 差多少
        blip = np.abs(rpe - rm)
        print(f"  |r_pert_end − r_mlip| 中位 {np.median(blip):.3f} Å"
              f"｜90 分位 {np.percentile(blip, 90):.3f} Å"
              f"｜两者 spearman {sp(np.abs(rpe), np.abs(rm)):+.3f}")

        print(f"\n  排序一致性：")
        print(f"    ρ(|dr|, |dr_deploy|)    spearman {sp(np.abs(d), np.abs(dd)):+.3f}"
              f"   pearson {np.corrcoef(np.abs(d), np.abs(dd))[0,1]:+.3f}")
        print(f"    ρ(dr, dr_deploy)        spearman {sp(d, dd):+.3f}")
        print(f"    逐键符号一致率 {(np.sign(d) == np.sign(dd)).mean():.1%}")
        k = max(1, int(round(0.2 * len(d))))
        t1 = set(np.argsort(-np.abs(d))[:k])
        t2 = set(np.argsort(-np.abs(dd))[:k])
        print(f"    |dr| top-{k} 与 |dr_deploy| top-{k} 重叠 {len(t1 & t2)}/{k}")

        print(f"\n  AP（坏键 {yb.sum()}，随机基线 {yb.mean():.3f}）：")
        if yb.sum() >= 5:
            for nm, sc in [("|dr|（泄漏）", np.abs(d)),
                           ("|dr_deploy|（免费）", np.abs(dd)),
                           ("r_mlip（DFT 起点，有条件）", rm),
                           ("r_pert_end（自建起点，真可部署）", rpe),
                           ("r_pert_end + |dr_deploy|（全可部署）", None)]:
                if sc is None:
                    X = np.column_stack([rpe, np.abs(dd)])
                    s = tt.logo_scores(X, yb, gm)
                else:
                    s = sc
                a = be.ap_score(s, yb)
                print(f"    {nm:<26}{a:>7.3f}{a / yb.mean():>7.1f}×")
        else:
            print("    坏键太少，这套分子不足以算 AP")

    print()
    print("=" * 78)
    print("怎么读这份结果")
    print("=" * 78)
    print("  ρ(|dr|, |dr_deploy|) 高、AP 接近 → |dr| 是内在性质，可部署，P2 改特征。")
    print("  相关低或 AP 掉很多            → |dr| 只在「拿 DFT 当初值」时才成立，")
    print("                                   不能算进可部署收益，P2 换信号源。")
    print("  若 σ 越大衰减越快，说明真实模板起点（偏离更大）会更差 —— 曲线斜率比单点更可信。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
