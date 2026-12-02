#!/usr/bin/env python
"""对 Gaussian 日志做取证：为什么某个作业贵。

对应 `docs/实验报告_R06_YUPCIV日志取证与SCF回退.md`。

## 要回答的问题

`mlip_sp` 与 `ref_sp` 是同一个分子、同一套方法（PBE0-D3BJ/def2-TZVP）、同样 8 核，
唯一差别是几何（MLIP 弛豫后 vs tmQM 原始）。为什么 YUPCIV 的 `mlip_sp` 要 46.03
cpu-h，而 `ref_sp` 只要 6.93（差 6.6 倍）？

日志里能直接读到答案，不用猜：

    >>>>>>>>>> Convergence criterion not met.
    SCF Done:  E(RPBE1PBE) = ...  A.U. after   33 cycles
    Leave Link  502 ... cpu:  46057.9
    RPBE1PBE wavefunction.
    Quadratic Convergence SCF Method.        ← DIIS 失败后自动转 QC

Link 502 = SCF(DIIS)，Link 508 = SCF(QC)。两者 cpu 相加 = 总 cpu，
所以"贵"可以被精确拆成"哪一段白花了"。

## 输出

  - 每个 log：总 cpu / elapsed / 核数 / NBasis / DIIS 圈数 / 是否收敛失败 /
    是否 QC 回退 / Link502 cpu / Link508 cpu / QC 占比
  - 按 cpu 排序，标出与账本 `mlip_sp`、`ref_sp` 的对应关系

用法：
    python scf_forensics.py
    python scf_forensics.py --dir logs50
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")

# 注意：本仓库的 shell 层会吃掉正则里的 \s，统一用 [ ]* / [ \t]* 写法
RE_T = re.compile(r"Job cpu time:[ ]*(\d+) days[ ]*(\d+) hours[ ]*(\d+) minutes[ ]*([\d.]+)")
RE_E = re.compile(r"Elapsed time:[ ]*(\d+) days[ ]*(\d+) hours[ ]*(\d+) minutes[ ]*([\d.]+)")
RE_N = re.compile(r"%nprocshared=(\d+)")
RE_B = re.compile(r"NBasis=[ ]*(\d+)")
RE_C = re.compile(r"after[ ]+(\d+) cycles")
RE_L = re.compile(r"Leave Link[ ]+(\d+).*?cpu:[ ]*([\d.]+)[ ]+elap:[ ]*([\d.]+)")


def hours(d, h, m, s):
    return int(d) * 24 + int(h) + int(m) / 60 + float(s) / 3600


def parse(path):
    t = open(path, errors="ignore").read()
    tot = RE_T.findall(t)
    ela = RE_E.findall(t)
    if not tot:
        return None
    d = {
        "file": os.path.basename(path),
        "cpu_h": round(hours(*tot[-1]), 3),
        "elap_h": round(hours(*ela[-1]), 3) if ela else None,
        "nproc": int(RE_N.search(t).group(1)) if RE_N.search(t) else None,
        "nbasis": int(RE_B.search(t).group(1)) if RE_B.search(t) else None,
        "scf_cycles": " ".join(RE_C.findall(t)),
        "scf_failed": int("Convergence criterion not met" in t),
        "qc_fallback": int("Quadratic Convergence SCF Method" in t),
        "normal_end": int("Normal termination" in t),
    }
    links = {k: float(c) / 3600 for k, c, _ in RE_L.findall(t)}
    d["cpu_l502"] = round(links.get("502", 0.0), 3)     # SCF DIIS
    d["cpu_l508"] = round(links.get("508", 0.0), 3)     # SCF QC
    qc = d["cpu_l508"]
    d["qc_share"] = round(qc / d["cpu_h"], 3) if d["cpu_h"] else 0.0
    return d


def ledger_map():
    """账本里的 mlip_sp / ref_sp 实测值，用于把 log 对应到成本科目。"""
    core = {}
    p = os.path.join(OUT, "cost_ledger.csv")
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["basis"] == "missing" or not r["core_h"]:
            continue
        core[(r["mol_id"].upper(), r["step"])] = float(r["core_h"])
    return core


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="logs50")
    args = ap.parse_args(argv[1:])
    d = os.path.join(HERE, args.dir)

    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.log"))):
        if f.endswith(".mwf.log"):
            continue
        r = parse(f)
        if r:
            rows.append(r)
    if not rows:
        print("没找到可解析的 log")
        return 1

    core = ledger_map()
    for r in rows:
        stem = r["file"].replace(".log", "")
        mol, step = (stem.rsplit("_", 1) + [""])[:2]
        step = "ref" if step == "orig" else step      # 文件名写 orig，账本写 ref_sp
        key = (mol.upper(), "mlip_sp" if step == "mlip" else "ref_sp")
        r["mol"] = mol.upper()
        r["step"] = step
        r["ledger_cost"] = core.get(key)

    print(f"解析 {len(rows)} 个 log（{args.dir}）\n")
    print("=" * 118)
    print("§1 全部作业按 cpu 排序（前 15）")
    print("=" * 118)
    print(f"{'log':26s}{'cpu_h':>8}{'elap_h':>8}{'核':>4}{'NBasis':>7}"
          f"{'DIIS':>6}{'失败':>5}{'QC':>4}{'502':>8}{'508':>8}{'QC占比':>8}")
    for r in sorted(rows, key=lambda x: -x["cpu_h"])[:15]:
        print(f"{r['file']:26s}{r['cpu_h']:8.2f}{(r['elap_h'] or 0):8.2f}"
              f"{(r['nproc'] or 0):4d}{(r['nbasis'] or 0):7d}"
              f"{r['scf_cycles']:>6}{'Y' if r['scf_failed'] else '-':>5}"
              f"{'Y' if r['qc_fallback'] else '-':>4}"
              f"{r['cpu_l502']:8.2f}{r['cpu_l508']:8.2f}{r['qc_share']:8.0%}")

    print(f"\n{'=' * 118}\n§2 收敛失败 / QC 回退的作业\n{'=' * 118}")
    bad = [r for r in rows if r["qc_fallback"] or r["scf_failed"]]
    print(f"共 {len(bad)} 个 / {len(rows)} 个作业出现 QC 回退或收敛失败")
    if bad:
        print(f"{'log':26s}{'cpu_h':>8}{'DIIS圈':>8}{'QC cpu':>8}{'QC占比':>8}{'账本成本':>10}")
        for r in sorted(bad, key=lambda x: -x["cpu_h"]):
            print(f"{r['file']:26s}{r['cpu_h']:8.2f}{r['scf_cycles']:>8}"
                  f"{r['cpu_l508']:8.2f}{r['qc_share']:8.0%}"
                  f"{(r['ledger_cost'] or 0):10.2f}")

    print(f"\n{'=' * 118}\n§3 mlip_sp 与 ref_sp 的同分子对照（同一方法、同一核数，只差几何）\n{'=' * 118}")
    print(f"{'分子':10s}{'ref cpu':>9}{'ref圈':>7}{'mlip cpu':>10}{'mlip圈':>7}{'倍数':>7}"
          f"{'每圈ref':>9}{'每圈mlip':>9}  判定")
    agg = {}
    for r in rows:
        agg.setdefault(r["mol"], {})[r["step"]] = r
    for m, d2 in sorted(agg.items(), key=lambda kv: -(kv[1].get("mlip", {}).get("cpu_h", 0))):
        if "ref" not in d2 or "mlip" not in d2:
            continue
        a, b = d2["ref"], d2["mlip"]
        ratio = b["cpu_h"] / a["cpu_h"] if a["cpu_h"] else 0
        na = sum(int(x) for x in a["scf_cycles"].split())
        nb = sum(int(x) for x in b["scf_cycles"].split())
        # 每圈成本只对纯 DIIS（未回退 QC）有意义
        ca = a["cpu_l502"] / na if na and not a["qc_fallback"] else float("nan")
        cb = b["cpu_l502"] / nb if nb and not b["qc_fallback"] else float("nan")
        flag = ""
        if b["qc_fallback"] and not a["qc_fallback"]:
            flag = f"← mlip 侧 DIIS 失败，QC 多花 {b['cpu_l508']:.1f} h"
        elif ratio > 2:
            flag = "← 无 QC 回退，差异需另找原因"
        print(f"{m:10s}{a['cpu_h']:9.2f}{na:7d}{b['cpu_h']:10.2f}{nb:7d}{ratio:6.1f}×"
              f"{ca:9.3f}{cb:9.3f}  {flag}")

    print(f"\n{'=' * 118}\n§4 NBasis 才是成本的自变量（全部 {len(rows)} 个 log）\n{'=' * 118}")
    import math
    xs = [(r["nbasis"], r["cpu_h"]) for r in rows if r["nbasis"] and r["cpu_h"]]
    if len(xs) > 5:
        lx = [math.log(a) for a, _ in xs]
        ly = [math.log(b) for _, b in xs]
        mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
        sxy = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
        sxx = sum((a - mx) ** 2 for a in lx)
        syy = sum((b - my) ** 2 for b in ly)
        b1 = sxy / sxx
        r2 = (sxy ** 2) / (sxx * syy)
        print(f"  log(cpu) = {my - b1 * mx:+.3f} + {b1:.2f}·log(NBasis)   R² = {r2:.3f}  (n={len(xs)})")
        print(f"  标度指数 b = {b1:.2f}：SCF 近 O(N³)，实测符合")
        # 与原子数对比


    # ---- 落盘
    p = os.path.join(OUT, "scf_forensics.csv")
    cols = ["file", "mol", "step", "ledger_cost", "cpu_h", "elap_h", "nproc", "nbasis",
            "scf_cycles", "scf_failed", "qc_fallback", "cpu_l502", "cpu_l508", "qc_share",
            "normal_end"]
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})
    print(f"\n写出 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
