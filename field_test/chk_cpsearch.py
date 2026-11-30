#!/usr/bin/env python
"""核查 Multiwfn 的临界点搜索过程是否可靠（用户第 2 步要求里的「搜索」一项）。

## 为什么必须查这一步

`audit_topo.py` 只查了「解析」和「配对」：CPprop 文件里的坐标、核序号、几何
重建、键轴归属。但它默认了一件事——**CPprop 里列出的临界点就是体系里真实存
在的全部临界点**。这个假设从来没有被验证过。

Multiwfn 的 CP 搜索是**数值搜索**：从一组起点（核位置、原子对中点）出发做梯
度爬山，找到就记下、找不到就没有。它自己会做 Poincare-Hopf 校验：

    n(3,-3) - n(3,-1) + n(3,+1) - n(3,+3) = 1     （孤立的有限分子）

一旦某个 (3,-1) 被漏掉，这个和就会变成 2、3…，Multiwfn 会打印
`Warning: Poincare-Hopf relationship is not satisfied, some CPs may be missing`。

这条警告对我们是致命的，因为标签的定义完全建立在「有没有」之上：

  · lost = 参照侧有、MLIP 侧没有   → 如果 MLIP 侧只是**没搜到**，这个 lost 是假的
  · new  = MLIP 侧有、参照侧没有   → 如果参照侧只是**没搜到**，这个 new 是假的

而且漏检很可能是**不对称**的：MLIP 几何上 Ti–C 键拉长到 2.5 Å，密度鞍点非常
平，梯度爬山容易走飞；参照几何上键短、鞍点尖锐，容易找到。于是「键被拉长」
这件事会**伪装成**「临界点消失」。这是最坏的一种假阳性——它恰好落在我们想检
测的物理现象上，看起来完全合理。

## 查什么

对每个 run 的 .mwf.log：

1. **CP 计数自洽**：n(3,-3) 是否等于原子数。（不等说明核 CP 都没搜全）
2. **Poincare-Hopf 残差**：50 - 61 + 14 - 1 = ?
3. **是否打了 missing 警告**
4. **搜索调用序列**：`Totally find N new critical points` 出现几次、各次累计多少。
   Multiwfn 的选项 2 = 从核位置搜、3 = 从原子对中点搜。如果某一侧只调了 2 没
   调 3，那两侧的搜索强度就不对等，比较无意义。
5. **最终 CP 总数**：两侧总数差异大说明搜索深度不同。

输出 `eval_out_v2/cpsearch_audit.csv`。

    python chk_cpsearch.py
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# ` (3,-3):    50,   (3,-1):    61,   (3,+1):    14,   (3,+3):     1`
RE_COUNT = re.compile(
    r"\(3,-3\):\s*(\d+),\s*\(3,-1\):\s*(\d+),\s*\(3,\+1\):\s*(\d+),\s*\(3,\+3\):\s*(\d+)")
RE_PH = re.compile(r"Poincare-Hopf verification:\s*(-?\d+)\s*-\s*(\d+)\s*\+\s*(\d+)\s*-\s*(\d+)\s*=\s*(-?\d+)")
RE_FIND = re.compile(r"Totally find\s+(\d+)\s+new critical points")
RE_ATOM = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s*$")


def parse_log(path):
    """返回一个 dict。任何一项读不到就给 None/空，不猜。"""
    counts = None          # 最后一次出现的四元计数
    ph = None              # 最后一次 PH 校验
    finds = []             # 每次搜索找到的累计数
    warn = False
    natom = None

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RE_COUNT.search(line)
            if m:
                counts = tuple(int(g) for g in m.groups())
                continue
            m = RE_PH.search(line)
            if m:
                ph = tuple(int(g) for g in m.groups())
                continue
            m = RE_FIND.search(line)
            if m:
                finds.append(int(m.group(1)))
                continue
            if "Poincare-Hopf relationship is not satisfied" in line:
                warn = True

    # 原子数：从文件头的 "Molecule specification" 段读
    with open(path, encoding="utf-8", errors="replace") as f:
        txt = f.read()
    seg = re.search(r"Molecule specification(.*?)Cartesian", txt, re.S)
    if seg:
        natom = len(RE_ATOM.findall(seg.group(1)))

    return {
        "counts": counts, "ph": ph, "finds": finds, "warn": warn, "natom": natom,
    }


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join(HERE, "logs50"))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out_v2"))
    args = ap.parse_args(argv[1:])

    rows = []
    for fn in sorted(os.listdir(args.logs)):
        if not fn.endswith(".mwf.log"):
            continue
        path = os.path.join(args.logs, fn)
        run_id = fn[:-len(".mwf.log")]
        d = parse_log(path)

        c = d["counts"]
        n33 = c[0] if c else None
        n31 = c[1] if c else None
        n11 = c[2] if c else None
        n13 = c[3] if c else None
        resid = (n33 - n31 + n11 - n13) if c else None
        total = sum(c) if c else None

        # PH 残差应等于 1（孤立有限分子）。残差 1 → 自洽。
        ph_ok = "-" if resid is None else ("是" if resid == 1 else "否")
        # 核 CP 数应正好等于原子数
        nuc_ok = "-" if (n33 is None or d["natom"] is None) else (
            "是" if n33 == d["natom"] else f"否({n33}vs{d['natom']})")

        rows.append({
            "run_id": run_id,
            "mol_id": run_id.split("_")[0].upper(),
            "side": "mlip" if "_mlip" in run_id else "orig",
            "natom": d["natom"] if d["natom"] is not None else "",
            "n_3m3": n33, "n_3m1": n31, "n_11": n11, "n_13": n13,
            "n_total": total,
            "ph_residual": resid if resid is not None else "",
            "ph_ok": ph_ok,
            "nuc_cp_ok": nuc_ok,
            "missing_warn": "1" if d["warn"] else "0",
            "n_search_calls": len(d["finds"]),
            "find_seq": "|".join(str(x) for x in d["finds"]),
        })

    os.makedirs(args.out, exist_ok=True)
    dst = os.path.join(args.out, "cpsearch_audit.csv")
    keys = ["run_id", "mol_id", "side", "natom", "n_3m3", "n_3m1", "n_11", "n_13",
            "n_total", "ph_residual", "ph_ok", "nuc_cp_ok", "missing_warn",
            "n_search_calls", "find_seq"]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    # ---------------- 汇总 ----------------
    n = len(rows)
    bad_ph = [r for r in rows if r["ph_ok"] == "否"]
    bad_nuc = [r for r in rows if str(r["nuc_cp_ok"]).startswith("否")]
    warned = [r for r in rows if r["missing_warn"] == "1"]

    print(f"扫描 {n} 个 run 的 Multiwfn 日志 → {dst}\n")
    print(f"Poincare-Hopf 残差 ≠ 1（自洽）: {len(bad_ph)}/{n}")
    print(f"核 CP 数 ≠ 原子数          : {len(bad_nuc)}/{n}")
    print(f"打了 'some CPs may be missing' 警告: {len(warned)}/{n}")
    print()

    if bad_ph:
        print("残差分布：")
        from collections import Counter
        for k, v in sorted(Counter(r["ph_residual"] for r in bad_ph).items()):
            print(f"  残差 {k}: {v} 个 run")
        print()

    # ---------------- 两侧不对称检查 ----------------
    by_mol = {}
    for r in rows:
        by_mol.setdefault(r["mol_id"], {})[r["side"]] = r

    print("两侧对照（残差 / 搜索次数 / CP 总数）：")
    print(f"{'分子':<10}{'orig 残差':>10}{'mlip 残差':>10}"
          f"{'orig 搜索':>10}{'mlip 搜索':>10}{'orig CP':>9}{'mlip CP':>9}  判定")
    asym = []
    for mol in sorted(by_mol):
        s = by_mol[mol]
        o, m = s.get("orig"), s.get("mlip")
        if not o or not m:
            continue
        ro = o["ph_residual"] if o["ph_residual"] != "" else -99
        rm = m["ph_residual"] if m["ph_residual"] != "" else -99
        flag = ""
        if ro != rm:
            flag = "← 两侧残差不等，搜索深度不对等"
            asym.append(mol)
        elif ro != 1:
            flag = "← 两侧都不可靠"
            asym.append(mol)
        print(f"{mol:<10}{str(o['ph_residual']):>10}{str(m['ph_residual']):>10}"
              f"{str(o['n_search_calls']):>10}{str(m['n_search_calls']):>10}"
              f"{str(o['n_total']):>9}{str(m['n_total']):>9}  {flag}")

    print()
    if asym:
        print(f"⚠ {len(asym)} 个分子至少有一侧搜索不自洽：{', '.join(asym)}")
        print("  这些分子的 lost/new 标签不能直接采信，必须区分「真没有」与「没搜到」。")
    else:
        print("所有分子的两侧 PH 残差都等于 1，搜索自洽。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
