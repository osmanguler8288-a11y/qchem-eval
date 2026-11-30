#!/usr/bin/env python
"""用 Multiwfn 自己的键路径清单重建分子图，做权威的拓扑差分。

## 为什么这是最强的一版核查

前面所有归属判断都是**几何启发式**：把 BCP 投到键轴上，看沿轴位置和垂距。
`audit_topo.py` 用 t∈(0.15,0.85) + dperp<0.55，`audit_topo_search.py` 再加归属判定。
但 `run_qtaim.sh` 的注释里已经把这件事说清楚了：

  > 「最近的两个核」「夹角最接近 180°」「到线段垂距最小」这三种几何启发式
  > 在这类拥挤的金属有机体系里都会错判（实测 Cl3-H22 的临界点周围 1.7~1.9 Å
  > 内有三个原子），而路径摘要给的是 Multiwfn 自己算出来的拓扑连通性。

**路径摘要一直都在日志里**，只是从没被用过。Multiwfn 的选项 8 生成
「连接 (3,-3) 与 (3,-1) 的键路径」，选项 0 打印：

    Path    1,    CP:   51 (3,-1) --> CP:    1 (3,-3)   Length:  0.72832 Bohr

每个 (3,-1) 恰好出现在两条路径里，连到两个核临界点。把 (3,-3) 的 CP 序号换成
`Corresponding nucleus` 给的核序号，就得到一张**原子–原子邻接表**——这是
Multiwfn 认定的成键关系，不是我们猜的。

于是「这根键的临界点还在不在」这个问题有了直接答案：查图里有没有这条边。

## 但这条也不能证明「搜索没漏」

图是「找到了哪些 CP」的产物。没搜到的 BCP 当然不在图里。所以这一版能定死的
是**归属**（某条标签的方向对不对、有没有配错），定不死**存在性**。

两者合起来才有意义：
  · 图里有这条边，但标签说 lost  → **标签错**，可以确定
  · 图里没有这条边，标签说 lost   → 与标签一致，但仍可能是搜索漏了

    python audit_graph.py
    python audit_graph.py -v
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")
QDIR = os.path.join(HERE, "qtaim50")
LOGDIR = os.path.join(HERE, "logs50")

RE_CPHEAD = re.compile(r"CP\s+(\d+),\s*Type\s*\(\s*([0-9-]+)\s*,\s*([0-9+-]+)\s*\)")
RE_NUC = re.compile(r"Corresponding nucleus:\s*(\d+)\(\s*([A-Za-z]+)\s*\)")
RE_PATH = re.compile(r"CP:\s*(\d+)\s*\(3,-1\)\s*-->\s*CP:\s*(\d+)\s*\(3,-3\)")


def cp_index(path):
    """CPprop → {cp 序号: {'type': '3,-1', 'nuc': k 或 None, 'rho': float}}"""
    out, cur, idx = {}, None, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            s = ln.strip()
            m = RE_CPHEAD.search(s)
            if m:
                idx = int(m.group(1))
                cur = {"type": f"{m.group(2)},{m.group(3)}", "nuc": None, "rho": None}
                out[idx] = cur
                continue
            if cur is None:
                continue
            if s.startswith("Corresponding nucleus"):
                mm = RE_NUC.search(s)
                if mm:
                    cur["nuc"] = int(mm.group(1))
            elif s.startswith("Density of all electrons"):
                cur["rho"] = float(s.split(":", 1)[1])
    return out


def paths(log_path):
    """日志 → [(bcp_cp_idx, nuc_cp_idx), ...]"""
    out = []
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = RE_PATH.search(ln)
            if m:
                out.append((int(m.group(1)), int(m.group(2))))
    return out


def graph_for(mol, side, run_id):
    """返回 (edge set, err)。edge = frozenset({a, b})，a/b 是 1-based 核序号。"""
    low = mol.lower()
    if side == "mlip" and run_id.endswith("/mn100"):
        cpf = os.path.join(QDIR, f"{low}_mlip_mn100.CPprop.txt")
        logf = os.path.join(LOGDIR, f"{low}_mlip_mn100.mwf.log")
    else:
        cpf = os.path.join(QDIR, f"{low}_{side}.CPprop.txt")
        logf = os.path.join(LOGDIR, f"{low}_{side}.mwf.log")
    if not (os.path.exists(cpf) and os.path.exists(logf)):
        return None, f"缺文件 {os.path.basename(cpf)} / {os.path.basename(logf)}"

    cps = cp_index(cpf)
    ps = paths(logf)
    if not ps:
        return None, "日志里没有路径摘要（选项 8 没执行？）"

    by_bcp = defaultdict(set)
    for bcp, nuc in ps:
        k = cps.get(nuc, {}).get("nuc")
        if k is None:
            continue
        by_bcp[bcp].add(k)
    edges = set()
    for bcp, ns in by_bcp.items():
        if len(ns) == 2:
            edges.add(frozenset(ns))
    return edges, ""


def name2idx(bond):
    a, b = bond.split("-")
    ia = int("".join(c for c in a if c.isdigit()))
    ib = int("".join(c for c in b if c.isdigit()))
    return ia, ib


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--forces", default=os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    args = ap.parse_args(argv[1:])

    global af
    af = {k: v for k, v in json.load(open(args.forces, encoding="utf-8")).items()
          if "error" not in v}

    units = [r for r in csv.DictReader(open(os.path.join(OUT, "units.csv"), encoding="utf-8"))]
    scope = [r for r in units if r["status"] in ("lost", "new")]
    scope.sort(key=lambda r: (r["status"], r["run_id"]))

    # 先建所有分子的两侧图
    mols = sorted({r["mol_id"] for r in units})
    graphs = {}
    for mol in mols:
        for side, run in (("orig", f"{mol}/mn20"), ("mlip", f"{mol}/mn20")):
            g, err = graph_for(mol, side, run)
            graphs[(mol.upper(), side)] = (g, err)

    ok = sum(1 for (g, e) in graphs.values() if g is not None)
    print(f"图重建：{ok}/{len(graphs)} 个 (分子, 侧) 成功")
    bad = [(k, e) for k, (g, e) in graphs.items() if g is None]
    if bad:
        for k, e in bad[:6]:
            print(f"  失败 {k}: {e}")

    # ---------------- 逐条对照 ----------------
    hdr = (f"{'run':<16}{'bond':<10}{'st':<5}"
           f"{'参照侧图':>10}{'MLIP侧图':>10}{'键是':>7}  判定")
    print()
    print(hdr)
    print("-" * (len(hdr) + 12))

    rows, tally = [], {}
    for r in scope:
        run, mol, st = r["run_id"], r["mol_id"], r["status"]
        i, j = name2idx(r["bond"])
        e = frozenset((i, j))
        g_ref, _ = graphs.get((mol.upper(), "orig"), (None, ""))
        g_ml, _ = graphs.get((mol.upper(), "mlip"), (None, ""))

        def fmt(g):
            if g is None:
                return "?"
            return "有" if e in g else "无"

        fr, fm = fmt(g_ref), fmt(g_ml)
        if st == "lost":
            verdict = ("★ 标签错：图里这条边两侧都有" if fm == "有"
                       else ("与标签一致" if fm == "无" and fr == "有" else "参照侧也对不上"))
        else:
            verdict = ("★ 标签错：参照侧图里也有这条边" if fr == "有"
                       else ("与标签一致" if fr == "无" and fm == "有" else "MLIP侧也没有"))

        key = "contradict" if "标签错" in verdict else ("agree" if "一致" in verdict else "other")
        tally[key] = tally.get(key, 0) + 1

        print(f"{run:<16}{r['bond']:<10}{st:<5}{fr:>10}{fm:>10}"
              f"{r['elem_pair'] if r['elem_pair'] else r['bond'][:7]:>7}  {verdict}")
        rows.append({
            "run_id": run, "mol_id": mol, "bond": r["bond"], "status": st,
            "edge_in_ref_graph": fr, "edge_in_mlip_graph": fm,
            "verdict": verdict, "code": key,
        })

    print()
    print(f"共 {len(rows)} 条：")
    print(f"  与 Multiwfn 图一致        : {tally.get('agree', 0)} 条")
    print(f"  ★ 与 Multiwfn 图矛盾      : {tally.get('contradict', 0)} 条")
    print(f"  两侧都对不上（需再看）     : {tally.get('other', 0)} 条")

    # ---------------- 全图差分（不局限于 scope） ----------------
    print()
    print("=" * 78)
    print("全分子图差分：参照图 − MLIP图（这才是「拓扑变化」的严格定义）")
    print("=" * 78)

    # 化学合理性：共价半径和的 1.3 倍以内才算「可能是化学键」。
    # 这一步很重要 —— 图里出现「H···H 2.53 Å」「I···H 3.55 Å」这种边，说明搜索
    # 在长程接触上也会凭空找出临界点、也会在微小几何变化后丢掉。这类边一翻，
    # 「拓扑变化」这个词就没法再等同于「化学键变化」。
    RCOV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
            "P": 1.07, "S": 1.05, "Cl": 1.02, "Ti": 1.60, "I": 1.39}

    def plausible(elem_a, elem_b, r):
        ra, rb = RCOV.get(elem_a), RCOV.get(elem_b)
        if ra is None or rb is None or r != r:
            return None
        return r <= 1.3 * (ra + rb)

    print(f"{'分子':<9}{'边(参照)':>9}{'边(MLIP)':>10}{'消失':>6}{'新增':>6}"
          f"{'其中化学上不像键的':>19}")
    scope_edges = defaultdict(set)
    for r in scope:
        scope_edges[(r["run_id"].split("/")[0].upper(), r["status"])].add(r["bond"])

    diff_out = []
    n_edge = n_spurious = 0
    for mol in mols:
        g0, _ = graphs.get((mol.upper(), "orig"), (None, ""))
        g1, _ = graphs.get((mol.upper(), "mlip"), (None, ""))
        if g0 is None or g1 is None:
            continue
        run = f"{mol}/mn20"
        sym = af[run]["symbols"] if run in af else None
        p_ref = np.array(af[run]["pos_start"]) if run in af else None
        p_ml = np.array(af[run]["pos_end"]) if run in af else None

        gone = g0 - g1
        new = g1 - g0
        sp = 0
        for kind, es in (("消失", gone), ("新增", new)):
            for e in sorted(es, key=lambda x: sorted(x)):
                a, b = sorted(e)
                r_ml = (float(np.linalg.norm(p_ml[a - 1] - p_ml[b - 1]))
                        if p_ml is not None else float("nan"))
                r_rf = (float(np.linalg.norm(p_ref[a - 1] - p_ref[b - 1]))
                        if p_ref is not None else float("nan"))
                ea = sym[a - 1] if sym and a <= len(sym) else "?"
                eb = sym[b - 1] if sym and b <= len(sym) else "?"
                ok = plausible(ea, eb, r_ml)
                if ok is False:
                    sp += 1
                n_edge += 1
                diff_out.append({
                    "mol_id": mol, "kind": kind, "a": a, "b": b,
                    "elem_a": ea, "elem_b": eb,
                    "r_ref_A": f"{r_rf:.3f}", "r_mlip_A": f"{r_ml:.3f}",
                    "chem_plausible": "" if ok is None else ("1" if ok else "0"),
                })
        n_spurious += sp
        print(f"{mol:<9}{len(g0):>9}{len(g1):>10}{len(gone):>6}{len(new):>6}"
              f"{f'{sp}/{len(gone) + len(new)}':>19}")

    print(f"\n合计 {n_edge} 条变边，其中 {n_spurious} 条"
          f"（{n_spurious / n_edge:.0%}）按共价半径判据「不像化学键」"
          f"（判据：r > 1.3 ×(r_i + r_j)）。")
    print("这些边在微小几何变化后成批出现/消失，说明临界点搜索在长程接触上是")
    print("不稳定的 —— 这直接支持「拓扑变化 ≠ 化学键变化」，也说明必须先做定向重搜。")

    if diff_out:
        dst = os.path.join(OUT, "graph_diff.csv")
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(diff_out[0].keys()))
            w.writeheader()
            w.writerows(diff_out)
        print(f"\n→ {dst}")

    dst2 = os.path.join(OUT, "graph_label_check.csv")
    if rows:
        with open(dst2, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"→ {dst2}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
