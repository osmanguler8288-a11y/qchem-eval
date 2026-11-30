#!/usr/bin/env python3
"""逐条核对：每条拓扑标签的「CP 缺失侧」，那次 Multiwfn 搜索本身是否自洽。

## 为什么要单独做这一步

`chk_cpsearch.py` 只回答了「57 份日志里有 34 份不可靠」这个**全局**问题，
回答不了「**这一条**标签的缺失，是不是因为那一次搜索漏了」。

关键是把方向搞对：
  · lost 标签 —— 缺的是 MLIP 侧 → 要检查 MLIP 侧那次搜索
  · new  标签 —— 缺的是参照侧 → 要检查参照侧那次搜索

判「干净」用两条**同时**满足：
  · `Poincare-Hopf verification` 残差 == 1（孤立有限分子的理论值）
  · 没有打 `some CPs may be missing` 警告

## 这个判据的强弱要说清

**强**：残差 != 1 或打警告，等于 Multiwfn 自己承认这份清单不全 → 该条标签的「缺失」
      完全可以用漏搜解释，不能当证据。
**弱**：残差 == 1 且无警告，只说明「这份清单自洽」，不排除「漏一个 (3,-1) 同时
      多一个假的 (3,+1)」这种互相抵消。所以干净 != 证明，只是「找不到漏搜的迹象」。

结论是**分层**的，不是二分的：
  · 缺失侧干净   → 该条标签证据最强，可以当「很可能真的发生了」
  · 缺失侧不干净 → 该条标签不能用，只能等定向重搜

用法：
    python label_search_check.py
"""

from __future__ import annotations

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")


def load_search(path):
    """run_id -> (ph_residual:int, missing_warn:bool, n_3m1:int)"""
    d = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[r["run_id"]] = {
                "ph": int(r["ph_residual"]),
                "warn": r["missing_warn"] == "1",
                "n_bcp": int(r["n_3m1"]),
            }
    return d


def load_status(path):
    """(run_id, bond) -> 'lost' / 'new'，来自 audit_graph.py 的图核对。"""
    d = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[(r["run_id"], r["bond"])] = r["status"]
    return d


def key_for(run_id, side, available):
    """把 label 的 run_id（形如 COKGIS/mn20、TISHEI/mn100）映射到日志 run_id。

    日志命名有三套风格（历史原因，不能统一改，改了就对不上已有文件）：
      · 大多数：{MOL}_orig / {MOL}_mlip（大写）
      · 早期三个分子：barqiv / tishei / xuycav（小写）
      · TISHEI 的 mn100 只跑了 mlip 侧：tishei_mlip_mn100
    """
    mol = run_id.split("/")[0].lower()
    if "mn100" in run_id and side == "mlip":
        return "tishei_mlip_mn100"
    return available.get(f"{mol}_{side}")


def main(argv):
    search = load_search(os.path.join(OUT, "cpsearch_audit.csv"))
    status = load_status(os.path.join(OUT, "graph_label_check.csv"))
    available = {k.lower(): k for k in search}

    verdict_path = os.path.join(OUT, "label_verdict.csv")
    labels = []
    with open(verdict_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["track"] != "拓扑":
                continue
            labels.append(r)

    rows = []
    for r in labels:
        k = (r["run_id"], r["bond"])
        st = status.get(k, "")
        if st not in ("lost", "new"):
            continue
        absent = "mlip" if st == "lost" else "orig"
        log_id = key_for(r["run_id"], absent, available)
        s = search.get(log_id)
        if s is None:
            rows.append({**r, "status": st, "absent_side": absent,
                         "log_id": "", "ph": "", "warn": "", "clean": "",
                         "note": "无对应日志"})
            continue
        clean = (s["ph"] == 1 and not s["warn"])
        if clean:
            note = "缺失侧搜索自洽，找不到漏搜迹象"
        elif s["ph"] != 1 and s["warn"]:
            note = f"缺失侧残差 {s['ph']:+d} 且有警告 → 可用漏搜解释"
        elif s["ph"] != 1:
            note = f"缺失侧残差 {s['ph']:+d} → 清单不自洽"
        else:
            note = "缺失侧有 missing 警告"
        rows.append({**r, "status": st, "absent_side": absent, "log_id": log_id,
                     "ph": s["ph"], "warn": int(s["warn"]), "clean": int(clean),
                     "note": note})

    out = os.path.join(OUT, "label_search_check.csv")
    cols = ["run_id", "mol_id", "bond", "status", "absent_side", "log_id",
            "ph", "warn", "clean", "verdict", "note"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    c = sum(1 for r in rows if r["clean"] == 1)
    print(f"拓扑标签 {n} 条｜缺失侧搜索干净 {c} 条（{c / n:.0%}）\n")
    print(f"{'run':15s}{'bond':10s}{'缺在':6s}{'日志':22s}{'残差':5s}{'警告':4s} 判读")
    for r in rows:
        mark = "✓" if r["clean"] == 1 else "✗"
        print(f"{r['run_id']:15s}{r['bond']:10s}{r['absent_side']:6s}"
              f"{r['log_id']:22s}{str(r['ph']):5s}{str(r['warn']):4s} {mark} {r['note']}")

    if c:
        print(f"\n证据最强的 {c} 条（缺失侧自洽，优先定向重搜验证，成本最低）：")
        for r in rows:
            if r["clean"] == 1:
                print(f"  {r['run_id']:15s}{r['bond']:10s}{r['status']}")
    print(f"\n-> {os.path.relpath(out, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
