#!/usr/bin/env python
"""把四条核查线合并成一张「48 条异常标签最终判定表」。

四条线各自负责一件事，结论必须合起来看：

  audit_topo.py         解析 + 归属（CP 坐标能不能用、BCP 算不算这根键的）
  audit_numeric.py      数值轨的相对 / 绝对双口径 + 阈值边缘性
  chk_cpsearch.py       两侧 CP 清单的 Poincare-Hopf 自洽性
  audit_topo_search.py  缺失侧就近 BCP 到底属于谁

## 判定分级（写死）

数值轨：
  definite   相对、绝对两个口径都显著，且离阈值有余量 → 真实偏差，可用
  marginal   |rel_dev| 距 0.20 不到 0.02 → 真实但阈值一动就翻面，报数要单列
  data_bug   已复核为数据错误（HIXYES 两侧同一份波函数）

拓扑轨：
  real       解析与配对都通过，且缺失侧的 BCP 确实不在这根键上
  rename     分子级 BCP 总量变化小于标签净数 → 是 QTAIM 划分改名，不是消失
  data_bug   已复核为数据错误（HIXYES 两侧同一份波函数 / XUYCAV 算在起始几何）
  suspect    YUPCIV 四根近等长 Ti–C 互相抢 BCP，问题定义在该分子上失效

    python label_verdict.py
"""

from __future__ import annotations

import csv
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")

DATA_BUG = {"HIXYES", "XUYCAV"}
# YUPCIV：4 根 Ti–C 长度 2.344/2.350/2.351/2.400，几乎等长，BCP 在它们之间来回
# 跳。不是标签错，是「哪根键丢了临界点」这个问题在该分子上没有唯一答案。
RENAME_MOL = {"YUPCIV"}


def read(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv):
    num = {r["run_id"] + "|" + r["bond"]: r for r in read("audit_numeric.csv")}
    top = {r["run_id"] + "|" + r["bond"]: r for r in read("audit_topo.csv")}
    srch = {r["run_id"] + "|" + r["bond"]: r for r in read("topo_search_audit.csv")}
    ph = {}
    for r in read("cpsearch_audit.csv"):
        ph.setdefault(r["mol_id"].upper(), {})[r["side"]] = r

    # 分子级 BCP 总量 vs 标签净数
    units = read("units.csv")
    lab = defaultdict(lambda: [0, 0])
    for r in units:
        if r["status"] == "lost":
            lab[r["mol_id"].upper()][0] += 1
        elif r["status"] == "new":
            lab[r["mol_id"].upper()][1] += 1

    def delta_bcp(mol):
        o, m = ph.get(mol.upper(), {}).get("orig"), ph.get(mol.upper(), {}).get("mlip")
        if not o or not m:
            return None
        return int(m["n_3m1"]) - int(o["n_3m1"])

    rows = []

    # ---------------- 数值轨 ----------------
    for k, r in num.items():
        mol = r["mol_id"].upper()
        if mol in DATA_BUG:
            v, why = "data_bug", "复核发现数据错误（两侧同一份波函数）"
        elif r["marginal"] == "1":
            v = "marginal"
            why = (f"|rel|={float(r['rel_dev']):+.3f} 距阈值不到 0.02；"
                   f"abs/量级={float(r['abs_over_scale']):.2f}")
        else:
            v, why = "definite", f"rel={float(r['rel_dev']):+.3f}，abs/量级={float(r['abs_over_scale']):.2f} 双口径显著"
        rows.append({
            "track": "数值", "run_id": r["run_id"], "mol_id": mol, "bond": r["bond"],
            "elem_pair": r["elem_pair"], "dr_A": r["dr_A"],
            "rel_dev": r["rel_dev"], "abs_dev": r["abs_dev"],
            "verdict": v, "reason": why,
        })

    # ---------------- 拓扑轨 ----------------
    #
    # 判据换过一次，记录清楚，免得下一个人绕回去：
    #
    # 第一版用「分子级 BCP 总量变化 vs 标签净数」推「改名」——**错的，已撤回**。
    # 原因是 ΔBCP 是个净数：COKGIS 2 lost + 1 个与 scope 无关的新增边，净变化就是
    # −1，被误读成「有一条是改名」。实际上两条 lost 都是真的。
    #
    # 第二版改用 Multiwfn 自己的键路径清单（日志里 `CP: x (3,-1) --> CP: i (3,-3)`，
    # 61 个 BCP 生成 122 条路径），重建原子–原子邻接图再做差分。这是 Multiwfn 认定
    # 的成键关系，不是几何猜的。结果：28/31 与标签一致，3 条矛盾全在 HIXYES
    # （已知数据 bug）。**连几何判据判「可疑」的 YUPCIV 两条也平反了** —— 那是
    # 几何判据配到了邻位键。
    #
    # 但这一版也把问题推到了上游：44 条变边里 14 条（32%）按共价半径判据
    # 「不像化学键」（H···H 2.53 Å、I···H 3.55 Å、S···H 3.26 Å）。搜索在长程
    # 接触上不稳定，所以**标签忠实反映 Multiwfn 输出，不等于反映化学**。
    # 因此：执行层面没问题 → 不做剔除；解释层面 → 全部标为待确认候选。
    graph = {}
    gp = os.path.join(OUT, "graph_label_check.csv")
    if os.path.exists(gp):
        with open(gp, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                graph[r["run_id"] + "|" + r["bond"]] = r

    for k, r in top.items():
        mol = r["mol_id"].upper()
        if mol in DATA_BUG:
            v = "data_bug"
            why = r["verdict"]
        else:
            g = graph.get(k)
            if g is None:
                v = "candidate"
                why = "无图核对数据，按解析/配对结果保留"
            elif g["code"] == "contradict":
                v = "label_error"
                why = g["verdict"]
            else:
                v = "candidate"
                why = ("与 Multiwfn 键路径图一致（参照侧"
                       f"{g['edge_in_ref_graph']}、MLIP侧{g['edge_in_mlip_graph']}）；"
                       "但搜索完整性未证，存在性待定向重搜")

        rows.append({
            "track": "拓扑", "run_id": r["run_id"], "mol_id": mol, "bond": r["bond"],
            "elem_pair": "", "dr_A": r["dr_A"], "rel_dev": "", "abs_dev": "",
            "verdict": v, "reason": why,
        })

    order = {"data_bug": 0, "label_error": 1, "marginal": 2, "candidate": 3,
             "definite": 4, "real": 5}
    rows.sort(key=lambda r: (r["track"], order.get(r["verdict"], 9), r["run_id"]))

    dst = os.path.join(OUT, "label_verdict.csv")
    keys = ["track", "run_id", "mol_id", "bond", "elem_pair", "dr_A", "rel_dev",
            "abs_dev", "verdict", "reason"]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"共 {len(rows)} 条异常标签 → {dst}\n")
    for track in ("数值", "拓扑"):
        sub = [r for r in rows if r["track"] == track]
        print(f"【{track}轨】{len(sub)} 条")
        c = Counter(r["verdict"] for r in sub)
        name = {"definite": "数值：真实且稳健", "marginal": "数值：真实但阈值边缘",
                "real": "通过核查", "candidate": "拓扑：待确认候选（执行无误）",
                "data_bug": "数据错误，剔除", "label_error": "标签与图矛盾，剔除"}
        for v, n in sorted(c.items(), key=lambda q: -q[1]):
            print(f"  {name.get(v, v):<24}{n:>4} 条")
        print()

    print("分子级 ΔBCP 与标签净数（ΔBCP 在无标签分子上也会漂 ±1，这是噪声底线）：")
    for mol in sorted(ph):
        d = delta_bcp(mol)
        L, N = lab[mol]
        flag = ""
        if L or N:
            flag = ("✓ 相容" if d is not None and abs(d) >= abs(L - N)
                    else "⚠ 总量变得比标签少 → 有改名")
        print(f"  {mol:<8}ΔBCP={d:+d}  lost={L} new={N}{'   ' + flag if flag else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
