#!/usr/bin/env python3
"""第 1 步交付：标签复核表（三类分级 + 重搜靶子清单）。

## 这份表要解决的第一个问题不是「哪条标签可疑」，而是「有没有基准」

v0.9 的分级只看**缺失侧**（lost 看 MLIP 侧，new 看参照侧）那一次搜索是否自洽。
但一条拓扑标签是**两侧相减**得到的结论，两侧都得站得住。所以这里改成看**成对**：

    两侧清单都自洽  → 这条标签的基准成立，可以谈「确认变化」
    任一侧不自洽    → 基准不成立，只能落「待重搜」或「仍不可判定」

## 结果（本地可复现，见控制台）

28 个分子里，两侧清单都自洽的只有 **8 个**，而这 8 个**一条拓扑标签都没有**。
其余 20 个分子承担了全部 27 条拓扑候选。

Fisher 精确检验（0/8 对 12/8）双尾 p = 8.4e-3。

**这不是证明「标签都是假的」**，因为存在一个共同原因假说：几何扰动大的结构
CP 更弥散、搜索更难，同时确实发生了拓扑变化。这个假说可检验 ——
看两组分子的几何扰动是否不同。结果是 **不同不了**：
健全组 max|dr| 中位 0.058、其余组 0.068（Mann-Whitney p = 0.912），
且全库扰动最大的 QOLPEM（0.448 Å）就在健全组里，它没有任何拓扑变化。
所以「扰动大→搜索难+真有变化」这条解释在这批数据上找不到支撑。

## 三类的定义（对应本轮计划的完成标准）

  confirmed      确认变化    两侧清单都自洽，且有图证据。目前 **0 条**。
  missed        搜索漏点    缺失侧清单不自洽，可用漏搜解释。这是**待验证**，
                            不是已经证实为漏搜 —— 重搜之前不能叫「已确认漏点」。
  undetermined  仍不可判定  缺失侧自洽但对侧不自洽：单侧看着没问题，
                            基准却建不起来。

**不把存疑记录当正常**：missed 与 undetermined 合计 27 条，全部不计入「正常」。

## 靶子清单的顺序怎么排

  优先级 1  两侧已自洽的 8 个分子 —— 天然的正常对照。重搜只需确认「仍然没有变化」。
            这是唯一能给我们「已验证的负例」的地方，成本最低、信息量最高。
  优先级 2  TISHEI/mn20 Ti1–C9 —— v0.9 的头号案例（参照侧残差 0 有警告、
            MLIP 侧残差 1 无警告），重搜能直接判它是真是假。
  优先级 3  其余 11 个分子 —— 在健全化的清单上重搜，看那 26 条还剩几条。

用法：
    python label_review_table.py
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")

# 数据 bug 分子：两侧喂了同一份波函数 / 算在起始几何上。任何口径下都剔。
DATA_BUG_MOL = {"HIXYES", "XUYCAV"}


def load_search():
    """run_id -> {ph, warn, n_bcp}"""
    d = {}
    with open(os.path.join(OUT, "cpsearch_audit.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[r["run_id"]] = {
                "ph": int(r["ph_residual"]) if r["ph_residual"] else None,
                "warn": r["missing_warn"] == "1",
                "n_bcp": int(r["n_3m1"]) if r["n_3m1"] else None,
            }
    return d


def pair_runs(search):
    """分子 -> (orig_log_id, mlip_log_id)。

    三套命名风格是历史遗留，改了就与已有文件对不上，所以这里只做映射不做统一：
      · 大多数：{MOL}_orig / {MOL}_mlip（大写）
      · 早期三个：barqiv / tishei / xuycav（小写）
      · TISHEI mn100 只跑了 mlip 侧：tishei_mlip_mn100
    """
    lo = {k.lower(): k for k in search}
    out = {}
    for k in search:
        if not k.lower().endswith("_orig"):
            continue
        mol = k[:-5]
        m = lo.get(mol.lower() + "_mlip")
        if m:
            out[mol.upper()] = (k, m)
    return out


def sides_for(run_id, pairs, search):
    """(orig_log, mlip_log)，按 run 而非按分子解析。

    TISHEI 有 mn20 / mn100 两趟，mn100 只跑了 mlip 侧（tishei_mlip_mn100）。
    如果按分子取，mn100 的标签会去配 mn20 的日志 —— 结论碰巧一样，
    但那是运气，不是正确性。
    """
    mol = run_id.split("/")[0].upper()
    pr = pairs.get(mol)
    if pr is None:
        return None, None
    o, m = pr
    if "mn100" in run_id:
        lo = {k.lower(): k for k in search}
        m = lo.get("tishei_mlip_mn100", m)
    return o, m


def self_consistent(s):
    """清单自洽 = Poincaré–Hopf 残差 == 1（孤立有限分子理论值）且无 missing 警告。

    残差是**原始和** n(3,-3) − n(3,-1) + n(3,+1) − n(3,+3)，不是偏差。
    对任何孤立有限分子，完整且正确的临界点集合必须满足它等于 1。
    不满足 ⇒ Multiwfn 自己承认这份清单不全。
    """
    return s["ph"] == 1 and not s["warn"]


def mwu_p(a, b):
    """Mann-Whitney U，双侧正态近似。只为判断「两组有没有差别」，不追求精确 p。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    allv = np.concatenate([a, b])
    order = allv.argsort()
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    U = ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2
    mu = len(a) * len(b) / 2
    sd = (len(a) * len(b) * (len(a) + len(b) + 1) / 12) ** 0.5
    z = (U - mu) / sd
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, p


def main(argv):
    search = load_search()
    pairs = pair_runs(search)

    # 每分子几何扰动（max|dr|），用来验「健全组是不是本来就更干净」
    dr = defaultdict(list)
    with open(os.path.join(OUT, "units.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dr_A"]:
                dr[r["mol_id"]].append(abs(float(r["dr_A"])))

    # 标签
    verds = list(csv.DictReader(open(os.path.join(OUT, "label_verdict.csv"),
                                     encoding="utf-8")))
    graph = {(r["run_id"], r["bond"]): r
             for r in csv.DictReader(open(os.path.join(OUT, "graph_label_check.csv"),
                                          encoding="utf-8"))}

    # 每分子坏键数（剔除 data_bug）
    bad = defaultdict(lambda: Counter())
    for r in verds:
        if r["verdict"] == "data_bug" or r["mol_id"] in DATA_BUG_MOL:
            continue
        bad[r["run_id"]][r["track"]] += 1

    # ---------- 分子级：两侧是否都自洽 ----------
    mol_rows = []
    for mol, (o, m) in sorted(pairs.items()):
        so, sm = search[o], search[m]
        clean = self_consistent(so) and self_consistent(sm)
        n_topo = sum(v for k, v in bad.items() if k.split("/")[0].upper() == mol
                     for v in [bad[k].get("拓扑", 0)])
        n_num = sum(bad[k].get("数值", 0) for k in bad if k.split("/")[0].upper() == mol)
        mx = max(dr.get(mol, [0.0])) if dr.get(mol) else float("nan")
        mol_rows.append({
            "mol": mol, "orig_log": o, "mlip_log": m,
            "ph_orig": so["ph"], "warn_orig": int(so["warn"]),
            "ph_mlip": sm["ph"], "warn_mlip": int(sm["warn"]),
            "pair_clean": int(clean), "n_topo": n_topo, "n_numeric": n_num,
            "max_abs_dr": round(mx, 4) if mx == mx else "",
        })

    print("=" * 84)
    print("一、分子级：一条拓扑标签要站得住，两侧的清单都得站得住")
    print("=" * 84)
    print(f"{'分子':10s}{'ph(orig/mlip)':>15s}{'两侧自洽':>9s}{'拓扑坏键':>9s}{'数值坏键':>9s}")
    for r in mol_rows:
        mark = "✓" if r["pair_clean"] else "✗"
        print(f"  {r['mol']:10s}{str(r['ph_orig'])+' / '+str(r['ph_mlip']):>15s}"
              f"{mark:>9s}{r['n_topo']:>9d}{r['n_numeric']:>9d}")

    a = sum(1 for r in mol_rows if r["pair_clean"] and r["n_topo"] > 0)
    b = sum(1 for r in mol_rows if r["pair_clean"] and r["n_topo"] == 0)
    c = sum(1 for r in mol_rows if not r["pair_clean"] and r["n_topo"] > 0)
    d = sum(1 for r in mol_rows if not r["pair_clean"] and r["n_topo"] == 0)
    n = a + b + c + d

    def comb(nn, kk):
        return math.comb(nn, kk)

    def p_tab(x):
        return comb(a + b, x) * comb(c + d, c + a - x) / comb(n, a + c)

    obs = p_tab(a)
    tail = sum(p_tab(x) for x in range(0, min(a + b, a + c) + 1)
               if p_tab(x) <= obs + 1e-12)

    print(f"\n  2×2：两侧自洽 & 有拓扑标签 {a}｜自洽 & 无 {b}｜"
          f"不自洽 & 有 {c}｜不自洽 & 无 {d}")
    print(f"  Fisher 精确检验双尾 p = {tail:.2e}")
    print(f"  ⇒ 全部 {c} 个有拓扑标签的分子都在『至少一侧清单不自洽』那组；")
    print(f"     {b} 个两侧自洽的分子，一条拓扑变化都没有。")

    # ---------- 这个分离能不能用「几何扰动」解释 ----------
    g1 = [r["max_abs_dr"] for r in mol_rows if r["pair_clean"] and r["max_abs_dr"] != ""]
    g2 = [r["max_abs_dr"] for r in mol_rows if not r["pair_clean"] and r["max_abs_dr"] != ""]
    z, p = mwu_p(g1, g2)
    print(f"\n  共同原因假说检验：扰动大的结构 CP 更弥散 → 搜索更难，同时真有变化")
    print(f"    健全组 max|dr| 中位 {np.median(g1):.3f}（n={len(g1)}）｜"
          f"其余组 {np.median(g2):.3f}（n={len(g2)}）")
    print(f"    Mann-Whitney z = {z:+.2f}，p = {p:.3f} → "
          f"{'两组分不开，假说没有支撑' if p > 0.1 else '两组有差别，假说需保留'}")
    big = max(mol_rows, key=lambda r: r["max_abs_dr"] if r["max_abs_dr"] != "" else -1)
    print(f"    反例：全库扰动最大的 {big['mol']}（max|dr| = {big['max_abs_dr']} Å）"
          f"两侧自洽={bool(big['pair_clean'])}，拓扑坏键 {big['n_topo']}。")

    # ---------- 标签级：三类 ----------
    print()
    print("=" * 84)
    print("二、标签级：27 条拓扑候选的三类分级")
    print("=" * 84)
    lab_rows = []
    for r in verds:
        if r["track"] != "拓扑":
            continue
        g = graph.get((r["run_id"], r["bond"]))
        if not g or g["status"] not in ("lost", "new"):
            continue
        st = g["status"]
        absent = "mlip" if st == "lost" else "orig"
        mol = r["run_id"].split("/")[0].upper()
        o_log, m_log = sides_for(r["run_id"], pairs, search)
        if r["verdict"] == "data_bug" or mol in DATA_BUG_MOL:
            cls, why = "data_bug", "两侧同一份波函数/算在起始几何，不是标签问题"
        elif o_log is None or m_log is None:
            cls, why = "undetermined", "缺对应日志，两侧无法配对"
        else:
            sa = search[o_log if absent == "orig" else m_log]
            so_ = search[o_log if absent == "mlip" else m_log]   # 对侧
            if self_consistent(sa) and self_consistent(so_):
                cls, why = "confirmed", "两侧清单都自洽"
            elif self_consistent(sa):
                cls, why = "undetermined", (
                    f"缺失侧自洽，但对侧残差 {so_['ph']:+d}"
                    f"{'+警告' if so_['warn'] else ''} → 基准建不起来")
            else:
                cls, why = "missed_candidate", (
                    f"缺失侧残差 {sa['ph']:+d}"
                    f"{'+警告' if sa['warn'] else ''} → 可用漏搜解释，待重搜")
        lab_rows.append({
            "run_id": r["run_id"], "mol_id": mol, "bond": r["bond"],
            "status": st, "absent_side": absent,
            "graph_verdict": g["verdict"],
            "label_class": cls, "reason": why,
            "pair_clean": int(bool(
                o_log and m_log and self_consistent(search[o_log])
                and self_consistent(search[m_log]))),
        })

    cnt = Counter(r["label_class"] for r in lab_rows)
    print(f"  {'分类':<16}{'条数':>5s}  说明")
    print(f"  {'confirmed':<16}{cnt['confirmed']:>5d}  确认变化（两侧清单都自洽）")
    print(f"  {'missed_candidate':<16}{cnt['missed_candidate']:>5d}  "
          f"待重搜（缺失侧不自洽，可用漏搜解释 —— 注意：这是待验证，不是已证实）")
    print(f"  {'undetermined':<16}{cnt['undetermined']:>5d}  "
          f"仍不可判定（缺失侧自洽但对侧不自洽）")
    print(f"  {'data_bug':<16}{cnt['data_bug']:>5d}  数据错误（不是标签问题，直接剔）")
    print(f"  {'合计':<16}{sum(cnt.values()):>5d}")
    print(f"\n  按计划要求：confirmed 之外的一律不计入「正常」。")
    print(f"  ⇒ 目前可用的拓扑正例：**{cnt['confirmed']} 条**。")

    # ---------- 重搜靶子清单 ----------
    print()
    print("=" * 84)
    print("三、重搜靶子清单（按信息量排序）")
    print("=" * 84)
    print("  优先级 1 —— 8 个两侧已自洽的分子：天然正常对照，只需确认『仍然没有变化』")
    for r in mol_rows:
        if r["pair_clean"]:
            print(f"    {r['mol']:10s} 拓扑 {r['n_topo']}  数值 {r['n_numeric']}  "
                  f"max|dr| {r['max_abs_dr']}")
    print("\n  优先级 2 —— v0.9 的头号案例，重搜可一锤定音")
    print("    TISHEI/mn20  Ti1-C9   （参照侧残差 0 有警告、MLIP 侧残差 1 无警告）")
    print("\n  优先级 3 —— 其余有标签的分子，在健全化清单上重搜")
    rest = sorted({r["mol_id"] for r in lab_rows
                   if r["label_class"] == "missed_candidate"
                   and not any(m["mol"] == r["mol_id"] and m["pair_clean"]
                               for m in mol_rows)})
    print("    " + "、".join(rest))

    # ---------- 写文件 ----------
    dst = os.path.join(OUT, "label_review_table.csv")
    cols = ["run_id", "mol_id", "bond", "status", "absent_side",
            "pair_clean", "graph_verdict", "label_class", "reason"]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(lab_rows)
    dst2 = os.path.join(OUT, "mol_pair_clean.csv")
    cols2 = ["mol", "orig_log", "mlip_log", "ph_orig", "warn_orig",
             "ph_mlip", "warn_mlip", "pair_clean", "n_topo", "n_numeric", "max_abs_dr"]
    with open(dst2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols2, extrasaction="ignore")
        w.writeheader()
        w.writerows(mol_rows)
    print(f"\n-> {os.path.relpath(dst, HERE)}")
    print(f"-> {os.path.relpath(dst2, HERE)}")
    print("\n注意：missed_candidate 是『可用漏搜解释』，不是『已确认是漏搜』。")
    print("      重搜之前不能把它写成漏点，也不能当正常 —— 只能挂着。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
