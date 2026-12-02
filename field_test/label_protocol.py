#!/usr/bin/env python
"""严重标签协议 v1：把 468 条原子对记录标成「状态 / 轨道 / 是否异常 / 严重等级」。

对应 `docs/实验报告_R01_严重标签协议v1.md` 与外部执行计划 v0.3 的 §3.2。

## 为什么不能沿用「|rel_dev| > 0.20 就算异常」

`rel_dev` 有两层结构：

    rel_dev(i) = level(mol) + resid(i)

  level(mol)  该分子所有同类键的整体偏移（C-Ti 在 -0.26 ~ +0.04 之间）
  resid(i)    单根键相对本分子同类的额外偏移（绝大多数 < 0.05）

历史阈值在**键级**上切 0.20，实际切到的是 `level` —— 因为同分子内
`resid` 几乎都小于 0.05，能过 0.20 的只有整分子 level 就很负的那几个分子。
后果是**同一次弱化被数了 4–6 次**（WILDON 5 根、QIFWUZ 6 根），
于是「33 条正例里 20 条挤在 4 个分子上」。

所以本协议的主单位是**分子**，记录条数只作补充。

## 四个层次的标签

  label_status    数据是否可用（confirmed / pending / excluded_bug / absent）
  track           异常来自哪条轨（topo 拓扑 / numeric 数值 / none）
  label_any       该原子对是否为已确认异常（0/1），只有 confirmed 才能取 1
  severity_grade  0 正常 / 1 一般 / 2 严重

严重度判据写在 `grade()` 里，可复算、可改；改口径只改这一个函数。

## 输出

  labels.csv         468 行，全部单元的标签（含被剔除的，标状态不填 0）
  labels_mol.csv     26 行，分子级聚合（主验收单位）
  labels_diff.csv    四种口径的对照，供敏感性分析

用法：
    python label_protocol.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import miss_audit as ma  # noqa: E402

# ---- 阈值（协议 v1 冻结值；敏感性分析里会扫这些）------------------------
NUM_ANY = 0.20        # 数值轨：|rel_dev| 超过它才算异常候选
NUM_SEVERE = 1.00     # 数值轨：超过它算严重（相对量翻倍）
ABS_FLOOR = 0.05      # 绝对偏差下限：abs_dev 太小则不算严重，防止近零参考放大
MIN_PAIR_N = 10       # 元素对样本数低于此值不估计中心（中位不可靠）


def grade(kind, rel_dev, abs_dev):
    """严重等级：0 正常 / 1 一般 / 2 严重。"""
    if kind == "拓扑":
        # BCP 消失或新增，改变的是「键是否存在」这一层描述，比数值偏移更根本。
        # 前提是已通过加强搜索 + 归属核对（本函数只处理 confirmed 的单元）。
        return 2
    if rel_dev is None:
        return 0
    d = abs(rel_dev)
    a = abs(abs_dev) if abs_dev is not None else 0.0
    if d > NUM_SEVERE and a >= ABS_FLOOR:
        return 2
    if d > NUM_ANY:
        return 1
    return 0


def load_with_drops(units_csv, audit_csv, verdict_csv, relabel_csv):
    """返回 (全部单元, 保留单元, 剔除映射{key: 原因})。"""
    raw = list(csv.DictReader(open(units_csv, encoding="utf-8")))
    uncertain = ma.load_uncertain(relabel_csv) if os.path.exists(relabel_csv) else None
    kept, dropped = ma.load_all(units_csv, audit_csv, verdict_csv,
                                strict=False, uncertain=uncertain)
    drop_map = {(d[0]["run_id"], d[0]["bond"]): d[1] for d in dropped}
    return raw, kept, drop_map, uncertain


def pair_stats(kept):
    """每个元素对的 rel_dev 中位与 MAD，用于中心化口径（敏感性 S3）。"""
    out = {}
    for ep in {u["elem_pair"] for u in kept}:
        v = np.array([u["rel_dev"] for u in kept
                      if u["elem_pair"] == ep and u["rel_dev"] is not None], float)
        if len(v) >= MIN_PAIR_N:
            out[ep] = (float(np.median(v)), float(np.median(np.abs(v - np.median(v)))), len(v))
        else:
            out[ep] = (None, None, len(v))
    return out


def mol_level(kept, pairs=("C-Ti",)):
    """分子级整体偏移：该分子同类重原子键 rel_dev 的中位。"""
    out = {}
    for m in {u["mol_id"] for u in kept}:
        v = [u["rel_dev"] for u in kept
             if u["mol_id"] == m and u["elem_pair"] in pairs and u["rel_dev"] is not None]
        out[m] = float(np.median(v)) if v else None
    return out


def build_rows(raw, kept, drop_map, uncertain):
    """把 468 条原始记录逐条标状态。"""
    keep_map = {(u["run_id"], u["bond"]): u for u in kept}
    pending = set()
    if uncertain:
        for item in uncertain:
            if isinstance(item, tuple):
                pending.add((item[0], item[1]) if len(item) >= 2 else item)
    uncertain_keys = set()
    if uncertain:
        for x in uncertain:
            if isinstance(x, tuple) and len(x) >= 2:
                uncertain_keys.add((x[0], x[1]))
    rows = []
    for r in raw:
        key = (r["run_id"], r["bond"])
        u = keep_map.get(key)
        if u is not None:
            st, trk = "confirmed", ("topo" if u["kind"] == "拓扑" else "numeric")
            any_ = 1 if u["bad"] else 0
            g = grade(u["kind"], u["rel_dev"], u["abs_dev"]) if u["bad"] else 0
            ev = (f"status={u['status']}" if u["kind"] == "拓扑"
                  else f"rel={u['rel_dev']:+.3f} abs={u['abs_dev']:+.4f}")
        else:
            reason = drop_map.get(key, "")
            if "待定" in reason:
                st, trk, any_, g, ev = "pending", "unknown", "", "", reason
            elif "数据bug" in reason:
                st, trk, any_, g, ev = "excluded_bug", "unknown", "", "", reason
            else:
                st = "absent" if r["status"] == "absent" else "dropped"
                trk, any_, g, ev = "none", 0, 0, r.get("label_reason", "")
        rows.append({
            "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
            "elem_pair": r["elem_pair"], "status_raw": r["status"],
            "r_ref_A": r["r_ref_A"], "r_mlip_A": r["r_mlip_A"],
            "value_ref": r["value_ref"], "value_mlip": r["value_mlip"],
            "abs_dev": r["abs_dev"], "rel_dev": r["rel_dev"],
            "label_status": st, "track": trk,
            "label_any": any_, "severity_grade": g,
            "evidence": ev, "review_version": "v1",
        })
    return rows


def mol_table(rows):
    """分子级聚合：任一确认异常即异常分子；任一 grade2 即严重分子。"""
    out = []
    for m in sorted({r["mol_id"] for r in rows}):
        sub = [r for r in rows if r["mol_id"] == m]
        conf = [r for r in sub if r["label_status"] == "confirmed"]
        any_ = [r for r in conf if r["label_any"] == 1]
        sev = [r for r in any_ if r["severity_grade"] == 2]
        out.append({
            "mol_id": m,
            "n_records": len(sub),
            "n_confirmed": len(conf),
            "n_pending": sum(1 for r in sub if r["label_status"] == "pending"),
            "n_excluded_bug": sum(1 for r in sub if r["label_status"] == "excluded_bug"),
            "n_any": len(any_),
            "n_severe": len(sev),
            "n_topo": sum(1 for r in any_ if r["track"] == "topo"),
            "n_numeric": sum(1 for r in any_ if r["track"] == "numeric"),
            "label_any": 1 if any_ else 0,
            "label_severe": 1 if sev else 0,
            "max_grade": max([r["severity_grade"] for r in any_], default=0),
        })
    return out


def sensitivity(kept, stats, level):
    """四种严重度口径下的正例数，看结论对口径的依赖。"""
    tot = len(kept)
    out = {}
    # S1 历史：键级 |rel|>0.20，全部同权，无严重分级
    s1 = [u for u in kept if u["bad"] and (u["kind"] == "拓扑"
                                           or (u["rel_dev"] is not None and abs(u["rel_dev"]) > NUM_ANY))]
    out["S1 历史：|rel|>0.20 或拓扑"] = (len(s1), len({u["mol_id"] for u in s1}), "-")
    # S2 v0.2：严重 = 拓扑 或 |rel|>1.0
    s2 = [u for u in s1 if u["kind"] == "拓扑"
          or (u["rel_dev"] is not None and abs(u["rel_dev"]) > NUM_SEVERE)]
    out["S2 v0.2：严重=拓扑或|rel|>1"] = (len(s1), len({u["mol_id"] for u in s1}),
                                          f"{len(s2)}/{len({u['mol_id'] for u in s2})}")
    # S3 元素对中心化：|rel - 中位| > 0.20（n<10 的元素对改用 abs 判据）
    def resid_c(u):
        if u["rel_dev"] is None:
            return None
        med, mad, n = stats.get(u["elem_pair"], (None, None, 0))
        if med is None:
            return None
        return u["rel_dev"] - med

    s3 = []
    for u in s1:
        if u["kind"] == "拓扑":
            s3.append(u)
            continue
        rc = resid_c(u)
        if rc is None:
            # 元素对样本太少：用绝对偏差相对全库中位的倍数
            a = abs(u["abs_dev"]) if u["abs_dev"] is not None else 0.0
            if a > 5 * 0.0103:
                s3.append(u)
        elif abs(rc) > NUM_ANY:
            s3.append(u)
    out["S3 元素对中心化：|rel-中位|>0.20"] = (len(s3), len({u["mol_id"] for u in s3}), "-")
    # S4 分子内中心化：|rel - 分子内中位| > 0.20
    s4 = [u for u in s1 if u["kind"] == "拓扑"
          or (u["rel_dev"] is not None and level.get(u["mol_id"]) is not None
              and abs(u["rel_dev"] - level[u["mol_id"]]) > NUM_ANY)]
    out["S4 分子内中心化：|rel-level|>0.20"] = (len(s4), len({u["mol_id"] for u in s4}), "-")
    return out, tot


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--audit", default=os.path.join(HERE, "eval_out_v2", "audit_topo.csv"))
    ap.add_argument("--verdict", default=os.path.join(HERE, "eval_out_v2", "label_verdict.csv"))
    ap.add_argument("--relabel", default=os.path.join(HERE, "eval_out_v2", "label_relabel_deep.csv"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "eval_out_v2"))
    args = ap.parse_args(argv[1:])

    raw, kept, drop_map, uncertain = load_with_drops(
        args.units, args.audit, args.verdict, args.relabel)
    rows = build_rows(raw, kept, drop_map, uncertain)
    mols = mol_table(rows)

    for name, data, cols in (
        ("labels.csv", rows, ["run_id", "mol_id", "bond", "elem_pair", "status_raw",
                              "r_ref_A", "r_mlip_A", "value_ref", "value_mlip",
                              "abs_dev", "rel_dev", "label_status", "track",
                              "label_any", "severity_grade", "evidence", "review_version"]),
        ("labels_mol.csv", mols, ["mol_id", "n_records", "n_confirmed", "n_pending",
                                  "n_excluded_bug", "n_any", "n_severe", "n_topo",
                                  "n_numeric", "label_any", "label_severe", "max_grade"]),
    ):
        p = os.path.join(args.outdir, name)
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in data:
                w.writerow({k: r.get(k, "") for k in cols})
        print(f"写出 {p}（{len(data)} 行）")

    # ---- 汇总
    from collections import Counter
    c = Counter(r["label_status"] for r in rows)
    print(f"\n468 条原始记录的状态分布：{dict(c)}")
    conf = [r for r in rows if r["label_status"] == "confirmed"]
    any_ = [r for r in conf if r["label_any"] == 1]
    print(f"可用 {len(conf)} 条｜确认异常 {len(any_)} 条"
          f"（拓扑 {sum(1 for r in any_ if r['track'] == 'topo')} + "
          f"数值 {sum(1 for r in any_ if r['track'] == 'numeric')}）")
    g = Counter(r["severity_grade"] for r in any_)
    print(f"严重等级：grade2 {g[2]}｜grade1 {g[1]}")
    print(f"分子级：异常分子 {sum(1 for m in mols if m['label_any'])}"
          f"｜严重分子 {sum(1 for m in mols if m['label_severe'])}")

    stats = pair_stats(kept)
    level = mol_level(kept)
    sens, tot = sensitivity(kept, stats, level)
    print(f"\n敏感性分析（分母 {tot} 条可用单元）：")
    print("| 口径 | 正例记录 | 涉及分子 | 其中严重记录/分子 |")
    print("|---|---:|---:|---|")
    for k, v in sens.items():
        print(f"| {k} | {v[0]} | {v[1]} | {v[2]} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
