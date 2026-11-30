#!/usr/bin/env python
"""把加强搜索的结论并进标签文件，产出 label_verdict_deep.csv。

## 为什么要单独产一份，而不是改原文件

`label_verdict.csv` 是 v0.9 那一轮的产物，被 v0.10~v0.12 的所有数字引用。
就地改掉它，那些文档里的表格就再也复现不出来了。所以这里**另存一份**，
只改拓扑轨的 verdict 字段，数值轨一个字不动。要复现旧数字就读旧文件，
要复现新数字就读新文件，两者都在。

## verdict 的取值怎么变

    原 verdict       新 verdict              含义
    ------------     -------------------     ------------------------------
    data_bug         data_bug               不变（与搜索深浅无关）
    label_error      label_error            不变（与键路径图矛盾）
    definite         definite               不变（数值轨）
    marginal         marginal               不变（数值轨）
    candidate        confirmed              加强后两侧自洽且缺失侧仍无此边
    candidate        retracted              加强后缺失侧补出了这条边 → 剔除
    candidate        candidate              加强后仍不可判定 → 维持待确认

`retracted` 是新增取值。`two_track.verdict_drop` 已把它并入剔除集，
所以旧文件（不含该取值）的行为逐位不变。

用法：
    python label_verdict_deep.py
"""
from __future__ import annotations

import csv
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")


def main(argv):
    src = os.path.join(OUT, "label_verdict.csv")
    deep = os.path.join(OUT, "label_relabel_deep.csv")
    for p in (src, deep):
        if not os.path.exists(p):
            raise SystemExit(f"缺 {os.path.relpath(p, HERE)} —— 先跑 deep_relabel.py")

    # (run_id, bond) -> new_class
    cls = {}
    with open(deep, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cls[(r["run_id"], r["bond"])] = r["new_class"]

    rows, cnt = [], Counter()
    with open(src, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames
        for r in rd:
            v = r["verdict"]
            if r["track"] == "拓扑" and v == "candidate":
                nc = cls.get((r["run_id"], r["bond"]))
                if nc == "confirmed":
                    r["verdict"] = "confirmed"
                elif nc == "retracted":
                    r["verdict"] = "retracted"
                # nc is None（该条不在深搜清单里）或 undetermined -> 维持 candidate
            cnt[r["verdict"]] += 1
            rows.append(r)

    dst = os.path.join(OUT, "label_verdict_deep.csv")
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    tot = sum(cnt.values())
    print(f"写入 {os.path.relpath(dst, HERE)}（{tot} 行）")
    print(f"  {'verdict':<14}{'条数':>5}")
    for k, n in sorted(cnt.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<14}{n:>5}")
    print(f"\n  与旧文件比，拓扑轨的变化："
          f"candidate -> confirmed {cnt['confirmed']} 条、"
          f"candidate -> retracted {cnt['retracted']} 条")
    left = cnt["candidate"]
    if left:
        print(f"  仍有 {left} 条停在 candidate（未覆盖或仍不可判定），不当正常用。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
