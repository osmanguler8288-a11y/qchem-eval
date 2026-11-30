#!/usr/bin/env python
"""核实数值轨（paired 但偏差超阈值）的标签：相对误差 + 绝对误差双口径。

## 为什么必须同时看两个口径

用户提的要求是「数值偏移查相对误差**和**绝对误差」。这不是形式主义，因为
两者在金属–配体键上会给出**相反**的结论：

  Ti–I 的 BCP 上 ∇²ρ 典型值只有 0.054 e/a0^5，Ti–C 是 0.140，C–C 是 0.788。
  同一个绝对变化 0.03，落在 C–C 上是 3.8%（无事），落在 Ti–I 上是 55%（爆炸）。

所以 `rel_dev` 单独用，会把「分母小」错当成「问题大」；`abs_dev` 单独用，会
把 C–C 的真实问题（绝对值大）和 Ti–C 的小问题（绝对值小）混为一谈。

**正确做法**：先用元素对定「这一类的正常量级」，再看绝对变化占该量级多少。
这个量级用中位数，不用均值 —— 每类样本 1~179 条，均值会被离群值带走。

## 三个口径

  R  相对误差（现行）        |rel_dev| ≥ 0.20
  A  绝对误差 / 元素对量级    |abs_dev| / median|v_ref|(同类) ≥ 0.20
  S  稳定相对误差            |abs_dev| ≥ 0.20 × median|v_ref|(同类)  ← 与 A 等价

A 与 S 数学上等价，写成两层是因为它们回答两个不同问题：
「变化够不够大」和「相对误差的分母靠不靠得住」。

## 还查两件事

1. **阈值边缘性**：|rel_dev| 落在 0.20~0.22 的，阈值一动 0.01 就翻面。这类
   样本不能算「稳健异常」，报告里要单独标出，否则换个数就变结论。
2. **rel_dev 与 dr 的一致性**：把 329 个 paired 的 rel_dev 对 dr_A 做回归，
   得到「键每拉长 1 Å，密度量下降百分之多少」的经验斜率。这个斜率是后面判
   `lost` 标签物理合理性的标尺 —— 如果一根键只拉长 0.06 Å，按斜率只该掉 7%，
   那它的 BCP 不该消失。

    python audit_numeric.py
    python audit_numeric.py -v      # 打印全部 329 条
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")

THR = 0.20
MARGIN = 0.02      # |rel_dev| 离阈值小于这个数 = 边缘样本


def load_units(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pair_scale(units):
    """每个元素对的 |v_ref| 中位数 —— 该类键的「正常量级」。"""
    by = defaultdict(list)
    for r in units:
        if r["status"] == "paired" and r["value_ref"] and r["label"] != "undefined":
            by[r["elem_pair"]].append(abs(float(r["value_ref"])))
    return {k: st.median(v) for k, v in by.items() if v}


def ols(x, y):
    """一元最小二乘，返回 (斜率, 截距, 残差标准差)。不引 scipy，样本几百条够用。"""
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    b = sxy / sxx if sxx else float("nan")
    a = my - b * mx
    res = [yy - (a + b * xx) for xx, yy in zip(x, y)]
    sd = (sum(e * e for e in res) / max(1, n - 2)) ** 0.5
    return b, a, sd


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--units", default=os.path.join(OUT, "units.csv"))
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv[1:])

    units = load_units(args.units)
    scale = pair_scale(units)

    paired = [r for r in units if r["status"] == "paired" and r["label"] != "undefined"
              and r["rel_dev"] and r["dr_A"]]

    print("=" * 78)
    print("口径一：元素对的正常量级（|∇²ρ|_ref 中位数，e/a0^5）")
    print("=" * 78)
    cnt = defaultdict(int)
    for r in paired:
        cnt[r["elem_pair"]] += 1
    print(f"{'元素对':<10}{'n':>6}{'中位|v_ref|':>14}{'量级解读':>20}")
    for k, v in sorted(scale.items(), key=lambda q: -cnt[q[0]]):
        tag = "大（强共价）" if v > 0.5 else ("中等" if v > 0.1 else "小（弱/离子性）")
        print(f"{k:<10}{cnt[k]:>6}{v:>14.4f}{tag:>20}")

    # ---------------- 三口径对照 ----------------
    print()
    print("=" * 78)
    print("口径二：329 个 paired 在三套判据下各判多少个 bad")
    print("=" * 78)
    nR = nA = nBoth = 0
    for r in paired:
        rd = abs(float(r["rel_dev"]))
        ad = abs(float(r["abs_dev"]))
        sc = scale.get(r["elem_pair"], float("nan"))
        a_norm = ad / sc if sc == sc else float("nan")
        if rd >= THR:
            nR += 1
            if a_norm >= THR:
                nA += 1
        elif a_norm >= THR:
            nA += 1
        if rd >= THR and a_norm >= THR:
            nBoth += 1
    print(f"  R  相对误差 ≥ {THR:.0%}（现行）        : {nR:3d} 条")
    print(f"  A  绝对误差 / 元素对量级 ≥ {THR:.0%}    : {nA:3d} 条")
    print(f"  两者都满足                            : {nBoth:3d} 条")
    print(f"  只被 A 抓到、R 漏掉（绝对值大但分母大）: {nA - nBoth:3d} 条")

    # ---------------- 逐条核实 14 个数值异常 ----------------
    bad = [r for r in units if r["label"] == "bad" and r["status"] == "paired"]
    bad.sort(key=lambda r: -abs(float(r["rel_dev"])))

    print()
    print("=" * 78)
    print(f"口径三：逐条核实 {len(bad)} 个数值异常（含已剔除的 HIXYES）")
    print("=" * 78)
    hdr = (f"{'run':<16}{'bond':<10}{'元素对':<8}{'dr':>7}{'v_ref':>9}{'v_mlip':>9}"
           f"{'abs':>8}{'rel':>8}{'abs/量级':>9}  判定")
    print(hdr)
    print("-" * (len(hdr) + 8))

    rows = []
    for r in bad:
        run = r["run_id"]
        ep = r["elem_pair"]
        dr = float(r["dr_A"])
        vr, vm = float(r["value_ref"]), float(r["value_mlip"])
        ad, rd = float(r["abs_dev"]), float(r["rel_dev"])
        sc = scale.get(ep, float("nan"))
        a_norm = abs(ad) / sc if sc == sc else float("nan")

        tags = []
        if abs(abs(rd) - THR) < MARGIN:
            tags.append("阈值边缘")
        if a_norm >= THR:
            tags.append("绝对也显著")
        else:
            tags.append("仅相对显著")
        if dr < 0 and rd > 0:
            tags.append("缩短→密度升")
        if dr > 0 and rd < 0:
            tags.append("拉长→密度降")
        if run.startswith("HIXYES"):
            tags.append("已剔除(数据bug)")

        print(f"{run:<16}{r['bond']:<10}{ep:<8}{dr:+7.3f}{vr:+9.4f}{vm:+9.4f}"
              f"{ad:+8.4f}{rd:+8.3f}{a_norm:9.2f}  {'、'.join(tags)}")
        rows.append({
            "run_id": run, "mol_id": r["mol_id"], "bond": r["bond"], "elem_pair": ep,
            "status": r["status"], "dr_A": f"{dr:+.4f}",
            "value_ref": f"{vr:+.5f}", "value_mlip": f"{vm:+.5f}",
            "abs_dev": f"{ad:+.5f}", "rel_dev": f"{rd:+.4f}",
            "pair_scale": f"{sc:.4f}" if sc == sc else "",
            "abs_over_scale": f"{a_norm:.3f}" if a_norm == a_norm else "",
            "marginal": "1" if abs(abs(rd) - THR) < MARGIN else "0",
            "abs_signif": "1" if (a_norm == a_norm and a_norm >= THR) else "0",
            "note": "、".join(tags),
        })

    # ---------------- abs_dev ~ dr 的经验斜率 ----------------
    #
    # 为什么用 abs_dev 而不是 rel_dev 做因变量：
    #   rel_dev 的分母是每根键自己的 v_ref，同一元素对内部基准值本来就有
    #   ±10% 的差异，这个差异和 dr 无关，全部进了残差。实测 C-Ti 用 rel_dev
    #   回归的 R² = 0.00、残差 sd = 0.75 —— 比信号还大，等于什么都没学到。
    #   abs_dev 的单位是 e/a0^5，同一元素对下基准值差异只贡献零点零几的偏移，
    #   信号干净得多。
    #
    # 剔掉已复核为数据 bug 的分子（HIXYES 两侧同一份波函数、XUYCAV 算在起始
    #   几何上），它们的 rel_dev 能到 -6.9，一条就能把整组斜率带翻。
    print()
    print("=" * 78)
    print("口径四：键长变化 → ∇²ρ 绝对变化 的斜率（判 lost 物理合理性的标尺）")
    print("=" * 78)
    DROP = ("HIXYES", "XUYCAV")
    print(f"{'元素对':<10}{'n':>5}{'斜率(每Å)':>12}{'截距':>9}{'残差sd':>9}{'R²':>8}")
    slopes = {}
    for ep in sorted(scale, key=lambda k: -cnt[k]):
        sub = [r for r in paired if r["elem_pair"] == ep
               and not r["mol_id"].upper() in DROP]
        if len(sub) < 5:
            continue
        x = [float(r["dr_A"]) for r in sub]
        y = [float(r["abs_dev"]) for r in sub]
        b, a, sd = ols(x, y)
        my = sum(y) / len(y)
        sst = sum((v - my) ** 2 for v in y)
        r2 = 1 - (sd ** 2 * (len(y) - 2)) / sst if sst > 0 else float("nan")
        slopes[ep] = b
        print(f"{ep:<10}{len(sub):>5}{b:>12.3f}{a:>9.4f}{sd:>9.4f}{r2:>8.2f}")

    x = [float(r["dr_A"]) for r in paired if r["mol_id"].upper() not in DROP]
    y = [float(r["abs_dev"]) for r in paired if r["mol_id"].upper() not in DROP]
    b, a, sd = ols(x, y)
    print(f"{'全部':<10}{len(x):>5}{b:>12.3f}{a:>9.4f}{sd:>9.4f}")

    # ---------------- 落盘 ----------------
    dst = os.path.join(args.out, "audit_numeric.csv")
    keys = ["run_id", "mol_id", "bond", "elem_pair", "status", "dr_A", "value_ref",
            "value_mlip", "abs_dev", "rel_dev", "pair_scale", "abs_over_scale",
            "marginal", "abs_signif", "note"]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    dst2 = os.path.join(args.out, "pair_scale.csv")
    with open(dst2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["elem_pair", "n", "median_abs_vref", "slope_rel_per_A"])
        for k in sorted(scale, key=lambda q: -cnt[q]):
            w.writerow([k, cnt[k], f"{scale[k]:.5f}",
                        f"{slopes[k]:.3f}" if k in slopes else ""])

    print()
    print(f"→ {dst}")
    print(f"→ {dst2}")

    # ---------------- 小结 ----------------
    real = [r for r in rows if "已剔除" not in r["note"]]
    marg = [r for r in real if r["marginal"] == "1"]
    absok = [r for r in real if r["abs_signif"] == "1"]
    print()
    print(f"剔除 HIXYES 后有效数值异常 {len(real)} 条：")
    print(f"  · 绝对口径也显著 {len(absok)}/{len(real)} 条 → 不是分母小的假象")
    print(f"  · 阈值边缘（|rel| 距 0.20 不到 {MARGIN}）{len(marg)}/{len(real)} 条 "
          f"→ 阈值一动就翻面，不能算稳健")
    if marg:
        print("    " + "、".join(f"{r['mol_id']} {r['bond']}({float(r['rel_dev']):+.3f})"
                                 for r in marg))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
